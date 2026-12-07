"""Scalable tenant-isolated hybrid retrieval via Qdrant (Dense + Sparse RRF) and top-k reranking.

Retrieval Architecture Summary:
1. Sparse Signal: Deterministic 31-bit blake2b hashed unigrams + bigrams with sublinear TF
   (1 + log(tf)), paired with Qdrant's collection-level IDF modifier (`Modifier.IDF`).
2. Dense Signal: Either external semantic embeddings (OpenAI `text-embedding-3-small` or Gemini
   `gemini-embedding-001` batched at <=80 chunks/request) or a zero-dependency 384-dim signed
   random-projection hash (`_local_dense_embedding`) for offline/deterministic mode.
3. Multi-Phase Retrieval (`retrieve_org_chunks`):
   - Phase 1: Discover active vector dimensions for `org_id` from SQLAlchemy (`Document.vector_dim`).
   - Phase 2: Build sparse + dense query vectors per active dimension.
   - Phase 3: Run Qdrant native Hybrid Search (`Prefetch(dense) + Prefetch(sparse) -> Fusion.RRF`)
     strictly filtered by `org_id`.
   - Phase 4: Re-score ONLY the returned top candidates (`O(k)` instead of scanning the corpus)
     using calibrated lexical TF-IDF + query coverage + dense cosine + Qdrant RRF signal.
"""

from __future__ import annotations

import hashlib
import logging
import math
import re
import time
from dataclasses import dataclass
from difflib import SequenceMatcher
from typing import Any, Dict, List, Sequence, Tuple

import httpx
import numpy as np
from fastapi import HTTPException, status
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.core.config import settings
from app.db.models import Document
from app.db.qdrant_store import hybrid_search_org


LOCAL_EMBED_DIM = 384
logger = logging.getLogger("akda.retrieval")
STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "by", "for", "from", "has", "have",
    "he", "in", "is", "it", "its", "of", "on", "or", "that", "the", "to", "was",
    "were", "will", "with", "what", "which", "who", "whom", "when", "where", "why",
    "how", "can", "could", "should", "would", "do", "does", "did", "i", "my", "me",
    "we", "our", "you", "your", "they", "their", "this", "these", "those", "am",
    "if", "then", "than", "but", "not", "no", "yes", "about", "into", "under", "over",
}
RETRIEVAL_FILLER = {
    "there", "any", "much", "many", "get", "got", "give", "take", "tell", "also",
    "just", "really", "please", "related",
}


@dataclass
class RetrievedChunk:
    """Single retrieved PDF chunk along with decomposed lexical, dense, and final scores."""

    chunk_id: str
    doc_id: int
    org_id: int
    filename: str
    page_number: int
    chunk_index: int
    content: str
    keyword_score: float
    vector_score: float
    combined_score: float
    vector_dim: int = LOCAL_EMBED_DIM

    @property
    def citation(self) -> str:
        """Human-readable inline citation required by the assignment (Filename.pdf — Page N)."""
        return f"{self.filename} — Page {self.page_number}"


def tokenize(text: str) -> List[str]:
    """Extract lowercase alphanumeric/decimal tokens while preserving numbers like '3.75'."""
    tokens = re.findall(r"[a-z0-9]+(?:\.[0-9]+)?", text.lower())
    return [t for t in tokens if t not in STOPWORDS and len(t) > 1]


def _stem_token(tok: str) -> str:
    """Lightweight suffix normalization so inflected forms (e.g. reimbursed/reimbursement) align."""
    if len(tok) <= 4 or any(ch.isdigit() for ch in tok):
        return tok
    for suffix in ("ements", "ement", "ations", "ation", "ments", "ment", "ables", "able", "ibles", "ible", "ings", "ing", "ies", "ied", "ed", "es", "s"):
        if tok.endswith(suffix) and len(tok) - len(suffix) >= 4:
            return tok[: -len(suffix)]
    return tok


def _fuzzy_token_match(qt: str, c_tokens: set[str]) -> bool:
    """True when query token matches any chunk token directly, stemmed, or via close typo similarity."""
    if qt in c_tokens:
        return True
    if len(qt) < 5 or any(ch.isdigit() for ch in qt):
        return False
    for ct in c_tokens:
        if len(ct) < 5 or qt[0] != ct[0] or abs(len(qt) - len(ct)) > 2:
            continue
        if SequenceMatcher(None, qt, ct).ratio() >= 0.80:
            return True
    return False


def _lexical_tokens(text: str) -> List[str]:
    """Stemmed content tokens excluding casual retrieval filler words."""
    raw = [t for t in tokenize(text) if t not in RETRIEVAL_FILLER]
    if not raw:
        raw = tokenize(text)
    return [_stem_token(t) for t in raw]


def _ngram_tokens(text: str) -> List[str]:
    """Combine stemmed content unigrams with adjacent word bigrams to reward phrase matches."""
    unigrams = _lexical_tokens(text)
    bigrams = [f"{unigrams[i]}_{unigrams[i+1]}" for i in range(len(unigrams) - 1)]
    return unigrams + bigrams


def build_sparse_vector(text: str) -> Tuple[List[int], List[float]]:
    """Build deterministic hashed sparse vector (sublinear TF) for Qdrant SparseVectorParams(IDF).

    Using blake2b (masked to 31-bit non-negative ints) avoids maintaining a mutable global vocabulary
    table across restarts while still feeding Qdrant's built-in IDF weighting at query time.
    """
    terms = _ngram_tokens(text)
    if not terms:
        return [], []
    tf: Dict[int, int] = {}
    for term in terms:
        digest = hashlib.blake2b(term.encode("utf-8"), digest_size=4).digest()
        idx = int.from_bytes(digest, "little") & 0x7FFFFFFF
        tf[idx] = tf.get(idx, 0) + 1

    indices = sorted(tf.keys())
    values = [round(1.0 + math.log(tf[i]), 4) for i in indices]
    return indices, values


def _local_dense_embedding(text: str, dim: int = LOCAL_EMBED_DIM) -> List[float]:
    """Deterministic L2-normalized feature-hashing vector used in offline/local_fallback mode.

    Combines whole-word features (weight 2.0), adjacent bigrams (1.5), and overlapping char
    3-grams (0.5) with +/-1 random signs (Weinberger feature hashing) to approximate similarity
    without requiring native OpenMP/scikit-learn DLLs or external API keys.
    """
    vec = np.zeros(dim, dtype=np.float32)
    raw_tokens = re.findall(r"[a-z0-9]+(?:\.[0-9]+)?", text.lower())
    content_tokens = [
        _stem_token(t) for t in raw_tokens if t not in STOPWORDS and t not in RETRIEVAL_FILLER
    ]

    features: List[tuple[str, float]] = []
    for tok in content_tokens:
        features.append((f"w:{tok}", 2.0))
        if len(tok) >= 4:
            for i in range(len(tok) - 2):
                features.append((f"c:{tok[i:i+3]}", 0.5))
    for i in range(len(content_tokens) - 1):
        features.append((f"b:{content_tokens[i]}_{content_tokens[i+1]}", 1.5))

    # Keep raw tokens only when all words were stopwords so non-empty inputs stay searchable
    if not features:
        for tok in raw_tokens:
            features.append((f"w:{tok}", 1.0))

    for feat, weight in features:
        digest = hashlib.blake2b(feat.encode("utf-8"), digest_size=8).digest()
        val = int.from_bytes(digest, "little")
        idx = val % dim
        # Use a higher digest bit as sign (+/-1) to reduce hash-collision bias
        sign = 1.0 if ((val >> 8) & 1) == 0 else -1.0
        vec[idx] += sign * weight

    norm = float(np.linalg.norm(vec))
    if norm > 1e-9:
        vec /= norm
    return vec.tolist()


async def compute_embeddings(texts: Sequence[str]) -> List[List[float]]:
    """Compute dense vectors using the configured LLM provider (strictly, no silent fallback).

    - `openai` -> `POST /v1/embeddings` (`openai_embedding_model`)
    - `gemini` -> `POST ...:batchEmbedContents` chunked in batches of 80 (`gemini_embedding_model`)
    - `local_fallback` / `openai_compatible` -> `_local_dense_embedding` (`384`-dim)
    Raises 503 if keys are missing or 502 if the external embedding API fails.
    """
    if not texts:
        return []
    provider = settings.resolved_llm_provider()
    if provider == "openai":
        if not settings.openai_api_key.strip():
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail="LLM_PROVIDER=openai requires OPENAI_API_KEY for embeddings.",
            )
        try:
            async with httpx.AsyncClient(timeout=20.0) as client:
                resp = await client.post(
                    "https://api.openai.com/v1/embeddings",
                    headers={
                        "Authorization": f"Bearer {settings.openai_api_key.strip()}",
                        "Content-Type": "application/json",
                    },
                    json={
                        "model": settings.openai_embedding_model,
                        "input": list(texts),
                    },
                )
                resp.raise_for_status()
                data = resp.json()
                items = sorted(data["data"], key=lambda x: x["index"])
                vecs = [item["embedding"] for item in items]
                logger.info("Computed OpenAI embeddings count=%s dim=%s", len(vecs), len(vecs[0]) if vecs else 0)
                return vecs
        except Exception as exc:
            logger.warning("OpenAI embeddings error: %s", exc)
            raise HTTPException(
                status_code=status.HTTP_502_BAD_GATEWAY,
                detail=f"OpenAI embeddings failed: {exc}",
            )
    elif provider == "gemini":
        if not settings.gemini_api_key.strip():
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail="LLM_PROVIDER=gemini requires GEMINI_API_KEY for embeddings.",
            )
        try:
            model_name = settings.gemini_embedding_model.strip() or "gemini-embedding-001"
            url = f"https://generativelanguage.googleapis.com/v1beta/models/{model_name}:batchEmbedContents"
            all_vectors: List[List[float]] = []
            async with httpx.AsyncClient(timeout=20.0) as client:
                for i in range(0, len(texts), 80):
                    batch = texts[i : i + 80]
                    requests_payload = [
                        {
                            "model": f"models/{model_name}",
                            "content": {"parts": [{"text": t}]},
                        }
                        for t in batch
                    ]
                    resp = await client.post(
                        url,
                        headers={
                            "x-goog-api-key": settings.gemini_api_key.strip(),
                            "Content-Type": "application/json",
                        },
                        json={"requests": requests_payload},
                    )
                    resp.raise_for_status()
                    data = resp.json()
                    all_vectors.extend(item["values"] for item in data["embeddings"])
            logger.info("Computed Gemini embeddings count=%s dim=%s", len(all_vectors), len(all_vectors[0]) if all_vectors else 0)
            return all_vectors
        except Exception as exc:
            logger.warning("Gemini embeddings error: %s", exc)
            raise HTTPException(
                status_code=status.HTTP_502_BAD_GATEWAY,
                detail=f"Gemini embeddings failed: {exc}",
            )
    return [_local_dense_embedding(t) for t in texts]


def compute_embeddings_sync(texts: Sequence[str]) -> List[List[float]]:
    """Synchronous 384-dim local embedding helper used by offline tests and fallback seeding."""
    return [_local_dense_embedding(t) for t in texts]


def _cosine_similarity(vec_a: List[float], vec_b: List[float]) -> float:
    """Clamped non-negative cosine similarity between two equal-length dense vectors."""
    if not vec_a or not vec_b or len(vec_a) != len(vec_b):
        return 0.0
    a = np.asarray(vec_a, dtype=np.float32)
    b = np.asarray(vec_b, dtype=np.float32)
    denom = float(np.linalg.norm(a) * np.linalg.norm(b))
    if denom <= 1e-9:
        return 0.0
    return max(0.0, float(np.dot(a, b) / denom))


def _tfidf_cosine_top_k(query: str, docs: List[str]) -> List[float]:
    """Compute pure-Python smoothed TF-IDF cosine similarity over the small top-k candidate set.

    Runs only on Qdrant's pre-filtered candidate slice (`<= 2 * top_k`), keeping query-time cost
    independent of total tenant corpus size while giving a clean [0, 1] lexical grounding signal.
    """
    if not docs:
        return []
    q_terms = _ngram_tokens(query)
    if not q_terms:
        return [0.0] * len(docs)

    doc_terms_list = [_ngram_tokens(d) for d in docs]
    n_docs = len(docs) + 1
    df: Dict[str, int] = {}
    for terms in doc_terms_list + [q_terms]:
        for term in set(terms):
            df[term] = df.get(term, 0) + 1

    def build_vec(terms: List[str]) -> Dict[str, float]:
        tf: Dict[str, int] = {}
        for t in terms:
            tf[t] = tf.get(t, 0) + 1
        vec: Dict[str, float] = {}
        for t, count in tf.items():
            idf = math.log((1.0 + n_docs) / (1.0 + df.get(t, 1))) + 1.0
            vec[t] = (1.0 + math.log(count)) * idf
        return vec

    q_vec = build_vec(q_terms)
    q_norm = math.sqrt(sum(v * v for v in q_vec.values()))
    if q_norm <= 1e-9:
        return [0.0] * len(docs)

    scores: List[float] = []
    for terms in doc_terms_list:
        d_vec = build_vec(terms)
        d_norm = math.sqrt(sum(v * v for v in d_vec.values()))
        if d_norm <= 1e-9:
            scores.append(0.0)
            continue
        dot = sum(val * d_vec[t] for t, val in q_vec.items() if t in d_vec)
        scores.append(max(0.0, dot / (q_norm * d_norm)))
    return scores


async def retrieve_org_chunks(
    db: Session,
    org_id: int,
    query: str,
    top_k: int | None = None,
) -> List[RetrievedChunk]:
    """
    O(log N) scalable hybrid retrieval inside Qdrant:
    1. Read ONLY distinct vector_dim(s) for `org_id` from SQL (no chunk rows loaded).
    2. Run Qdrant Hybrid Search (dense + sparse IDF prefetch fused via RRF) filtered by `org_id`.
    3. Compute calibrated dense + lexical grounding scores ONLY over the top-k returned candidates.
    """
    t_total = time.perf_counter()
    limit = top_k or settings.top_k_chunks

    # Phase 1: Discover active vector dimension(s) for this tenant from SQLAlchemy
    t_p1 = time.perf_counter()
    doc_dims = db.execute(
        select(Document.vector_dim).where(Document.org_id == org_id).distinct()
    ).scalars().all()
    distinct_dims = sorted(set(doc_dims))
    if not distinct_dims:
        logger.info(
            "[Retrieval Phase 1/4: Index Lookup] org=%s dims=[] (no indexed documents) latency_ms=%.1f",
            org_id,
            (time.perf_counter() - t_p1) * 1000,
        )
        return []
    logger.info(
        "[Retrieval Phase 1/4: Index Lookup] org=%s dims=%s top_k=%s latency_ms=%.1f",
        org_id,
        distinct_dims,
        limit,
        (time.perf_counter() - t_p1) * 1000,
    )

    # Phase 2 & 3: Build sparse + dense query vectors and run Qdrant hybrid RRF per dim
    t_sparse = time.perf_counter()
    sparse_idx, sparse_val = build_sparse_vector(query)
    logger.info(
        "[Retrieval Phase 2/4: Query Vectorization] org=%s query_chars=%s sparse_terms=%s latency_ms=%.1f",
        org_id,
        len(query),
        len(sparse_idx),
        (time.perf_counter() - t_sparse) * 1000,
    )

    seen_ids: set[str] = set()
    candidates: List[Dict[str, Any]] = []
    query_vecs_by_dim: Dict[int, List[float]] = {}

    for dim in distinct_dims:
        t_emb = time.perf_counter()
        if dim == LOCAL_EMBED_DIM:
            emb_mode = "local_hash"
            q_vec = _local_dense_embedding(query, dim=LOCAL_EMBED_DIM)
        else:
            emb_mode = settings.resolved_llm_provider()
            q_vecs = await compute_embeddings([query])
            q_vec = q_vecs[0] if len(q_vecs[0]) == dim else _local_dense_embedding(query, dim=dim)
        query_vecs_by_dim[dim] = q_vec
        logger.info(
            "[Retrieval Phase 2/4: Dense Query Embedding] org=%s mode=%s dim=%s latency_ms=%.1f",
            org_id,
            emb_mode,
            len(q_vec),
            (time.perf_counter() - t_emb) * 1000,
        )

        hits = hybrid_search_org(
            org_id=org_id,
            dense_vector=q_vec,
            sparse_indices=sparse_idx,
            sparse_values=sparse_val,
            top_k=max(limit * 2, 10),
        )
        for h in hits:
            if h["point_id"] not in seen_ids:
                seen_ids.add(h["point_id"])
                h["_dim"] = dim
                candidates.append(h)

    if not candidates:
        logger.info(
            "[Retrieval Phase 4/4: Rerank & Score] org=%s candidates=0 returned=0 total_latency_ms=%.1f",
            org_id,
            (time.perf_counter() - t_total) * 1000,
        )
        return []

    # Phase 4: Calibrated lexical + dense + Qdrant RRF reranking over candidate hits
    t_p4 = time.perf_counter()
    contents = [c["content"] for c in candidates]
    tfidf_scores = _tfidf_cosine_top_k(query, contents)
    q_tokens = set(_lexical_tokens(query))

    results: List[RetrievedChunk] = []
    for i, cand in enumerate(candidates):
        c_tokens = set(_lexical_tokens(cand["content"]))
        # Query-term recall: fraction of unique non-stopword query terms present (or close typo match)
        matched_q = sum(1 for qt in q_tokens if _fuzzy_token_match(qt, c_tokens))
        overlap = (matched_q / len(q_tokens)) if q_tokens else 0.0
        q_vec = query_vecs_by_dim[cand["_dim"]]
        v_score = _cosine_similarity(q_vec, cand.get("dense_vector", []))
        kw_score = 0.55 * tfidf_scores[i] + 0.45 * overlap
        rrf_signal = min(1.0, max(0.0, float(cand.get("rrf_score", 0.0))))
        # Blend lexical accuracy (0.50), dense semantics (0.38), and Qdrant RRF agreement (0.12)
        combined = 0.50 * kw_score + 0.38 * v_score + 0.12 * rrf_signal
        results.append(
            RetrievedChunk(
                chunk_id=cand["point_id"],
                doc_id=cand["doc_id"],
                org_id=cand["org_id"],
                filename=cand["filename"],
                page_number=cand["page_number"],
                chunk_index=cand["chunk_index"],
                content=cand["content"],
                keyword_score=round(kw_score, 4),
                vector_score=round(v_score, 4),
                combined_score=round(combined, 4),
                vector_dim=int(cand["_dim"]),
            )
        )

    results.sort(key=lambda c: c.combined_score, reverse=True)
    top_results = results[:limit]
    top_hit_desc = (
        f"{top_results[0].citation} (combined={top_results[0].combined_score:.4f}, "
        f"kw={top_results[0].keyword_score:.4f}, vec={top_results[0].vector_score:.4f})"
        if top_results
        else "none"
    )
    logger.info(
        "[Retrieval Phase 4/4: Rerank & Score] org=%s candidates=%s returned=%s top_hit=%s rerank_ms=%.1f total_ms=%.1f",
        org_id,
        len(candidates),
        len(top_results),
        top_hit_desc,
        (time.perf_counter() - t_p4) * 1000,
        (time.perf_counter() - t_total) * 1000,
    )
    if logger.isEnabledFor(logging.DEBUG):
        for rank, ch in enumerate(top_results, start=1):
            logger.debug(
                "[Retrieval Rank #%s] %s combined=%.4f kw=%.4f vec=%.4f",
                rank,
                ch.citation,
                ch.combined_score,
                ch.keyword_score,
                ch.vector_score,
            )
    return top_results
