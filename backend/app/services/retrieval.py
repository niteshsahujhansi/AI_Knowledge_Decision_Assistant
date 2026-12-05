"""Scalable tenant-isolated hybrid retrieval via Qdrant (Dense + Sparse RRF) and top-k reranking."""

from __future__ import annotations

import hashlib
import math
import re
from dataclasses import dataclass
from typing import Any, Dict, List, Sequence, Tuple

import httpx
import numpy as np
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.core.config import settings
from app.db.models import Document
from app.db.qdrant_store import hybrid_search_org


LOCAL_EMBED_DIM = 384
STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "by", "for", "from", "has", "have",
    "he", "in", "is", "it", "its", "of", "on", "or", "that", "the", "to", "was",
    "were", "will", "with", "what", "which", "who", "whom", "when", "where", "why",
    "how", "can", "could", "should", "would", "do", "does", "did", "i", "my", "me",
    "we", "our", "you", "your", "they", "their", "this", "these", "those", "am",
    "if", "then", "than", "but", "not", "no", "yes", "about", "into", "under", "over",
}


@dataclass
class RetrievedChunk:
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

    @property
    def citation(self) -> str:
        return f"{self.filename} — Page {self.page_number}"


def tokenize(text: str) -> List[str]:
    tokens = re.findall(r"[a-z0-9]+(?:\.[0-9]+)?", text.lower())
    return [t for t in tokens if t not in STOPWORDS and len(t) > 1]


def _ngram_tokens(text: str) -> List[str]:
    unigrams = tokenize(text)
    bigrams = [f"{unigrams[i]}_{unigrams[i+1]}" for i in range(len(unigrams) - 1)]
    return unigrams + bigrams


def build_sparse_vector(text: str) -> Tuple[List[int], List[float]]:
    """Build deterministic hashed sparse vector (sublinear TF) for Qdrant SparseVectorParams(IDF)."""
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
    vec = np.zeros(dim, dtype=np.float32)
    raw_tokens = re.findall(r"[a-z0-9]+(?:\.[0-9]+)?", text.lower())
    content_tokens = [t for t in raw_tokens if t not in STOPWORDS]

    features: List[tuple[str, float]] = []
    for tok in content_tokens:
        features.append((f"w:{tok}", 2.0))
        if len(tok) >= 4:
            for i in range(len(tok) - 2):
                features.append((f"c:{tok[i:i+3]}", 0.5))
    for i in range(len(content_tokens) - 1):
        features.append((f"b:{content_tokens[i]}_{content_tokens[i+1]}", 1.5))

    if not features:
        for tok in raw_tokens:
            features.append((f"w:{tok}", 1.0))

    for feat, weight in features:
        digest = hashlib.blake2b(feat.encode("utf-8"), digest_size=8).digest()
        val = int.from_bytes(digest, "little")
        idx = val % dim
        sign = 1.0 if ((val >> 8) & 1) == 0 else -1.0
        vec[idx] += sign * weight

    norm = float(np.linalg.norm(vec))
    if norm > 1e-9:
        vec /= norm
    return vec.tolist()


async def compute_embeddings(texts: Sequence[str]) -> List[List[float]]:
    if not texts:
        return []
    provider = settings.resolved_llm_provider()
    if provider == "openai" and settings.openai_api_key.strip():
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
                if resp.status_code == 200:
                    data = resp.json()
                    items = sorted(data["data"], key=lambda x: x["index"])
                    return [item["embedding"] for item in items]
        except Exception:
            pass
    return [_local_dense_embedding(t) for t in texts]


def compute_embeddings_sync(texts: Sequence[str]) -> List[List[float]]:
    return [_local_dense_embedding(t) for t in texts]


def _cosine_similarity(vec_a: List[float], vec_b: List[float]) -> float:
    if not vec_a or not vec_b or len(vec_a) != len(vec_b):
        return 0.0
    a = np.asarray(vec_a, dtype=np.float32)
    b = np.asarray(vec_b, dtype=np.float32)
    denom = float(np.linalg.norm(a) * np.linalg.norm(b))
    if denom <= 1e-9:
        return 0.0
    return max(0.0, float(np.dot(a, b) / denom))


def _tfidf_cosine_top_k(query: str, docs: List[str]) -> List[float]:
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
    limit = top_k or settings.top_k_chunks
    doc_dims = db.execute(
        select(Document.vector_dim).where(Document.org_id == org_id).distinct()
    ).scalars().all()
    if not doc_dims:
        return []

    sparse_idx, sparse_val = build_sparse_vector(query)
    seen_ids: set[str] = set()
    candidates: List[Dict[str, Any]] = []
    query_vecs_by_dim: Dict[int, List[float]] = {}

    for dim in set(doc_dims):
        if dim == LOCAL_EMBED_DIM:
            q_vec = _local_dense_embedding(query, dim=LOCAL_EMBED_DIM)
        else:
            q_vecs = await compute_embeddings([query])
            q_vec = q_vecs[0] if len(q_vecs[0]) == dim else _local_dense_embedding(query, dim=dim)
        query_vecs_by_dim[dim] = q_vec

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
        return []

    contents = [c["content"] for c in candidates]
    tfidf_scores = _tfidf_cosine_top_k(query, contents)
    q_tokens = set(tokenize(query))

    results: List[RetrievedChunk] = []
    for i, cand in enumerate(candidates):
        c_tokens = set(tokenize(cand["content"]))
        overlap = (len(q_tokens & c_tokens) / len(q_tokens)) if q_tokens else 0.0
        q_vec = query_vecs_by_dim[cand["_dim"]]
        v_score = _cosine_similarity(q_vec, cand.get("dense_vector", []))
        kw_score = 0.55 * tfidf_scores[i] + 0.45 * overlap
        combined = 0.58 * kw_score + 0.42 * v_score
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
            )
        )

    results.sort(key=lambda c: c.combined_score, reverse=True)
    return results[:limit]
