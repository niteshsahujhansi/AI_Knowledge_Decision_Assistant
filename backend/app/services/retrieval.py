"""Tenant-isolated hybrid retrieval combining Qdrant vector search + BM25/TF-IDF via SQLAlchemy."""

from __future__ import annotations

import hashlib
import math
import re
from dataclasses import dataclass
from typing import Dict, List, Sequence

import httpx
import numpy as np
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.core.config import settings
from app.db.models import Document, DocumentChunk
from app.db.qdrant_store import search_org_vectors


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
    chunk_id: int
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


def _bm25_scores(query: str, docs: List[str]) -> List[float]:
    q_tokens = tokenize(query)
    if not q_tokens or not docs:
        return [0.0] * len(docs)

    doc_tokens_list = [tokenize(d) for d in docs]
    N = len(docs)
    avg_dl = sum(len(dt) for dt in doc_tokens_list) / max(N, 1)
    k1 = 1.5
    b = 0.75

    df: Dict[str, int] = {}
    for dt in doc_tokens_list:
        for t in set(dt):
            df[t] = df.get(t, 0) + 1

    raw_scores: List[float] = []
    for dt in doc_tokens_list:
        dl = len(dt)
        tf_map: Dict[str, int] = {}
        for t in dt:
            tf_map[t] = tf_map.get(t, 0) + 1
        score = 0.0
        for qt in q_tokens:
            if qt not in tf_map:
                continue
            n_q = df.get(qt, 0)
            idf = math.log((N - n_q + 0.5) / (n_q + 0.5) + 1.0)
            tf = tf_map[qt]
            denom = tf + k1 * (1.0 - b + b * (dl / max(avg_dl, 1.0)))
            score += idf * ((tf * (k1 + 1.0)) / max(denom, 1e-9))
        raw_scores.append(score)

    max_s = max(raw_scores) if raw_scores else 0.0
    if max_s <= 1e-9:
        return [0.0] * len(docs)
    return [min(1.0, s / max(max_s, 3.0)) for s in raw_scores]


def _ngram_tokens(text: str) -> List[str]:
    unigrams = tokenize(text)
    bigrams = [f"{unigrams[i]}_{unigrams[i+1]}" for i in range(len(unigrams) - 1)]
    return unigrams + bigrams


def _tfidf_cosine_scores(query: str, docs: List[str]) -> List[float]:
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
    Retrieve top-k chunks STRICTLY scoped to `org_id`.
    Combines Qdrant dense vector search (filtered by org_id) with BM25/TF-IDF lexical scoring.
    """
    limit = top_k or settings.top_k_chunks
    rows = db.execute(
        select(DocumentChunk)
        .where(DocumentChunk.org_id == org_id)
        .order_by(DocumentChunk.doc_id.asc(), DocumentChunk.page_number.asc(), DocumentChunk.chunk_index.asc())
    ).scalars().all()

    if not rows:
        return []

    # Determine vector dimensionality stored for this org's documents
    doc_dims = db.execute(
        select(Document.vector_dim).where(Document.org_id == org_id).distinct()
    ).scalars().all()
    target_dims = set(doc_dims) or {LOCAL_EMBED_DIM}

    qdrant_scores: Dict[int, float] = {}
    for dim in target_dims:
        if dim == LOCAL_EMBED_DIM:
            q_vec = _local_dense_embedding(query, dim=LOCAL_EMBED_DIM)
        else:
            q_vecs = await compute_embeddings([query])
            q_vec = q_vecs[0] if len(q_vecs[0]) == dim else _local_dense_embedding(query, dim=dim)
        hits = search_org_vectors(org_id=org_id, query_vector=q_vec, top_k=max(limit * 3, 20))
        for cid, sc in hits.items():
            qdrant_scores[cid] = max(qdrant_scores.get(cid, 0.0), sc)

    contents = [r.content for r in rows]
    tfidf_scores = _tfidf_cosine_scores(query, contents)
    bm25 = _bm25_scores(query, contents)
    q_tokens = set(tokenize(query))

    results: List[RetrievedChunk] = []
    for i, row in enumerate(rows):
        c_tokens = set(tokenize(row.content))
        overlap = (len(q_tokens & c_tokens) / len(q_tokens)) if q_tokens else 0.0
        kw_score = 0.50 * tfidf_scores[i] + 0.30 * bm25[i] + 0.20 * overlap
        v_score = qdrant_scores.get(row.id, 0.0)
        combined = 0.62 * kw_score + 0.38 * v_score
        results.append(
            RetrievedChunk(
                chunk_id=row.id,
                doc_id=row.doc_id,
                org_id=row.org_id,
                filename=row.filename,
                page_number=row.page_number,
                chunk_index=row.chunk_index,
                content=row.content,
                keyword_score=round(kw_score, 4),
                vector_score=round(v_score, 4),
                combined_score=round(combined, 4),
            )
        )

    results.sort(key=lambda c: c.combined_score, reverse=True)
    return results[:limit]
