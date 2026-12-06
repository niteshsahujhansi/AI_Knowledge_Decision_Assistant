"""Qdrant Hybrid Vector Database store (Dense + Sparse IDF + RRF) with strict org_id isolation.

Storage & Isolation Guarantees:
- Each embedding dimension gets its own Qdrant collection (`{prefix}_hybrid_{dim}`) so tenants
  can upgrade between 384-dim local vectors, 1536-dim OpenAI, and 3072-dim Gemini embeddings
  without schema collisions.
- Every point carries both `dense` (cosine) and `sparse` (`Modifier.IDF`) named vectors alongside
  integer payload fields `org_id` and `doc_id` (indexed when using remote Qdrant server).
- Tenant isolation is enforced inside every `Prefetch` filter (`org_id == X`) AND verified by a
  defensive post-filter check on returned points so cross-tenant leaks cannot occur.
"""

from __future__ import annotations

import logging
import time
import uuid
from pathlib import Path
from typing import Any, Dict, List

from qdrant_client import QdrantClient
from qdrant_client.http import models as qm

from app.core.config import settings


_qdrant_client: QdrantClient | None = None
logger = logging.getLogger("akda.qdrant")


def close_qdrant() -> None:
    global _qdrant_client
    if _qdrant_client is not None:
        try:
            _qdrant_client.close()
        except Exception:
            pass
        _qdrant_client = None


def configure_qdrant(client: QdrantClient | None = None) -> QdrantClient:
    """Configure or reset the singleton QdrantClient (server URL, local path, or :memory:)."""
    global _qdrant_client
    close_qdrant()
    if client is not None:
        _qdrant_client = client
        return _qdrant_client

    if settings.qdrant_url.strip():
        logger.info("Connecting to Qdrant server at %s", settings.qdrant_url.strip())
        _qdrant_client = QdrantClient(
            url=settings.qdrant_url.strip(),
            api_key=settings.qdrant_api_key.strip() or None,
            timeout=10.0,
        )
    else:
        qpath = Path(settings.qdrant_path)
        qpath.mkdir(parents=True, exist_ok=True)
        logger.info("Opening embedded Qdrant storage at %s", qpath)
        _qdrant_client = QdrantClient(path=str(qpath))
    return _qdrant_client


def get_qdrant_client() -> QdrantClient:
    global _qdrant_client
    if _qdrant_client is None:
        return configure_qdrant()
    return _qdrant_client


def collection_name_for_dim(vector_dim: int) -> str:
    """Namespace Qdrant collections by dense dimension so mixed providers coexist safely."""
    return f"{settings.qdrant_collection}_hybrid_{vector_dim}"


def make_chunk_point_id(org_id: int, doc_id: int, chunk_index: int) -> str:
    """Deterministic UUIDv5 point ID enabling idempotent re-upserts per (org, doc, chunk)."""
    return str(uuid.uuid5(uuid.NAMESPACE_DNS, f"akda:org:{org_id}:doc:{doc_id}:chunk:{chunk_index}"))


def ensure_collection(vector_dim: int) -> str:
    """Create the hybrid collection (named dense + sparse IDF vectors) if it does not yet exist."""
    client = get_qdrant_client()
    cname = collection_name_for_dim(vector_dim)
    existing = {c.name for c in client.get_collections().collections}
    if cname not in existing:
        logger.info("Creating Qdrant hybrid collection %s (dense=%s + sparse=IDF)", cname, vector_dim)
        client.create_collection(
            collection_name=cname,
            vectors_config={
                "dense": qm.VectorParams(size=vector_dim, distance=qm.Distance.COSINE),
            },
            sparse_vectors_config={
                "sparse": qm.SparseVectorParams(modifier=qm.Modifier.IDF),
            },
        )
        # Create payload indexes on remote Qdrant servers for O(log N) tenant-filtered lookups
        if settings.qdrant_url.strip():
            for field_name in ("org_id", "doc_id"):
                try:
                    client.create_payload_index(
                        collection_name=cname,
                        field_name=field_name,
                        field_schema=qm.PayloadSchemaType.INTEGER,
                    )
                except Exception:
                    pass
    return cname


def upsert_chunk_vectors(
    org_id: int,
    doc_id: int,
    filename: str,
    records: List[Dict[str, Any]],
) -> None:
    """
    Upsert chunk dense + sparse vectors and payload into Qdrant.
    Each record: {page_number, chunk_index, content, dense_vector, sparse_indices, sparse_values}
    """
    if not records:
        return
    vector_dim = len(records[0]["dense_vector"])
    cname = ensure_collection(vector_dim)
    client = get_qdrant_client()

    points = [
        qm.PointStruct(
            id=make_chunk_point_id(org_id, doc_id, int(rec["chunk_index"])),
            vector={
                "dense": [float(x) for x in rec["dense_vector"]],
                "sparse": qm.SparseVector(
                    indices=[int(i) for i in rec["sparse_indices"]],
                    values=[float(v) for v in rec["sparse_values"]],
                ),
            },
            payload={
                "org_id": int(org_id),
                "doc_id": int(doc_id),
                "filename": filename,
                "page_number": int(rec["page_number"]),
                "chunk_index": int(rec["chunk_index"]),
                "content": rec["content"],
            },
        )
        for rec in records
    ]
    t0 = time.perf_counter()
    client.upsert(collection_name=cname, points=points, wait=True)
    logger.info(
        "[Indexing: Qdrant Upsert] org=%s doc=%s collection=%s points=%s latency_ms=%.1f",
        org_id,
        doc_id,
        cname,
        len(points),
        (time.perf_counter() - t0) * 1000,
    )


def hybrid_search_org(
    org_id: int,
    dense_vector: List[float],
    sparse_indices: List[int],
    sparse_values: List[float],
    top_k: int = 8,
) -> List[Dict[str, Any]]:
    """
    Execute native Qdrant Hybrid Search (Dense + Sparse IDF Prefetch fused via RRF),
    strictly filtered by `org_id`.
    """
    if not dense_vector:
        return []
    vector_dim = len(dense_vector)
    cname = collection_name_for_dim(vector_dim)
    t0 = time.perf_counter()
    client = get_qdrant_client()
    existing = {c.name for c in client.get_collections().collections}
    if cname not in existing:
        logger.info("[Retrieval Phase 3/4: Qdrant Hybrid RRF] org=%s collection=%s skipped (not initialized)", org_id, cname)
        return []

    tenant_filter = qm.Filter(
        must=[qm.FieldCondition(key="org_id", match=qm.MatchValue(value=int(org_id)))]
    )
    # Over-fetch per branch (3x top_k) so Reciprocal Rank Fusion has rich overlap to fuse
    prefetch_limit = max(top_k * 3, 18)
    prefetches = [
        qm.Prefetch(
            query=[float(x) for x in dense_vector],
            using="dense",
            filter=tenant_filter,
            limit=prefetch_limit,
        )
    ]
    if sparse_indices:
        prefetches.append(
            qm.Prefetch(
                query=qm.SparseVector(
                    indices=[int(i) for i in sparse_indices],
                    values=[float(v) for v in sparse_values],
                ),
                using="sparse",
                filter=tenant_filter,
                limit=prefetch_limit,
            )
        )

    # Execute native Qdrant Reciprocal Rank Fusion (RRF) returning payloads + dense vectors for reranking
    response = client.query_points(
        collection_name=cname,
        prefetch=prefetches,
        query=qm.FusionQuery(fusion=qm.Fusion.RRF),
        limit=top_k,
        with_payload=True,
        with_vectors=["dense"],
    )

    candidates: List[Dict[str, Any]] = []
    for pt in response.points:
        payload = pt.payload or {}
        # Defense-in-depth: double-check tenant ownership before handing chunks back to the pipeline
        if int(payload.get("org_id", -1)) != int(org_id):
            continue
        vec_map = pt.vector if isinstance(pt.vector, dict) else {}
        candidates.append(
            {
                "point_id": str(pt.id),
                "org_id": int(payload["org_id"]),
                "doc_id": int(payload["doc_id"]),
                "filename": str(payload["filename"]),
                "page_number": int(payload["page_number"]),
                "chunk_index": int(payload["chunk_index"]),
                "content": str(payload["content"]),
                "rrf_score": float(pt.score),
                "dense_vector": vec_map.get("dense", []),
            }
        )
    top_rrf = candidates[0]["rrf_score"] if candidates else 0.0
    logger.info(
        "[Retrieval Phase 3/4: Qdrant Hybrid RRF] org=%s collection=%s prefetches=%s prefetch_limit=%s hits=%s top_rrf=%.4f latency_ms=%.1f",
        org_id,
        cname,
        len(prefetches),
        prefetch_limit,
        len(candidates),
        top_rrf,
        (time.perf_counter() - t0) * 1000,
    )
    return candidates


def delete_document_vectors(org_id: int, doc_id: int, vector_dim: int = 384) -> None:
    """Remove all Qdrant points belonging to (org_id, doc_id)."""
    client = get_qdrant_client()
    cname = collection_name_for_dim(vector_dim)
    existing = {c.name for c in client.get_collections().collections}
    if cname not in existing:
        return

    client.delete(
        collection_name=cname,
        points_selector=qm.FilterSelector(
            filter=qm.Filter(
                must=[
                    qm.FieldCondition(key="org_id", match=qm.MatchValue(value=int(org_id))),
                    qm.FieldCondition(key="doc_id", match=qm.MatchValue(value=int(doc_id))),
                ]
            )
        ),
        wait=True,
    )
