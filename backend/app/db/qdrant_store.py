"""Qdrant Vector Database store with strict per-organization payload filtering."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List

from qdrant_client import QdrantClient
from qdrant_client.http import models as qm

from app.core.config import settings


_qdrant_client: QdrantClient | None = None


def configure_qdrant(client: QdrantClient | None = None) -> QdrantClient:
    """Configure or reset the singleton QdrantClient (supports server URL, local path, or :memory:)."""
    global _qdrant_client
    close_qdrant()
    if client is not None:
        _qdrant_client = client
        return _qdrant_client

    if settings.qdrant_url.strip():
        _qdrant_client = QdrantClient(
            url=settings.qdrant_url.strip(),
            api_key=settings.qdrant_api_key.strip() or None,
            timeout=10.0,
        )
    else:
        qpath = Path(settings.qdrant_path)
        qpath.mkdir(parents=True, exist_ok=True)
        _qdrant_client = QdrantClient(path=str(qpath))
    return _qdrant_client


def close_qdrant() -> None:
    global _qdrant_client
    if _qdrant_client is not None:
        try:
            _qdrant_client.close()
        except Exception:
            pass
        _qdrant_client = None


def get_qdrant_client() -> QdrantClient:
    global _qdrant_client
    if _qdrant_client is None:
        return configure_qdrant()
    return _qdrant_client


def collection_name_for_dim(vector_dim: int) -> str:
    return f"{settings.qdrant_collection}_{vector_dim}"


def ensure_collection(vector_dim: int) -> str:
    client = get_qdrant_client()
    cname = collection_name_for_dim(vector_dim)
    existing = {c.name for c in client.get_collections().collections}
    if cname not in existing:
        client.create_collection(
            collection_name=cname,
            vectors_config=qm.VectorParams(size=vector_dim, distance=qm.Distance.COSINE),
        )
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
    Upsert chunk vectors into Qdrant with mandatory org_id & doc_id payload metadata.
    Each record: {chunk_id, page_number, chunk_index, content, vector}
    """
    if not records:
        return
    vector_dim = len(records[0]["vector"])
    cname = ensure_collection(vector_dim)
    client = get_qdrant_client()

    points = [
        qm.PointStruct(
            id=int(rec["chunk_id"]),
            vector=[float(x) for x in rec["vector"]],
            payload={
                "org_id": int(org_id),
                "doc_id": int(doc_id),
                "chunk_id": int(rec["chunk_id"]),
                "filename": filename,
                "page_number": int(rec["page_number"]),
                "chunk_index": int(rec["chunk_index"]),
                "content": rec["content"],
            },
        )
        for rec in records
    ]
    client.upsert(collection_name=cname, points=points, wait=True)


def search_org_vectors(
    org_id: int,
    query_vector: List[float],
    top_k: int = 12,
) -> Dict[int, float]:
    """
    Query Qdrant STRICTLY filtered by `org_id`.
    Returns mapping of chunk_id -> cosine similarity score [0..1].
    """
    if not query_vector:
        return {}
    vector_dim = len(query_vector)
    cname = collection_name_for_dim(vector_dim)
    client = get_qdrant_client()
    existing = {c.name for c in client.get_collections().collections}
    if cname not in existing:
        return {}

    tenant_filter = qm.Filter(
        must=[qm.FieldCondition(key="org_id", match=qm.MatchValue(value=int(org_id)))]
    )

    response = client.query_points(
        collection_name=cname,
        query=[float(x) for x in query_vector],
        query_filter=tenant_filter,
        limit=top_k,
        with_payload=True,
    )
    scores: Dict[int, float] = {}
    for pt in response.points:
        payload = pt.payload or {}
        # Double-check tenant isolation at application boundary too
        if int(payload.get("org_id", -1)) != int(org_id):
            continue
        cid = int(payload.get("chunk_id", pt.id))
        scores[cid] = max(0.0, float(pt.score))
    return scores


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
