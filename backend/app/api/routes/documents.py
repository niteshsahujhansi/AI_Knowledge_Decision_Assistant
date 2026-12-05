"""Tenant-scoped Knowledge Base PDF upload, listing, replacement, and deletion routes."""

from __future__ import annotations

from typing import Any, Dict, Optional

from fastapi import APIRouter, Depends, File, Form, HTTPException, UploadFile, status
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from app.api.deps import get_current_org
from app.core.config import settings
from app.db.models import Document, DocumentChunk, Organization
from app.db.qdrant_store import delete_document_vectors, upsert_chunk_vectors
from app.db.session import get_db
from app.services.pdf_processor import remove_stored_file, validate_and_process_pdf
from app.services.retrieval import compute_embeddings


router = APIRouter(prefix="/api/documents", tags=["documents"])


def _doc_to_dict(doc: Document) -> Dict[str, Any]:
    return {
        "id": doc.id,
        "filename": doc.filename,
        "file_size_bytes": doc.file_size_bytes,
        "page_count": doc.page_count,
        "chunk_count": doc.chunk_count,
        "status": doc.status,
        "created_at": doc.created_at.isoformat(),
    }


@router.get("")
def list_documents(
    current_org: Organization = Depends(get_current_org),
    db: Session = Depends(get_db),
) -> Dict[str, Any]:
    docs = db.execute(
        select(Document)
        .where(Document.org_id == current_org.id)
        .order_by(Document.created_at.desc(), Document.id.desc())
    ).scalars().all()

    return {
        "documents": [_doc_to_dict(d) for d in docs],
        "limits": {
            "current_docs": len(docs),
            "max_docs_per_org": settings.max_docs_per_org,
            "max_pages_per_pdf": settings.max_pages_per_pdf,
            "max_pdf_size_mb": settings.max_pdf_size_mb,
        },
    }


@router.post("", status_code=status.HTTP_201_CREATED)
async def upload_document(
    file: UploadFile = File(...),
    replace_doc_id: Optional[int] = Form(default=None),
    current_org: Organization = Depends(get_current_org),
    db: Session = Depends(get_db),
) -> Dict[str, Any]:
    org_id = current_org.id
    raw_bytes = await file.read()

    existing_count = db.execute(
        select(func.count(Document.id)).where(Document.org_id == org_id)
    ).scalar_one()

    old_doc: Document | None = None
    if replace_doc_id is not None:
        old_doc = db.execute(
            select(Document).where(Document.id == replace_doc_id, Document.org_id == org_id)
        ).scalar_one_or_none()
        if old_doc is None:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail="Document to replace was not found in your organization.",
            )

    processed = validate_and_process_pdf(
        org_id=org_id,
        raw_bytes=raw_bytes,
        original_filename=file.filename or "document.pdf",
        existing_doc_count=int(existing_count),
        replacing=replace_doc_id is not None,
    )

    try:
        embeddings = await compute_embeddings([c.content for c in processed.chunks])
    except Exception as exc:
        remove_stored_file(processed.storage_path)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Failed to index document embeddings: {exc}",
        )

    vector_dim = len(embeddings[0]) if embeddings else 384

    old_storage_path = None
    old_vector_dim = 384
    if old_doc is not None:
        old_storage_path = old_doc.storage_path
        old_vector_dim = old_doc.vector_dim
        db.delete(old_doc)
        db.flush()

    doc = Document(
        org_id=org_id,
        filename=processed.filename,
        storage_path=processed.storage_path,
        file_size_bytes=processed.file_size_bytes,
        page_count=processed.page_count,
        chunk_count=len(processed.chunks),
        vector_dim=vector_dim,
        status="ready",
    )
    db.add(doc)
    db.flush()

    qdrant_records = []
    for chunk, emb in zip(processed.chunks, embeddings):
        chunk_row = DocumentChunk(
            org_id=org_id,
            doc_id=doc.id,
            filename=processed.filename,
            page_number=chunk.page_number,
            chunk_index=chunk.chunk_index,
            content=chunk.content,
        )
        db.add(chunk_row)
        db.flush()
        qdrant_records.append(
            {
                "chunk_id": chunk_row.id,
                "page_number": chunk.page_number,
                "chunk_index": chunk.chunk_index,
                "content": chunk.content,
                "vector": emb,
            }
        )

    try:
        upsert_chunk_vectors(
            org_id=org_id,
            doc_id=doc.id,
            filename=processed.filename,
            records=qdrant_records,
        )
        db.commit()
        db.refresh(doc)
    except Exception as exc:
        db.rollback()
        remove_stored_file(processed.storage_path)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Failed to store vectors in Qdrant: {exc}",
        )

    if old_doc is not None:
        delete_document_vectors(org_id=org_id, doc_id=replace_doc_id, vector_dim=old_vector_dim)
        if old_storage_path:
            remove_stored_file(old_storage_path)

    return {"message": "PDF uploaded and indexed in Qdrant successfully.", "document": _doc_to_dict(doc)}


@router.delete("/{doc_id}")
def delete_document(
    doc_id: int,
    current_org: Organization = Depends(get_current_org),
    db: Session = Depends(get_db),
) -> Dict[str, str]:
    doc = db.execute(
        select(Document).where(Document.id == doc_id, Document.org_id == current_org.id)
    ).scalar_one_or_none()
    if doc is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Document not found in your organization.",
        )

    filename = doc.filename
    storage_path = doc.storage_path
    vector_dim = doc.vector_dim

    db.delete(doc)
    db.commit()
    delete_document_vectors(org_id=current_org.id, doc_id=doc_id, vector_dim=vector_dim)
    remove_stored_file(storage_path)
    return {"message": f"Deleted '{filename}' from SQLAlchemy and Qdrant."}
