"""Document & knowledge base schemas."""

from __future__ import annotations

from typing import List
from pydantic import BaseModel


class DocumentOut(BaseModel):
    id: int
    filename: str
    file_size_bytes: int
    page_count: int
    chunk_count: int
    status: str
    created_at: str


class KnowledgeLimitsOut(BaseModel):
    current_docs: int
    max_docs_per_org: int
    max_pages_per_pdf: int
    max_pdf_size_mb: int


class DocumentListOut(BaseModel):
    documents: List[DocumentOut]
    limits: KnowledgeLimitsOut
