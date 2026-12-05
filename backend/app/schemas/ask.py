"""Visitor question & decision pipeline schemas."""

from __future__ import annotations

from typing import Any, Dict, List
from pydantic import BaseModel, Field


class AskRequest(BaseModel):
    token: str = Field(..., min_length=5, max_length=200)
    question: str = Field(..., max_length=2500)


class CitationOut(BaseModel):
    doc_id: int
    filename: str
    page_number: int
    reference: str
    relevance_score: float
    excerpt: str


class AskResponseOut(BaseModel):
    organization_name: str
    status: str
    grounded: bool
    answer: str
    citations: List[CitationOut]
    pipeline_trace: Dict[str, Any]
