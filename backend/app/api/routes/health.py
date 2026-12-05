"""Health and engine configuration endpoint."""

from __future__ import annotations

from typing import Any, Dict

from fastapi import APIRouter

from app.core.config import settings


router = APIRouter(prefix="/api", tags=["health"])


@router.get("/health")
def health_check() -> Dict[str, Any]:
    return {
        "status": "ok",
        "llm_provider": settings.resolved_llm_provider(),
        "system1_provider": settings.resolved_system1_provider(),
        "vector_db": "qdrant",
        "orm": "sqlalchemy",
        "limits": {
            "max_docs_per_org": settings.max_docs_per_org,
            "max_pages_per_pdf": settings.max_pages_per_pdf,
            "max_pdf_size_mb": settings.max_pdf_size_mb,
        },
    }
