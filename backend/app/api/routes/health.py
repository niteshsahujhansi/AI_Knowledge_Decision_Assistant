"""Health and dependency readiness check endpoint."""

from __future__ import annotations

from typing import Any, Dict

from fastapi import APIRouter, Depends
from sqlalchemy import text
from sqlalchemy.orm import Session

from app.core.config import settings
from app.db.qdrant_store import get_qdrant_client
from app.db.session import get_db


router = APIRouter(prefix="/api", tags=["health"])


@router.get("/health")
def health_check(db: Session = Depends(get_db)) -> Dict[str, Any]:
    db_ok = True
    try:
        db.execute(text("SELECT 1"))
    except Exception:
        db_ok = False

    qdrant_ok = True
    try:
        get_qdrant_client().get_collections()
    except Exception:
        qdrant_ok = False

    return {
        "status": "ok" if (db_ok and qdrant_ok) else "degraded",
        "allow_local_fallback": settings.allow_local_fallback,
        "decision_model_enabled": settings.enable_decision_model,
        "llm_provider": settings.resolved_llm_provider(),
        "system1_provider": settings.resolved_system1_provider(),
        "vector_db": "qdrant_hybrid_rrf",
        "orm": "sqlalchemy",
        "dependencies": {
            "sqlalchemy": "up" if db_ok else "down",
            "qdrant": "up" if qdrant_ok else "down",
        },
        "limits": {
            "max_docs_per_org": settings.max_docs_per_org,
            "max_pages_per_pdf": settings.max_pages_per_pdf,
            "max_pdf_size_mb": settings.max_pdf_size_mb,
        },
    }
