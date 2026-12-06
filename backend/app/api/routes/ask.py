"""Public visitor question-answering endpoint (validated strictly via assistant token)."""

from __future__ import annotations

from typing import Any, Dict

from fastapi import APIRouter, Depends
from sqlalchemy.orm import Session

from app.db.session import get_db
from app.schemas.ask import AskRequest
from app.services.pipeline import process_visitor_question


router = APIRouter(prefix="/api", tags=["ask"])


@router.post("/ask")
async def ask_assistant(payload: AskRequest, db: Session = Depends(get_db)) -> Dict[str, Any]:
    """Process a visitor question + optional multi-turn history through the full AI pipeline."""
    return await process_visitor_question(
        db=db,
        token=payload.token,
        raw_question=payload.question,
        history=[turn.model_dump() for turn in payload.history],
    )
