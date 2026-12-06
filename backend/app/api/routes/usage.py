"""Usage analytics & query audit log endpoints (strictly tenant-scoped)."""

from __future__ import annotations

import json
from typing import Any, Dict

from fastapi import APIRouter, Depends
from sqlalchemy import case, func, select
from sqlalchemy.orm import Session

from app.api.deps import get_current_org
from app.db.models import Organization, UsageLog
from app.db.session import get_db


router = APIRouter(prefix="/api/usage", tags=["usage"])


@router.get("")
def get_usage_metrics(
    current_org: Organization = Depends(get_current_org),
    db: Session = Depends(get_db),
) -> Dict[str, Any]:
    """Aggregate tenant-scoped question analytics (grounded answers, conversational, fallback, errors)."""
    stats = db.execute(
        select(
            func.count(UsageLog.id).label("questions_asked"),
            func.coalesce(func.sum(case((UsageLog.status == "answered", 1), else_=0)), 0).label("questions_answered"),
            func.coalesce(func.sum(case((UsageLog.status == "conversational", 1), else_=0)), 0).label("conversational"),
            func.coalesce(func.sum(case((UsageLog.status == "unable_to_answer", 1), else_=0)), 0).label("unable_to_answer"),
            func.coalesce(func.sum(case((UsageLog.status == "error", 1), else_=0)), 0).label("errors"),
            func.coalesce(func.avg(UsageLog.latency_ms), 0).label("avg_latency_ms"),
        ).where(UsageLog.org_id == current_org.id)
    ).one()

    recent_rows = db.execute(
        select(UsageLog)
        .where(UsageLog.org_id == current_org.id)
        .order_by(UsageLog.id.desc())
        .limit(20)
    ).scalars().all()

    recent_list = [
        {
            "id": r.id,
            "question": r.question,
            "question_type": r.question_type,
            "status": r.status,
            "decision_summary": json.loads(r.decision_summary_json or "{}"),
            "citations": json.loads(r.citations_json or "[]"),
            "latency_ms": r.latency_ms,
            "created_at": r.created_at.isoformat(),
        }
        for r in recent_rows
    ]

    return {
        "summary": {
            "questions_asked": int(stats.questions_asked or 0),
            "questions_answered": int(stats.questions_answered or 0),
            "conversational": int(stats.conversational or 0),
            "unable_to_answer": int(stats.unable_to_answer or 0),
            "errors": int(stats.errors or 0),
            "avg_latency_ms": int(round(float(stats.avg_latency_ms or 0))),
        },
        "recent_questions": recent_list,
    }
