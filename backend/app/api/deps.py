"""FastAPI dependencies for DB session and authenticated tenant resolution."""

from __future__ import annotations

from fastapi import Depends, HTTPException, Request, status
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.core.security import extract_bearer_or_cookie_token, verify_session_token
from app.db.models import Organization
from app.db.session import get_db


def get_current_org(
    request: Request,
    db: Session = Depends(get_db),
) -> Organization:
    token = extract_bearer_or_cookie_token(request)
    payload = verify_session_token(token)
    org_id = int(payload["org_id"])
    org = db.execute(select(Organization).where(Organization.id == org_id)).scalar_one_or_none()
    if org is None:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Organization account no longer exists.",
        )
    return org
