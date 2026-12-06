"""Organization account registration, login, logout, and profile endpoints."""

from __future__ import annotations

import logging
from typing import Any, Dict

from fastapi import APIRouter, Depends, HTTPException, Response, status
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.api.deps import get_current_org
from app.core.config import settings
from app.core.security import (
    create_session_token,
    generate_assistant_token,
    hash_password,
    verify_password,
)
from app.db.models import Assistant, Organization
from app.db.session import get_db
from app.schemas.auth import LoginRequest, RegisterRequest


router = APIRouter(prefix="/api/auth", tags=["auth"])
logger = logging.getLogger("akda.auth")


def _set_session_cookie(response: Response, token: str) -> None:
    """Set HttpOnly SameSite=Lax admin cookie (`Secure` enabled automatically over HTTPS)."""
    is_https = settings.app_base_url.strip().lower().startswith("https://")
    response.set_cookie(
        key="org_session",
        value=token,
        httponly=True,
        samesite="lax",
        secure=is_https,
        max_age=60 * 60 * 24 * 7,
        path="/",
    )


@router.post("/register", status_code=status.HTTP_201_CREATED)
def register_org(
    payload: RegisterRequest,
    response: Response,
    db: Session = Depends(get_db),
) -> Dict[str, Any]:
    """Create a new organization tenant, provision its initial `ast_` token, and sign in."""
    org_name = payload.organization_name.strip()
    email = payload.email.strip().lower()
    if "@" not in email or "." not in email.split("@")[-1]:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Please enter a valid organization email address.",
        )

    existing = db.execute(select(Organization).where(Organization.email == email)).scalar_one_or_none()
    if existing is not None:
        logger.warning("Registration conflict: duplicate email domain=%s", email.split("@")[-1])
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="An organization account with this email already exists.",
        )

    org = Organization(name=org_name, email=email, password_hash=hash_password(payload.password))
    db.add(org)
    db.flush()

    assistant_token = generate_assistant_token()
    db.add(Assistant(org_id=org.id, token=assistant_token, is_active=True))
    db.commit()
    db.refresh(org)
    logger.info("Registered organization org_id=%s name=%r", org.id, org.name)

    session_token = create_session_token(org_id=org.id, email=org.email, org_name=org.name)
    _set_session_cookie(response, session_token)
    return {
        "access_token": session_token,
        "organization": {
            "id": org.id,
            "name": org.name,
            "email": org.email,
            "created_at": org.created_at.isoformat(),
        },
        "assistant_token": assistant_token,
    }


@router.post("/login")
def login_org(
    payload: LoginRequest,
    response: Response,
    db: Session = Depends(get_db),
) -> Dict[str, Any]:
    """Verify organization credentials via PBKDF2 and issue an `adm_` HttpOnly session cookie."""
    email = payload.email.strip().lower()
    org = db.execute(select(Organization).where(Organization.email == email)).scalar_one_or_none()

    if org is None or not verify_password(payload.password, org.password_hash):
        logger.warning("Failed login attempt domain=%s", email.split("@")[-1] if "@" in email else "unknown")
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid email or password.",
        )

    logger.info("Organization logged in org_id=%s", org.id)

    session_token = create_session_token(org_id=org.id, email=org.email, org_name=org.name)
    _set_session_cookie(response, session_token)
    return {
        "access_token": session_token,
        "organization": {
            "id": org.id,
            "name": org.name,
            "email": org.email,
            "created_at": org.created_at.isoformat(),
        },
    }


@router.post("/logout")
def logout_org(response: Response) -> Dict[str, str]:
    response.delete_cookie("org_session", path="/")
    return {"message": "Logged out successfully."}


@router.get("/me")
def get_me(current_org: Organization = Depends(get_current_org)) -> Dict[str, Any]:
    return {
        "organization": {
            "id": current_org.id,
            "name": current_org.name,
            "email": current_org.email,
            "created_at": current_org.created_at.isoformat(),
        }
    }
