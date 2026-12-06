"""Assistant token management, embed snippet generation, and public metadata endpoints."""

from __future__ import annotations

import logging
from typing import Any, Dict
from urllib.parse import urlparse

from fastapi import APIRouter, Depends, Request
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.api.deps import get_current_org
from app.core.config import settings
from app.core.security import generate_assistant_token
from app.db.models import Assistant, Document, Organization
from app.db.session import get_db
from app.services.pipeline import resolve_assistant_by_token


router = APIRouter(prefix="/api/assistant", tags=["assistant"])
logger = logging.getLogger("akda.assistant")


def _resolve_frontend_base_url(request: Request) -> str:
    """Resolve visitor-facing frontend origin via proxy headers before falling back to APP_BASE_URL."""
    xf_host = (request.headers.get("x-forwarded-host") or "").split(",")[0].strip()
    if xf_host and not xf_host.startswith("testserver"):
        xf_proto = (request.headers.get("x-forwarded-proto") or "").split(",")[0].strip() or "https"
        return f"{xf_proto}://{xf_host}".rstrip("/")

    for hdr in ("origin", "referer"):
        raw = (request.headers.get(hdr) or "").strip()
        if raw:
            parsed = urlparse(raw)
            if parsed.scheme and parsed.netloc and parsed.netloc != "testserver":
                return f"{parsed.scheme}://{parsed.netloc}".rstrip("/")

    return settings.app_base_url.rstrip("/")


def _build_assistant_bundle(request: Request, token: str) -> Dict[str, Any]:
    """Build the shareable assistant URL plus ready-to-copy iframe and floating JS snippets."""
    frontend_base = _resolve_frontend_base_url(request)
    assistant_url = f"{frontend_base}/assistant/{token}"
    embed_iframe = (
        f'<iframe\n'
        f'  src="{assistant_url}?embed=1"\n'
        f'  title="AI Knowledge & Decision Assistant"\n'
        f'  width="420"\n'
        f'  height="620"\n'
        f'  style="border:1px solid #d0d7de;border-radius:14px;box-shadow:0 12px 32px rgba(0,0,0,0.12);"\n'
        f'  loading="lazy"\n'
        f'></iframe>'
    )
    embed_script = (
        f'<script\n'
        f'  src="{frontend_base}/embed.js"\n'
        f'  data-assistant-token="{token}"\n'
        f'  data-base-url="{frontend_base}"\n'
        f'  defer\n'
        f'></script>'
    )
    return {
        "token": token,
        "assistant_url": assistant_url,
        "iframe_embed_code": embed_iframe,
        "script_embed_code": embed_script,
    }


@router.get("")
def get_assistant_config(
    request: Request,
    current_org: Organization = Depends(get_current_org),
    db: Session = Depends(get_db),
) -> Dict[str, Any]:
    assistant = db.execute(
        select(Assistant).where(Assistant.org_id == current_org.id)
    ).scalar_one_or_none()
    if assistant is None:
        assistant = Assistant(org_id=current_org.id, token=generate_assistant_token(), is_active=True)
        db.add(assistant)
        db.commit()
        db.refresh(assistant)
        logger.info("Created initial assistant token for org=%s", current_org.id)

    bundle = _build_assistant_bundle(request, assistant.token)
    bundle["organization_name"] = current_org.name
    bundle["is_active"] = assistant.is_active
    return bundle


@router.post("/regenerate")
def regenerate_assistant_token(
    request: Request,
    current_org: Organization = Depends(get_current_org),
    db: Session = Depends(get_db),
) -> Dict[str, Any]:
    new_token = generate_assistant_token()
    assistant = db.execute(
        select(Assistant).where(Assistant.org_id == current_org.id)
    ).scalar_one_or_none()
    if assistant is None:
        assistant = Assistant(org_id=current_org.id, token=new_token, is_active=True)
        db.add(assistant)
    else:
        assistant.token = new_token
    db.commit()
    logger.info("Regenerated assistant token for org=%s", current_org.id)

    bundle = _build_assistant_bundle(request, new_token)
    bundle["organization_name"] = current_org.name
    bundle["is_active"] = True
    bundle["message"] = "Assistant token regenerated. Previous URLs and embeds have been invalidated."
    return bundle


@router.get("/public/{token}")
def get_public_assistant_metadata(token: str, db: Session = Depends(get_db)) -> Dict[str, Any]:
    """Return safe public metadata (org name and uploaded PDF filenames) for a visitor assistant."""
    assistant, org = resolve_assistant_by_token(db, token)
    doc_filenames = list(
        db.execute(
            select(Document.filename).where(Document.org_id == org.id).order_by(Document.id.asc())
        ).scalars().all()
    )
    return {
        "organization_name": org.name,
        "active": assistant.is_active,
        "document_filenames": doc_filenames,
        "welcome_message": (
            f"Hello! Ask me anything about {org.name} policies, eligibility rules, or procedures."
        ),
    }
