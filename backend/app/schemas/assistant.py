"""Assistant URL, embed code, and public metadata schemas."""

from __future__ import annotations

from pydantic import BaseModel


class AssistantBundleOut(BaseModel):
    token: str
    assistant_url: str
    iframe_embed_code: str
    script_embed_code: str
    organization_name: str
    is_active: bool = True
    message: str | None = None


class PublicAssistantMetaOut(BaseModel):
    organization_name: str
    active: bool
    welcome_message: str
