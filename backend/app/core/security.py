"""Password hashing, HMAC session tokens, and opaque assistant token helpers.

Security Boundaries:
- Passwords use salted PBKDF2-HMAC-SHA256 (`120_000` iterations) and constant-time digest checks.
- Admin session tokens carry the `adm_` prefix and an HMAC-SHA256 signature with 7-day expiry.
- Public visitor assistant tokens carry the `ast_` prefix (random 24-byte URL-safe secret) and
  are explicitly rejected with HTTP 403 by `verify_session_token` if presented to admin endpoints.
"""

from __future__ import annotations

import base64
import hashlib
import hmac
import json
import secrets
import time
from typing import Any

from fastapi import HTTPException, Request, status

from app.core.config import settings


SESSION_TTL_SECONDS = 60 * 60 * 24 * 7  # 7 days
PBKDF2_ITERATIONS = 120_000


def hash_password(password: str) -> str:
    salt = secrets.token_hex(16)
    dk = hashlib.pbkdf2_hmac(
        "sha256", password.encode("utf-8"), salt.encode("utf-8"), PBKDF2_ITERATIONS
    )
    return f"pbkdf2_sha256${PBKDF2_ITERATIONS}${salt}${dk.hex()}"


def verify_password(password: str, stored_hash: str) -> bool:
    try:
        algo, iter_str, salt, hex_digest = stored_hash.split("$", 3)
        if algo != "pbkdf2_sha256":
            return False
        iterations = int(iter_str)
        dk = hashlib.pbkdf2_hmac(
            "sha256", password.encode("utf-8"), salt.encode("utf-8"), iterations
        )
        return hmac.compare_digest(dk.hex(), hex_digest)
    except Exception:
        return False


def _b64url_encode(data: bytes) -> str:
    return base64.urlsafe_b64encode(data).rstrip(b"=").decode("ascii")


def _b64url_decode(data: str) -> bytes:
    padding = "=" * (-len(data) % 4)
    return base64.urlsafe_b64decode(data + padding)


def create_session_token(org_id: int, email: str, org_name: str) -> str:
    """Issue a signed `adm_` HMAC-SHA256 token scoped to an organization admin session."""
    payload = {
        "typ": "org_admin",
        "org_id": org_id,
        "email": email,
        "name": org_name,
        "iat": int(time.time()),
        "exp": int(time.time()) + SESSION_TTL_SECONDS,
    }
    payload_b64 = _b64url_encode(json.dumps(payload, separators=(",", ":")).encode("utf-8"))
    sig = hmac.new(
        settings.app_secret_key.encode("utf-8"),
        payload_b64.encode("ascii"),
        hashlib.sha256,
    ).digest()
    return f"adm_{payload_b64}.{_b64url_encode(sig)}"


def verify_session_token(token: str) -> dict[str, Any]:
    """Validate an `adm_` token; explicitly forbid `ast_` visitor tokens with 403 Forbidden."""
    if not token:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Authentication required.",
        )
    if token.startswith("ast_"):
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Assistant tokens cannot access administrative endpoints.",
        )
    if not token.startswith("adm_"):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid session token format.",
        )
    raw = token[len("adm_") :]
    parts = raw.split(".")
    if len(parts) != 2:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Malformed session token.",
        )
    payload_b64, sig_b64 = parts
    expected_sig = hmac.new(
        settings.app_secret_key.encode("utf-8"),
        payload_b64.encode("ascii"),
        hashlib.sha256,
    ).digest()
    try:
        provided_sig = _b64url_decode(sig_b64)
    except Exception:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid session signature.",
        )
    if not hmac.compare_digest(expected_sig, provided_sig):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid or tampered session token.",
        )
    try:
        payload = json.loads(_b64url_decode(payload_b64).decode("utf-8"))
    except Exception:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Corrupt session payload.",
        )
    if payload.get("typ") != "org_admin" or int(payload.get("exp", 0)) < int(time.time()):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Session expired. Please log in again.",
        )
    return payload


def generate_assistant_token() -> str:
    """Generate an opaque random assistant token revealing zero org/credential/doc info."""
    return f"ast_{secrets.token_urlsafe(24)}"


def extract_bearer_or_cookie_token(request: Request) -> str:
    auth_header = request.headers.get("Authorization", "").strip()
    if auth_header.lower().startswith("bearer "):
        return auth_header[7:].strip()
    cookie_token = request.cookies.get("org_session", "").strip()
    if cookie_token:
        return cookie_token
    return ""
