"""Pytest fixtures providing isolated SQLAlchemy DB and Qdrant vector store."""

from __future__ import annotations

import io
from pathlib import Path
from typing import Dict

import pytest
from fastapi.testclient import TestClient
from qdrant_client import QdrantClient
from reportlab.lib.pagesizes import LETTER
from reportlab.pdfgen import canvas

from app.core.config import settings
from app.db.qdrant_store import close_qdrant, configure_qdrant
from app.db.session import init_db
from app.main import app


def make_pdf_bytes(pages: list[str], title: str = "Test Document") -> bytes:
    buf = io.BytesIO()
    c = canvas.Canvas(buf, pagesize=LETTER)
    for idx, text in enumerate(pages, start=1):
        c.setFont("Helvetica-Bold", 13)
        c.drawString(54, 740, f"{title} - Page {idx}")
        c.setFont("Helvetica", 10)
        y = 710
        for line in text.split("\n"):
            c.drawString(54, y, line)
            y -= 15
        c.showPage()
    c.save()
    return buf.getvalue()


@pytest.fixture()
def client(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    db_file = tmp_path / "test_app.db"
    upload_dir = tmp_path / "uploads"
    upload_dir.mkdir(parents=True, exist_ok=True)
    db_url = f"sqlite:///{db_file.as_posix()}"

    monkeypatch.setattr(settings, "database_url", db_url)
    monkeypatch.setattr(settings, "upload_dir", str(upload_dir))
    monkeypatch.setattr(settings, "qdrant_url", "")
    monkeypatch.setattr(settings, "qdrant_path", str(tmp_path / "qdrant"))
    monkeypatch.setattr(settings, "auto_seed_demo", False)
    monkeypatch.setattr(settings, "allow_local_fallback", True)
    monkeypatch.setattr(settings, "llm_provider", "local_fallback")
    monkeypatch.setattr(settings, "system1_provider", "local_system1")

    init_db(db_url)
    configure_qdrant(QdrantClient(":memory:"))

    try:
        with TestClient(app) as tc:
            yield tc
    finally:
        close_qdrant()


def register_and_auth(client: TestClient, name: str, email: str, password: str = "StrongPass123!") -> Dict:
    resp = client.post(
        "/api/auth/register",
        json={"organization_name": name, "email": email, "password": password},
    )
    assert resp.status_code == 201, resp.text
    data = resp.json()
    return {
        "org_id": data["organization"]["id"],
        "access_token": data["access_token"],
        "assistant_token": data["assistant_token"],
        "headers": {"Authorization": f"Bearer {data['access_token']}"},
    }
