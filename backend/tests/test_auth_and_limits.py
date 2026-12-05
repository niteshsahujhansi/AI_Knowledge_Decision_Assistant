"""Tests for organization authentication, PDF validation, and mandatory limits."""

from __future__ import annotations

from tests.conftest import make_pdf_bytes, register_and_auth


def test_register_login_logout_flow(client):
    org = register_and_auth(client, "Alpha Corp", "admin@alpha.com")

    me = client.get("/api/auth/me", headers=org["headers"])
    assert me.status_code == 200
    assert me.json()["organization"]["name"] == "Alpha Corp"

    dup = client.post(
        "/api/auth/register",
        json={"organization_name": "Alpha Dup", "email": "admin@alpha.com", "password": "Password123!"},
    )
    assert dup.status_code == 409

    bad_login = client.post(
        "/api/auth/login",
        json={"email": "admin@alpha.com", "password": "WrongPassword"},
    )
    assert bad_login.status_code == 401

    good_login = client.post(
        "/api/auth/login",
        json={"email": "admin@alpha.com", "password": "StrongPass123!"},
    )
    assert good_login.status_code == 200
    assert "access_token" in good_login.json()


def test_invalid_pdf_rejected(client):
    org = register_and_auth(client, "Beta Org", "admin@beta.com")

    resp = client.post(
        "/api/documents",
        headers=org["headers"],
        files={"file": ("notes.pdf", b"Not actually a PDF", "application/pdf")},
    )
    assert resp.status_code == 400
    assert "%PDF" in resp.json()["detail"] or "Invalid PDF" in resp.json()["detail"]

    empty_resp = client.post(
        "/api/documents",
        headers=org["headers"],
        files={"file": ("empty.pdf", b"", "application/pdf")},
    )
    assert empty_resp.status_code == 400


def test_pdf_size_and_page_limits(client):
    org = register_and_auth(client, "Gamma Org", "admin@gamma.com")

    oversized = b"%PDF-1.4\n" + (b"0" * (10 * 1024 * 1024 + 512))
    size_resp = client.post(
        "/api/documents",
        headers=org["headers"],
        files={"file": ("huge.pdf", oversized, "application/pdf")},
    )
    assert size_resp.status_code == 413
    assert "10 MB" in size_resp.json()["detail"]

    pdf_21_pages = make_pdf_bytes([f"Policy rule on page {i}." for i in range(1, 22)], title="Long Doc")
    page_resp = client.post(
        "/api/documents",
        headers=org["headers"],
        files={"file": ("too_many_pages.pdf", pdf_21_pages, "application/pdf")},
    )
    assert page_resp.status_code == 400
    assert "20-page limit" in page_resp.json()["detail"]


def test_max_10_documents_delete_and_replace(client):
    org = register_and_auth(client, "Delta Org", "admin@delta.com")
    sample_pdf = make_pdf_bytes(["Standard operating procedure: submit forms by Friday."])

    uploaded_ids = []
    for i in range(1, 11):
        r = client.post(
            "/api/documents",
            headers=org["headers"],
            files={"file": (f"doc_{i}.pdf", sample_pdf, "application/pdf")},
        )
        assert r.status_code == 201, f"Failed at doc {i}: {r.text}"
        uploaded_ids.append(r.json()["document"]["id"])

    r11 = client.post(
        "/api/documents",
        headers=org["headers"],
        files={"file": ("doc_11.pdf", sample_pdf, "application/pdf")},
    )
    assert r11.status_code == 400
    assert "maximum 10 PDF documents" in r11.json()["detail"]

    new_pdf = make_pdf_bytes(["Updated operating procedure: submit forms by Wednesday."])
    rep = client.post(
        "/api/documents",
        headers=org["headers"],
        data={"replace_doc_id": str(uploaded_ids[0])},
        files={"file": ("doc_1_v2.pdf", new_pdf, "application/pdf")},
    )
    assert rep.status_code == 201

    del_resp = client.delete(f"/api/documents/{uploaded_ids[1]}", headers=org["headers"])
    assert del_resp.status_code == 200

    r_after = client.post(
        "/api/documents",
        headers=org["headers"],
        files={"file": ("doc_replacement.pdf", sample_pdf, "application/pdf")},
    )
    assert r_after.status_code == 201
