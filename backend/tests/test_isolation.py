"""Mandatory multi-tenant isolation & security tests (SQLAlchemy + Qdrant)."""

from __future__ import annotations

from app.db.qdrant_store import hybrid_search_org
from app.services.retrieval import build_sparse_vector, compute_embeddings_sync
from tests.conftest import make_pdf_bytes, register_and_auth


def test_admin_endpoints_reject_unauthenticated_and_assistant_tokens(client):
    org_a = register_and_auth(client, "Org Alpha", "alpha@example.com")
    ast_headers = {"Authorization": f"Bearer {org_a['assistant_token']}"}
    client.cookies.clear()

    for method, path in [
        ("GET", "/api/auth/me"),
        ("GET", "/api/documents"),
        ("GET", "/api/assistant"),
        ("POST", "/api/assistant/regenerate"),
        ("GET", "/api/usage"),
    ]:
        unauth = client.request(method, path)
        assert unauth.status_code == 401, f"{path} allowed unauthenticated access"

        as_ast = client.request(method, path, headers=ast_headers)
        assert as_ast.status_code == 403, f"{path} did not reject assistant token with 403"


def test_cross_tenant_knowledge_isolation_and_qdrant_filter(client):
    org_a = register_and_auth(client, "Horizon University", "aid@horizon.test")
    org_b = register_and_auth(client, "NovaCloud HR", "hr@novacloud.test")

    pdf_a = make_pdf_bytes(
        [
            "Horizon Merit Scholarship requires a 3.75 GPA and completion of 24 credits.",
            "Residence hall quiet hours begin at 10:00 PM Sunday through Thursday.",
        ],
        title="Horizon Rules",
    )
    pdf_b = make_pdf_bytes(
        [
            "NovaCloud employees receive 20 days of annual PTO and $75/day domestic meal reimbursement.",
            "Secret internal NovaCloud project codename is Project Aurora-99.",
        ],
        title="NovaCloud HR",
    )

    up_a = client.post(
        "/api/documents",
        headers=org_a["headers"],
        files={"file": ("Horizon_Rules.pdf", pdf_a, "application/pdf")},
    )
    assert up_a.status_code == 201
    doc_a_id = up_a.json()["document"]["id"]

    up_b = client.post(
        "/api/documents",
        headers=org_b["headers"],
        files={"file": ("NovaCloud_HR.pdf", pdf_b, "application/pdf")},
    )
    assert up_b.status_code == 201

    # Verify Qdrant payload filter isolation directly at the hybrid vector store layer
    q_vec = compute_embeddings_sync(["Project Aurora-99 NovaCloud PTO"])[0]
    s_idx, s_val = build_sparse_vector("Project Aurora-99 NovaCloud PTO")
    hits_for_a = {
        h["point_id"]
        for h in hybrid_search_org(
            org_id=org_a["org_id"], dense_vector=q_vec, sparse_indices=s_idx, sparse_values=s_val, top_k=10
        )
    }
    hits_for_b = {
        h["point_id"]
        for h in hybrid_search_org(
            org_id=org_b["org_id"], dense_vector=q_vec, sparse_indices=s_idx, sparse_values=s_val, top_k=10
        )
    }
    assert hits_for_a.isdisjoint(hits_for_b)
    assert len(hits_for_b) >= 1

    # Org B cannot list or delete Org A's document
    list_b = client.get("/api/documents", headers=org_b["headers"]).json()["documents"]
    assert all(d["filename"] != "Horizon_Rules.pdf" for d in list_b)

    del_cross = client.delete(f"/api/documents/{doc_a_id}", headers=org_b["headers"])
    assert del_cross.status_code == 404

    # Asking Org A's assistant about Org B's secret/PTO policy MUST NOT leak Org B data
    ask_a_about_b = client.post(
        "/api/ask",
        json={
            "token": org_a["assistant_token"],
            "question": "What is Project Aurora-99 and how many days of PTO do NovaCloud employees get?",
        },
    )
    assert ask_a_about_b.status_code == 200
    body_ab = ask_a_about_b.json()
    assert body_ab["grounded"] is False
    assert body_ab["status"] == "unable_to_answer"
    assert body_ab["citations"] == []
    assert "Aurora-99" not in body_ab["answer"]

    # Asking Org B's assistant about Org A's residence hall quiet hours MUST NOT leak Org A data
    ask_b_about_a = client.post(
        "/api/ask",
        json={
            "token": org_b["assistant_token"],
            "question": "What are the residence hall quiet hours and merit scholarship GPA?",
        },
    )
    assert ask_b_about_a.status_code == 200
    body_ba = ask_b_about_a.json()
    assert body_ba["grounded"] is False
    assert body_ba["status"] == "unable_to_answer"
    assert body_ba["citations"] == []
    assert "10:00 PM" not in body_ba["answer"]


def test_token_regeneration_invalidates_previous_token(client):
    org = register_and_auth(client, "Secure Org", "sec@example.com")
    old_token = org["assistant_token"]

    regen = client.post("/api/assistant/regenerate", headers=org["headers"])
    assert regen.status_code == 200
    new_token = regen.json()["token"]
    assert new_token != old_token
    assert new_token.startswith("ast_")

    assert client.get(f"/api/assistant/public/{old_token}").status_code == 404
    assert client.post("/api/ask", json={"token": old_token, "question": "Hello?"}).status_code == 404

    new_meta = client.get(f"/api/assistant/public/{new_token}")
    assert new_meta.status_code == 200
    assert new_meta.json()["organization_name"] == "Secure Org"
