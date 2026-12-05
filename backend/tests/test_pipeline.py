"""End-to-end tests for LLM decomposition, parallel System 1 decisions, citations, and grounding."""

from __future__ import annotations

from app.services.seed import TEST_QUESTIONS_DATA, seed_demo_data


def _get_seeded_tokens(client):
    seed_demo_data()
    h_login = client.post(
        "/api/auth/login",
        json={"email": "admin@horizon.edu", "password": "HorizonDemo123!"},
    ).json()
    n_login = client.post(
        "/api/auth/login",
        json={"email": "hr@novacloud.io", "password": "NovaCloudDemo123!"},
    ).json()

    h_ast = client.get(
        "/api/assistant",
        headers={"Authorization": f"Bearer {h_login['access_token']}"},
    ).json()["token"]
    n_ast = client.get(
        "/api/assistant",
        headers={"Authorization": f"Bearer {n_login['access_token']}"},
    ).json()["token"]
    return h_login, h_ast, n_login, n_ast


def test_error_handling_empty_question_and_invalid_token(client):
    _, h_ast, _, _ = _get_seeded_tokens(client)

    empty_q = client.post("/api/ask", json={"token": h_ast, "question": "   "})
    assert empty_q.status_code == 400

    bad_tok = client.post("/api/ask", json={"token": "invalid_token", "question": "What is the policy?"})
    assert bad_tok.status_code == 401


def test_multi_condition_parallel_system1_decisions_disqualified_and_eligible(client):
    h_login, h_ast, _, n_ast = _get_seeded_tokens(client)

    resp1 = client.post(
        "/api/ask",
        json={
            "token": h_ast,
            "question": (
                "Am I eligible for the merit scholarship if I am a 2nd-year student "
                "with a 3.8 GPA and I already have a sports scholarship?"
            ),
        },
    )
    assert resp1.status_code == 200
    data1 = resp1.json()
    assert data1["grounded"] is True
    assert data1["status"] == "answered"
    assert any(c["filename"] == "Scholarship_Rules.pdf" for c in data1["citations"])

    trace1 = data1["pipeline_trace"]
    assert trace1["question_type"] == "multi_condition_decision"
    decision_types1 = {d["decision_type"] for d in trace1["parallel_decisions"]}
    assert {"classification", "boolean", "choice", "score"}.issubset(decision_types1)
    assert trace1["combined_result"]["all_conditions_met"] is False
    assert "Not Eligible" in trace1["combined_result"]["verdict"]

    resp2 = client.post(
        "/api/ask",
        json={
            "token": h_ast,
            "question": (
                "Am I eligible for the merit scholarship if I am a 3rd-year student "
                "with a 3.85 GPA and no sports scholarship?"
            ),
        },
    )
    assert resp2.status_code == 200
    data2 = resp2.json()
    assert data2["grounded"] is True
    assert data2["pipeline_trace"]["combined_result"]["all_conditions_met"] is True

    resp3 = client.post(
        "/api/ask",
        json={
            "token": n_ast,
            "question": "Will my $60 domestic business meal expense be reimbursed if I lost my receipt?",
        },
    )
    assert resp3.status_code == 200
    data3 = resp3.json()
    assert data3["grounded"] is True
    assert data3["pipeline_trace"]["combined_result"]["all_conditions_met"] is False
    assert any(c["filename"] == "Expense_Reimbursement_Rules.pdf" for c in data3["citations"])

    resp4 = client.post(
        "/api/ask",
        json={
            "token": h_ast,
            "question": "What is the campus parking permit fee for electric motorcycles?",
        },
    )
    assert resp4.status_code == 200
    data4 = resp4.json()
    assert data4["grounded"] is False
    assert data4["status"] == "unable_to_answer"
    assert data4["citations"] == []

    usage = client.get(
        "/api/usage",
        headers={"Authorization": f"Bearer {h_login['access_token']}"},
    ).json()
    assert usage["summary"]["questions_asked"] == 3
    assert usage["summary"]["questions_answered"] == 2
    assert usage["summary"]["unable_to_answer"] == 1


def test_full_sample_test_questions_suite(client):
    _, h_ast, _, n_ast = _get_seeded_tokens(client)
    for item in TEST_QUESTIONS_DATA["questions"]:
        token = h_ast if item["org"] == "horizon" else n_ast
        resp = client.post("/api/ask", json={"token": token, "question": item["question"]})
        assert resp.status_code == 200, f"Failed {item['id']}: {resp.text}"
        data = resp.json()
        if item["type"] in ("out_of_scope", "isolation_check"):
            assert data["grounded"] is False, f"{item['id']} should not be grounded"
            assert data["citations"] == []
        else:
            assert data["grounded"] is True, f"{item['id']} should be grounded"
            assert len(data["citations"]) >= 1
            assert len(data["pipeline_trace"]["parallel_decisions"]) >= 2


def test_multi_turn_follow_up_and_no_unrelated_bleed(client):
    _, h_ast, _, _ = _get_seeded_tokens(client)

    q1 = (
        "Am I eligible for the merit scholarship if I am a 2nd-year student "
        "with a 3.8 GPA and I already have a sports scholarship?"
    )
    r1 = client.post("/api/ask", json={"token": h_ast, "question": q1})
    assert r1.status_code == 200
    d1 = r1.json()
    assert d1["pipeline_trace"]["combined_result"]["all_conditions_met"] is False

    history = [
        {"role": "user", "content": q1},
        {"role": "assistant", "content": d1["answer"]},
    ]

    # Follow-up overrides only sports scholarship while inheriting GPA=3.8 & Year=2
    r2 = client.post(
        "/api/ask",
        json={
            "token": h_ast,
            "question": "What if I did not have a sports scholarship?",
            "history": history,
        },
    )
    assert r2.status_code == 200
    d2 = r2.json()
    assert d2["grounded"] is True
    assert d2["pipeline_trace"]["is_follow_up"] is True
    assert d2["pipeline_trace"]["extracted_facts"]["gpa"] == 3.8
    assert d2["pipeline_trace"]["extracted_facts"]["academic_year"] == 2
    assert d2["pipeline_trace"]["extracted_facts"]["existing_sports_scholarship"] is False
    assert d2["pipeline_trace"]["combined_result"]["all_conditions_met"] is True

    # Pronoun follow-up: "How do I apply for it?"
    r3 = client.post(
        "/api/ask",
        json={
            "token": h_ast,
            "question": "How do I apply for it?",
            "history": history,
        },
    )
    assert r3.status_code == 200
    d3 = r3.json()
    assert d3["grounded"] is True
    assert d3["pipeline_trace"]["is_follow_up"] is True
    assert any(c["filename"] == "Scholarship_Rules.pdf" for c in d3["citations"])

    # Unrelated out-of-scope question in the same chat must NOT bleed prior context
    r4 = client.post(
        "/api/ask",
        json={
            "token": h_ast,
            "question": "What is the campus parking permit fee for electric motorcycles?",
            "history": history,
        },
    )
    assert r4.status_code == 200
    d4 = r4.json()
    assert d4["grounded"] is False
    assert d4["pipeline_trace"]["is_follow_up"] is False


def test_compound_multi_question_splitting(client):
    _, h_ast, _, _ = _get_seeded_tokens(client)

    resp = client.post(
        "/api/ask",
        json={
            "token": h_ast,
            "question": "What are the residence hall quiet hours and are pets allowed?",
        },
    )
    assert resp.status_code == 200
    data = resp.json()
    assert data["grounded"] is True
    assert len(data["pipeline_trace"]["sub_queries"]) == 2
    pages = {c["page_number"] for c in data["citations"] if c["filename"] == "Campus_Housing_Policy.pdf"}
    assert {1, 2}.issubset(pages)
