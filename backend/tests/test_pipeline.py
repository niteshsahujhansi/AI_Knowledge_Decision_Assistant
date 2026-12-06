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


def test_allow_local_fallback_false_disables_local_modes(client, monkeypatch):
    from app.core.config import settings

    _, h_ast, _, _ = _get_seeded_tokens(client)

    # 1. With allow_local_fallback=False and no API keys in auto mode -> 503
    monkeypatch.setattr(settings, "allow_local_fallback", False)
    monkeypatch.setattr(settings, "llm_provider", "auto")
    monkeypatch.setattr(settings, "system1_provider", "auto")
    monkeypatch.setattr(settings, "openai_api_key", "")
    monkeypatch.setattr(settings, "gemini_api_key", "")
    monkeypatch.setattr(settings, "openai_compat_base_url", "")
    monkeypatch.setattr(settings, "typesafe_api_key", "")
    monkeypatch.setattr(settings, "laya_api_url", "")
    monkeypatch.setattr(settings, "laya_api_key", "")
    monkeypatch.setattr(settings, "enable_laya_local", False)

    health = client.get("/api/health").json()
    assert health["allow_local_fallback"] is False
    assert health["llm_provider"] == "unconfigured"
    assert health["system1_provider"] == "unconfigured"

    resp_unconf = client.post(
        "/api/ask",
        json={"token": h_ast, "question": "What are the quiet hours?"},
    )
    assert resp_unconf.status_code == 503
    assert "ALLOW_LOCAL_FALLBACK=false" in resp_unconf.json()["detail"]

    # 2. With allow_local_fallback=False and a failing external LLM call -> 502 (no silent fallback)
    monkeypatch.setattr(settings, "llm_provider", "openai")
    monkeypatch.setattr(settings, "openai_api_key", "sk-invalid-test-key")

    async def failing_openai(*args, **kwargs):
        raise RuntimeError("Simulated OpenAI outage")

    monkeypatch.setattr("app.services.llm_provider._call_openai_json", failing_openai)
    resp_llm_fail = client.post(
        "/api/ask",
        json={"token": h_ast, "question": "What are the quiet hours?"},
    )
    assert resp_llm_fail.status_code == 502
    assert "local fallback is disabled" in resp_llm_fail.json()["detail"]

    # 3. With allow_local_fallback=False, valid/mocked LLM, and failing System 1 -> 502
    monkeypatch.setattr(settings, "allow_local_fallback", False)
    monkeypatch.setattr(settings, "llm_provider", "gemini")
    monkeypatch.setattr(settings, "gemini_api_key", "fake-gemini-key")
    monkeypatch.setattr(settings, "system1_provider", "typesafe_jev")
    monkeypatch.setattr(settings, "typesafe_api_key", "fake-typesafe-key")

    async def ok_gemini_json(*args, **kwargs):
        return {
            "question_type": "direct_info",
            "intent_summary": "Check quiet hours",
            "extracted_facts": {},
            "requires_structured_decisions": True,
            "decision_tasks": [
                {
                    "id": "d1",
                    "decision_type": "score",
                    "role": "evidence_support",
                    "prompt": "How strong is the evidence?",
                    "scale": [1, 5],
                }
            ],
        }

    async def failing_jev(*args, **kwargs):
        raise RuntimeError("Simulated TypeSafe Jev outage")

    monkeypatch.setattr("app.services.llm_provider._call_gemini_json", ok_gemini_json)
    monkeypatch.setattr("app.services.system1_engine._call_typesafe_jev", failing_jev)

    resp_s1_fail = client.post(
        "/api/ask",
        json={"token": h_ast, "question": "What are the quiet hours?"},
    )
    assert resp_s1_fail.status_code == 502
    assert "typesafe_jev" in resp_s1_fail.json()["detail"]

    # Upstream 502/503 outages must be recorded in UsageLog errors telemetry
    h_login = client.post(
        "/api/auth/login",
        json={"email": "admin@horizon.edu", "password": "HorizonDemo123!"},
    ).json()
    usage = client.get(
        "/api/usage",
        headers={"Authorization": f"Bearer {h_login['access_token']}"},
    ).json()
    assert usage["summary"]["errors"] >= 2


def test_laya_cloud_provider_path(client, monkeypatch):
    from app.core.config import settings

    _, h_ast, _, _ = _get_seeded_tokens(client)

    monkeypatch.setattr(settings, "llm_provider", "local_fallback")
    monkeypatch.setattr(settings, "allow_local_fallback", True)
    monkeypatch.setattr(settings, "system1_provider", "laya_cloud")
    monkeypatch.setattr(settings, "laya_api_url", "https://example.hf.space/v1/decide")

    async def fake_laya_cloud_batch(tasks, chunks, extracted_facts):
        from app.services.system1_engine import _parse_laya_response

        fake_answers = {}
        for task in tasks:
            if task.decision_type == "score":
                fake_answers[task.id] = {"score": 4.2, "answer_confidence": 0.88}
            elif task.decision_type == "boolean":
                fake_answers[task.id] = {"choice": "true", "probabilities": {"true": 0.91, "false": 0.09}}
            else:
                val = (task.options or ["direct_info"])[0]
                fake_answers[task.id] = {"choice": val, "confidence": 0.12, "answer_confidence": 0.86}
        return [_parse_laya_response(t, fake_answers, engine="laya_cloud") for t in tasks]

    monkeypatch.setattr("app.services.system1_engine._call_laya_cloud_batch", fake_laya_cloud_batch)

    resp = client.post(
        "/api/ask",
        json={"token": h_ast, "question": "What are the quiet hours in residence halls?"},
    )
    assert resp.status_code == 200
    data = resp.json()
    assert data["grounded"] is True
    assert data["pipeline_trace"]["system1_engine"] == "laya_cloud"
    cls_dec = [d for d in data["pipeline_trace"]["parallel_decisions"] if d["decision_type"] == "classification"][0]
    assert cls_dec["confidence"] == 0.86


def test_laya_low_confidence_disqualifier_and_gemini_embeddings_strict(client, monkeypatch):
    import asyncio
    from fastapi import HTTPException
    import httpx
    from app.core.config import settings
    from app.services.retrieval import compute_embeddings
    from app.services.system1_engine import _parse_laya_response
    from app.services.llm_provider import DecisionTask

    # 1. Verify _parse_laya_response handles pass/fail labels and pipeline flags low-confidence booleans
    task = DecisionTask(
        id="d_disq",
        decision_type="boolean",
        role="disqualifier",
        prompt="Is a student with an existing sports scholarship permitted?",
    )
    parsed_fail = _parse_laya_response(
        task,
        {"d_disq": {"choice": "fail", "probabilities": {"pass": 0.12, "fail": 0.88}}},
        engine="laya_cloud",
    )
    assert parsed_fail["value"] is False
    assert parsed_fail["confidence"] == 0.88

    parsed_uncertain = _parse_laya_response(
        task,
        {"d_disq": {"choice": "pass", "probabilities": {"pass": 0.54, "fail": 0.46}}},
        engine="laya_cloud",
    )
    assert parsed_uncertain["confidence"] == 0.54

    # 2. Verify Gemini embeddings fail loudly with 502 when allow_local_fallback=False
    monkeypatch.setattr(settings, "allow_local_fallback", False)
    monkeypatch.setattr(settings, "llm_provider", "gemini")
    monkeypatch.setattr(settings, "gemini_api_key", "fake-key")

    async def boom_post(*args, **kwargs):
        raise httpx.ConnectError("simulated network outage")

    monkeypatch.setattr(httpx.AsyncClient, "post", boom_post)
    try:
        asyncio.run(compute_embeddings(["test policy chunk"]))
        assert False, "Expected HTTPException 502 when Gemini embeddings fail in strict mode"
    except HTTPException as exc:
        assert exc.status_code == 502
        assert "Gemini embeddings failed" in exc.detail


def test_request_id_header_and_structured_logging(client, caplog):
    import json
    import logging
    from app.core.logging_config import JsonLogFormatter, RequestContextFilter, request_id_var

    # 1. Verify middleware generates X-Request-ID when absent and echoes provided one
    r_auto = client.get("/api/health")
    assert r_auto.status_code == 200
    assert r_auto.headers.get("X-Request-ID")
    assert r_auto.headers.get("X-Process-Time-Ms")

    with caplog.at_level(logging.INFO, logger="akda"):
        r_custom = client.get("/api/auth/me", headers={"X-Request-ID": "req-trace-42"})
        assert r_custom.status_code == 401
        assert r_custom.headers.get("X-Request-ID") == "req-trace-42"

    # 2. Verify JSON formatter + RequestContextFilter injects correlation ID
    tok = request_id_var.set("req-json-99")
    try:
        record = logging.LogRecord(
            name="akda.test",
            level=logging.INFO,
            pathname=__file__,
            lineno=1,
            msg="Test structured log %s",
            args=("ok",),
            exc_info=None,
        )
        assert RequestContextFilter().filter(record) is True
        formatted = json.loads(JsonLogFormatter().format(record))
        assert formatted["request_id"] == "req-json-99"
        assert formatted["level"] == "INFO"
        assert formatted["message"] == "Test structured log ok"
    finally:
        request_id_var.reset(tok)

    # 3. Verify all retrieval phase logs are emitted at INFO level during /api/ask
    _, h_ast, _, _ = _get_seeded_tokens(client)
    caplog.clear()
    with caplog.at_level(logging.INFO, logger="akda"):
        ask_resp = client.post(
            "/api/ask",
            headers={"X-Request-ID": "req-ret-phases"},
            json={"token": h_ast, "question": "What are the quiet hours and are pets allowed?"},
        )
    assert ask_resp.status_code == 200
    messages = "\n".join(caplog.messages)
    for expected_phase in (
        "[Retrieval Phase 0: Query Plan]",
        "[Retrieval Phase 0: Multi-Query Fanout]",
        "[Retrieval Phase 1/4: Index Lookup]",
        "[Retrieval Phase 2/4: Query Vectorization]",
        "[Retrieval Phase 2/4: Dense Query Embedding]",
        "[Retrieval Phase 3/4: Qdrant Hybrid RRF]",
        "[Retrieval Phase 4/4: Rerank & Score]",
        "[Retrieval Phase 0: Merge & Deduplicate]",
    ):
        assert expected_phase in messages, f"Missing retrieval phase log: {expected_phase}"


def test_enable_decision_model_false_skips_system1(client, monkeypatch):
    from app.core.config import settings

    _, h_ast, _, _ = _get_seeded_tokens(client)

    monkeypatch.setattr(settings, "enable_decision_model", False)
    monkeypatch.setattr(settings, "allow_local_fallback", False)
    monkeypatch.setattr(settings, "llm_provider", "gemini")
    monkeypatch.setattr(settings, "gemini_api_key", "fake-gemini-key")
    monkeypatch.setattr(settings, "system1_provider", "laya_cloud")
    monkeypatch.setattr(settings, "laya_api_url", "")

    async def ok_gemini_json(*args, **kwargs):
        return {
            "question_type": "direct_info",
            "intent_summary": "Check quiet hours",
            "extracted_facts": {},
            "requires_structured_decisions": False,
            "decision_tasks": [
                {
                    "id": "d1",
                    "decision_type": "score",
                    "role": "evidence_support",
                    "prompt": "How strong is the evidence?",
                    "scale": [1, 5],
                }
            ],
        }

    async def ok_gemini_text(*args, **kwargs):
        return "Quiet hours run Sunday-Thursday 10:00 PM to 7:00 AM (Campus_Housing_Policy.pdf — Page 1)."

    monkeypatch.setattr("app.services.llm_provider._call_gemini_json", ok_gemini_json)
    monkeypatch.setattr("app.services.llm_provider._call_gemini_text", ok_gemini_text)

    health = client.get("/api/health").json()
    assert health["decision_model_enabled"] is False
    assert health["system1_provider"] == "disabled"

    resp = client.post(
        "/api/ask",
        json={"token": h_ast, "question": "What are the quiet hours in Horizon residence halls?"},
    )
    assert resp.status_code == 200
    data = resp.json()
    assert data["grounded"] is True
    assert data["pipeline_trace"]["system1_engine"] == "disabled"
    assert data["pipeline_trace"]["parallel_decisions"] == []
    assert data["pipeline_trace"]["combined_result"]["decision_model_enabled"] is False

    # Out-of-scope still fails grounding even when decision model is disabled
    oos = client.post(
        "/api/ask",
        json={"token": h_ast, "question": "What is the campus parking permit fee for electric motorcycles?"},
    )
    assert oos.status_code == 200
    assert oos.json()["grounded"] is False
