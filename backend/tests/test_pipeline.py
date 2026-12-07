"""End-to-end tests for LLM decomposition, parallel System 1 decisions, citations, and grounding."""

from __future__ import annotations

from app.services.seed import TEST_QUESTIONS_DATA, seed_demo_data


def _get_seeded_tokens(client):
    seed_demo_data()
    h_login = client.post(
        "/api/auth/login",
        json={"email": "admin@nalandapublic.edu.in", "password": "NalandaDemo123!"},
    ).json()
    n_login = client.post(
        "/api/auth/login",
        json={"email": "office@vidyamandir.edu.in", "password": "VidyaDemo123!"},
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
                "Am I eligible for the Merit Fee Waiver if I scored 92% in Class X boards "
                "with 88% attendance and already hold a Sports Quota Concession?"
            ),
        },
    )
    assert resp1.status_code == 200
    data1 = resp1.json()
    assert data1["grounded"] is True
    assert data1["status"] == "answered"
    assert any(c["filename"] == "Admission_and_Scholarship_Rules.pdf" for c in data1["citations"])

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
                "Am I eligible for the Merit Fee Waiver if I scored 91% in Class X boards "
                "with 89% attendance and no sports quota concession?"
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
            "question": "Will my INR 900 domestic educational trip meal expense be reimbursed if I lost my GST receipt?",
        },
    )
    assert resp3.status_code == 200
    data3 = resp3.json()
    assert data3["grounded"] is True
    assert data3["pipeline_trace"]["combined_result"]["all_conditions_met"] is False
    assert any(c["filename"] == "Excursion_and_Expense_Rules.pdf" for c in data3["citations"])

    resp4 = client.post(
        "/api/ask",
        json={
            "token": h_ast,
            "question": "What is the hostel laundry fee and swimming pool membership fee for non-students?",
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
        token = h_ast if item["org"] == "nalanda" else n_ast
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
        "Am I eligible for the Merit Fee Waiver if I scored 92% in Class X boards "
        "with 88% attendance and already hold a Sports Quota Concession?"
    )
    r1 = client.post("/api/ask", json={"token": h_ast, "question": q1})
    assert r1.status_code == 200
    d1 = r1.json()
    assert d1["pipeline_trace"]["combined_result"]["all_conditions_met"] is False

    history = [
        {"role": "user", "content": q1},
        {"role": "assistant", "content": d1["answer"]},
    ]

    # Follow-up overrides only sports quota concession while inheriting board_percentage=92 & attendance=88
    r2 = client.post(
        "/api/ask",
        json={
            "token": h_ast,
            "question": "What if I did not have a sports quota concession?",
            "history": history,
        },
    )
    assert r2.status_code == 200
    d2 = r2.json()
    assert d2["grounded"] is True
    assert d2["pipeline_trace"]["is_follow_up"] is True
    assert d2["pipeline_trace"]["extracted_facts"]["board_percentage"] == 92.0
    assert d2["pipeline_trace"]["extracted_facts"]["attendance_percentage"] == 88.0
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
    assert any(c["filename"] == "Admission_and_Scholarship_Rules.pdf" for c in d3["citations"])

    # Unrelated out-of-scope question in the same chat must NOT bleed prior context
    r4 = client.post(
        "/api/ask",
        json={
            "token": h_ast,
            "question": "What is the hostel laundry fee and swimming pool membership fee for non-students?",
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
            "question": "What are the summer and winter school timings and are mobile phones allowed in classrooms?",
        },
    )
    assert resp.status_code == 200
    data = resp.json()
    assert data["grounded"] is True
    assert len(data["pipeline_trace"]["sub_queries"]) == 2
    pages = {c["page_number"] for c in data["citations"] if c["filename"] == "School_Timings_and_Transport_Rules.pdf"}
    assert {1, 2}.issubset(pages)


def test_explicit_providers_enforce_strict_routing_without_silent_fallback(client, monkeypatch):
    from app.core.config import settings

    _, h_ast, _, _ = _get_seeded_tokens(client)

    # 1. Auto mode with no external keys resolves cleanly to local_fallback + local_system1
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
    assert "allow_local_fallback" not in health
    assert health["llm_provider"] == "local_fallback"
    assert health["system1_provider"] == "local_system1"

    # 2. Explicit LLM_PROVIDER=gemini without GEMINI_API_KEY -> 503 (never silently falls back)
    monkeypatch.setattr(settings, "llm_provider", "gemini")
    resp_unconf = client.post(
        "/api/ask",
        json={"token": h_ast, "question": "What are the summer and winter school timings?"},
    )
    assert resp_unconf.status_code == 503
    assert "GEMINI_API_KEY" in resp_unconf.json()["detail"]

    # 3. Explicit external LLM failure -> 502 (no silent fallback)
    monkeypatch.setattr(settings, "llm_provider", "openai")
    monkeypatch.setattr(settings, "openai_api_key", "sk-invalid-test-key")

    async def failing_openai(*args, **kwargs):
        raise RuntimeError("Simulated OpenAI outage")

    monkeypatch.setattr("app.services.llm_provider._call_openai_json", failing_openai)
    resp_llm_fail = client.post(
        "/api/ask",
        json={"token": h_ast, "question": "What are the summer and winter school timings?"},
    )
    assert resp_llm_fail.status_code == 502
    assert "failed during question decomposition" in resp_llm_fail.json()["detail"]

    # 4. Explicit LLM_PROVIDER=gemini + explicit SYSTEM1_PROVIDER=local_system1 work independently
    monkeypatch.setattr(settings, "llm_provider", "gemini")
    monkeypatch.setattr(settings, "gemini_api_key", "fake-gemini-key")
    monkeypatch.setattr(settings, "system1_provider", "local_system1")

    async def ok_gemini_json(*args, **kwargs):
        return {
            "question_type": "direct_info",
            "intent_summary": "Check school timings",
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

    async def ok_gemini_text(*args, **kwargs):
        return "Summer timings run 7:45 AM to 1:45 PM (School_Timings_and_Transport_Rules.pdf — Page 1)."

    monkeypatch.setattr("app.services.llm_provider._call_gemini_json", ok_gemini_json)
    monkeypatch.setattr("app.services.llm_provider._call_gemini_text", ok_gemini_text)
    resp_mix = client.post(
        "/api/ask",
        json={"token": h_ast, "question": "What are the summer and winter school timings?"},
    )
    assert resp_mix.status_code == 200
    assert resp_mix.json()["pipeline_trace"]["llm_understanding_provider"] == "gemini"
    assert resp_mix.json()["pipeline_trace"]["system1_engine"] == "local_system1"

    # 5. Explicit SYSTEM1_PROVIDER=typesafe_jev failure -> 502 (no silent fallback)
    monkeypatch.setattr(settings, "system1_provider", "typesafe_jev")
    monkeypatch.setattr(settings, "typesafe_api_key", "fake-typesafe-key")

    async def failing_jev(*args, **kwargs):
        raise RuntimeError("Simulated TypeSafe Jev outage")

    monkeypatch.setattr("app.services.system1_engine._call_typesafe_jev", failing_jev)

    resp_s1_fail = client.post(
        "/api/ask",
        json={"token": h_ast, "question": "What are the summer and winter school timings?"},
    )
    assert resp_s1_fail.status_code == 502
    assert "typesafe_jev" in resp_s1_fail.json()["detail"]

    # Upstream 502/503 outages must be recorded in UsageLog errors telemetry
    h_login = client.post(
        "/api/auth/login",
        json={"email": "admin@nalandapublic.edu.in", "password": "NalandaDemo123!"},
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
        json={"token": h_ast, "question": "What are the summer and winter school timings?"},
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

    # 2. Verify Gemini embeddings fail loudly with 502 when LLM_PROVIDER=gemini fails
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
            json={"token": h_ast, "question": "What are the summer and winter school timings and are mobile phones allowed in classrooms?"},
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


def test_greetings_capability_multiline_split_and_probation_false(client):
    from app.services.llm_provider import _split_compound_question
    from app.services.system1_engine import _evaluate_numeric_or_attribute_rule
    from app.services.llm_provider import DecisionTask
    from app.services.retrieval import RetrievedChunk

    h_login, h_ast, _, _ = _get_seeded_tokens(client)

    # 1. Greeting and capability prompts return status='conversational' without inflating answered/unable_to_answer
    hi_resp = client.post("/api/ask", json={"token": h_ast, "question": "hi,"})
    assert hi_resp.status_code == 200
    hi_data = hi_resp.json()
    assert hi_data["status"] == "conversational"
    assert hi_data["grounded"] is False
    assert hi_data["pipeline_trace"]["combined_result"]["evidence_support_score"] == 0.0
    assert "Nalanda Public School" in hi_data["answer"]
    assert "Admission_and_Scholarship_Rules.pdf" in hi_data["answer"]
    assert "Staff_and_Student_Leave_Policy.pdf" not in hi_data["answer"]

    cap_resp = client.post("/api/ask", json={"token": h_ast, "question": "what you can do for me"})
    assert cap_resp.status_code == 200
    assert cap_resp.json()["status"] == "conversational"
    assert cap_resp.json()["pipeline_trace"]["question_type"] == "conversational_meta"

    usage = client.get("/api/usage", headers={"Authorization": f"Bearer {h_login['access_token']}"}).json()
    assert usage["summary"]["questions_answered"] == 0
    assert usage["summary"]["conversational"] == 2

    # 2. Multi-line prompt without '?' splits cleanly into sub-queries
    subs = _split_compound_question("give me benefits for me\ngive me cons for me")
    assert len(subs) == 2

    # 3. Literal out-of-scope prompt still refuses cleanly
    oos_resp = client.post("/api/ask", json={"token": h_ast, "question": "out of scope question"})
    assert oos_resp.status_code == 200
    assert oos_resp.json()["grounded"] is False
    assert oos_resp.json()["status"] == "unable_to_answer"

    # 4. in_probation=False passes probation eligibility rule cleanly
    chunk = RetrievedChunk(
        chunk_id="c1",
        doc_id=1,
        org_id=1,
        filename="Employee_Leave_Policy.pdf",
        page_number=1,
        chunk_index=0,
        content="Employees must complete 90-day onboarding probation before taking paid vacation leave.",
        keyword_score=0.7,
        vector_score=0.5,
        combined_score=0.6,
    )
    prob_task = DecisionTask(
        id="d_prob",
        decision_type="boolean",
        role="disqualifier",
        prompt="Is an employee eligible under the probation rule?",
        fact_key="in_probation",
        fact_value=False,
    )
    res_false = _evaluate_numeric_or_attribute_rule(prob_task, [(chunk.content, chunk.citation)], {"in_probation": False})
    assert res_false is not None and res_false["value"] is True


def test_review_fixes_semantic_cutoff_generic_numeric_choice_polarity_and_public_url(client):
    from app.services.llm_provider import DecisionTask
    from app.services.pipeline import _combine_decisions
    from app.services.retrieval import RetrievedChunk
    from app.services.system1_engine import _evaluate_numeric_or_attribute_rule

    # 1. Semantic-dim chunks (e.g. 3072-dim Gemini) enforce semantic grounding cutoff (>= 0.32 + keyword/dense check)
    sem_weak = RetrievedChunk(
        chunk_id="s1",
        doc_id=1,
        org_id=1,
        filename="Policy.pdf",
        page_number=1,
        chunk_index=0,
        content="Unrelated paragraph.",
        keyword_score=0.0,
        vector_score=0.45,
        combined_score=0.26,
        vector_dim=3072,
    )
    s1_score = [{"id": "d_s", "decision_type": "score", "role": "evidence_support", "value": 3.5, "confidence": 0.8}]
    comb_weak = _combine_decisions([sem_weak], s1_score, "direct_info")
    assert comb_weak["grounded"] is False
    assert comb_weak["grounding_threshold"] == 0.32

    # 2. Generic numeric threshold evaluator handles arbitrary PDF rules without hardcoded fact_keys
    budget_chunk = RetrievedChunk(
        chunk_id="b1",
        doc_id=1,
        org_id=1,
        filename="Procurement.pdf",
        page_number=2,
        chunk_index=0,
        content="Equipment purchase orders require a minimum credit_score of 680 and budget up to $1500.",
        keyword_score=0.6,
        vector_score=0.6,
        combined_score=0.6,
    )
    credit_task = DecisionTask(
        id="d_cs",
        decision_type="boolean",
        role="eligibility_gate",
        prompt="Does the applicant credit_score meet the threshold?",
        fact_key="credit_score",
        fact_value=710,
    )
    cs_res = _evaluate_numeric_or_attribute_rule(credit_task, [(budget_chunk.content, budget_chunk.citation)], {"credit_score": 710})
    assert cs_res is not None and cs_res["value"] is True

    # 3. Choice polarity handles arbitrary negative labels (Denied / Approved) and tracks combiner adjustment
    s1_choice = [
        {"id": "d_s", "decision_type": "score", "role": "evidence_support", "value": 4.0, "confidence": 0.9},
        {"id": "d_b", "decision_type": "boolean", "role": "eligibility_gate", "value": False, "confidence": 0.9},
        {
            "id": "d_c",
            "decision_type": "choice",
            "role": "policy_tier",
            "value": "Approved",
            "confidence": 0.6,
            "distribution": {"Approved": 0.6, "Denied": 0.4},
        },
    ]
    comb_choice = _combine_decisions([budget_chunk], s1_choice, "multi_condition_decision")
    assert s1_choice[2]["value"] == "Denied"
    assert s1_choice[2]["original_value"] == "Approved"
    assert s1_choice[2]["adjusted_by_combiner"] is True
    assert comb_choice["all_conditions_met"] is False

    # 4. Assistant bundle derives public URL from forwarded headers + /public/{token} exposes tenant filenames
    h_login, h_ast, _, _ = _get_seeded_tokens(client)
    ast_res = client.get(
        "/api/assistant",
        headers={
            "Authorization": f"Bearer {h_login['access_token']}",
            "X-Forwarded-Proto": "https",
            "X-Forwarded-Host": "assist.nalandapublic.edu.in",
        },
    )
    assert ast_res.status_code == 200
    assert ast_res.json()["assistant_url"] == f"https://assist.nalandapublic.edu.in/assistant/{h_ast}"

    pub_res = client.get(f"/api/assistant/public/{h_ast}")
    assert pub_res.status_code == 200
    assert "Admission_and_Scholarship_Rules.pdf" in pub_res.json()["document_filenames"]


def test_pdf_linewrap_vacation_vs_bereavement_and_low_conf_verdict(client):
    from app.services.llm_provider import DecisionTask
    from app.services.pipeline import _combine_decisions, _dedupe_citations
    from app.services.retrieval import RetrievedChunk
    from app.services.system1_engine import _local_system1_evaluate

    # 1. Line-wrapped 10-day vacation rule must beat the 5-day bereavement rule on prompt overlap
    p2_bereave = RetrievedChunk(
        chunk_id="l2",
        doc_id=1,
        org_id=2,
        filename="Employee_Leave_Policy.pdf",
        page_number=2,
        chunk_index=1,
        content="All employees receive up to 5 days of paid bereavement leave for immediate family members.",
        keyword_score=0.50,
        vector_score=0.50,
        combined_score=0.50,
    )
    p1_vac = RetrievedChunk(
        chunk_id="l1",
        doc_id=1,
        org_id=2,
        filename="Employee_Leave_Policy.pdf",
        page_number=1,
        chunk_index=0,
        content=(
            "Standard consecutive vacation requests are limited to a maximum of\n"
            "10 consecutive business days without VP approval."
        ),
        keyword_score=0.62,
        vector_score=0.62,
        combined_score=0.62,
    )
    task = DecisionTask(
        id="d_days",
        decision_type="boolean",
        role="eligibility_gate",
        prompt="Is a request for 8 consecutive days of vacation permitted without exceeding the standard consecutive vacation cap of 10 business days?",
        fact_key="requested_days",
        fact_value=8,
    )
    # Put bereavement chunk FIRST intentionally to verify topic overlap selects the vacation cap
    res = _local_system1_evaluate(task, [p2_bereave, p1_vac], {"requested_days": 8})
    assert res["value"] is True
    assert "10" in res["evidence"]

    # 2. Low-confidence failed boolean (0.52) yields "Needs Policy Verification", not "Not Eligible"
    comb = _combine_decisions(
        [p1_vac],
        [
            {"id": "d_s", "decision_type": "score", "role": "evidence_support", "value": 3.5, "confidence": 0.7},
            {"id": "d_b", "decision_type": "boolean", "role": "eligibility_gate", "value": False, "confidence": 0.52},
        ],
        "multi_condition_decision",
    )
    assert "Needs Policy Verification" in comb["verdict"]
    assert comb["all_conditions_met"] is None

    # 3. Single-topic citation deduplication filters weak unrelated documents below 0.72 * top_score
    unrelated = RetrievedChunk(
        chunk_id="u1",
        doc_id=3,
        org_id=2,
        filename="Remote_Work_Guidelines.pdf",
        page_number=1,
        chunk_index=0,
        content="Hybrid work rules.",
        keyword_score=0.35,
        vector_score=0.35,
        combined_score=0.35,
    )
    cits = _dedupe_citations([p1_vac, p2_bereave, unrelated], max_refs=4, is_compound=False)
    assert [c["filename"] for c in cits] == ["Employee_Leave_Policy.pdf", "Employee_Leave_Policy.pdf"]

    # 4. Formatted LLM strings ('92%', 'INR 900', 'false') normalize cleanly without ValueError
    from app.services.llm_provider import _normalize_fact_value

    assert _normalize_fact_value("board_percentage", "92%") == 92.0
    assert _normalize_fact_value("amount_inr", "INR 900") == 900.0
    assert _normalize_fact_value("has_receipt", "false") is False

    pct_chunk = RetrievedChunk(
        chunk_id="pct1",
        doc_id=4,
        org_id=1,
        filename="Admission_and_Scholarship_Rules.pdf",
        page_number=2,
        chunk_index=0,
        content="Full Merit Fee Waiver requires at least 90% in Class X board exams and at least 85% attendance.",
        keyword_score=0.8,
        vector_score=0.6,
        combined_score=0.72,
    )
    pct_task = DecisionTask(
        id="d_pct",
        decision_type="boolean",
        role="eligibility_gate",
        prompt="Does 92% marks satisfy the Full Merit Fee Waiver minimum percentage?",
        fact_key="board_percentage",
        fact_value="92%",
    )
    pct_res = _local_system1_evaluate(pct_task, [pct_chunk], {"board_percentage": "92%"})
    assert pct_res["value"] is True
