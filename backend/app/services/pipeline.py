"""End-to-end multi-tenant Question Processing Pipeline (SQLAlchemy + Qdrant + LLM + System 1)."""

from __future__ import annotations

import json
import time
from typing import Any, Dict, List

from fastapi import HTTPException, status
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.core.config import settings
from app.db.models import Assistant, Organization, UsageLog
from app.services.llm_provider import generate_grounded_answer, understand_and_decompose
from app.services.retrieval import RetrievedChunk, retrieve_org_chunks
from app.services.system1_engine import evaluate_decisions_parallel


def resolve_assistant_by_token(db: Session, token: str) -> tuple[Assistant, Organization]:
    cleaned = (token or "").strip()
    if not cleaned or not cleaned.startswith("ast_"):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid or missing assistant token.",
        )

    row = db.execute(
        select(Assistant, Organization)
        .join(Organization, Organization.id == Assistant.org_id)
        .where(Assistant.token == cleaned, Assistant.is_active.is_(True))
    ).first()

    if row is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Assistant not found or token has been revoked.",
        )
    return row[0], row[1]


def _combine_decisions(
    chunks: List[RetrievedChunk],
    system1_results: List[Dict[str, Any]],
    question_type: str,
) -> Dict[str, Any]:
    max_retrieval = chunks[0].combined_score if chunks else 0.0
    score_tasks = [r for r in system1_results if r["decision_type"] == "score" and r["role"] == "evidence_support"]
    evidence_score = float(score_tasks[0]["value"]) if score_tasks else 1.0

    grounded = bool(chunks) and (max_retrieval >= settings.grounding_min_relevance) and (evidence_score >= 1.7)
    if question_type == "out_of_scope":
        grounded = False

    bool_tasks = [r for r in system1_results if r["decision_type"] == "boolean"]
    gate_failures = [b for b in bool_tasks if b["role"] == "eligibility_gate" and not b["value"]]
    disqualifier_failures = [b for b in bool_tasks if b["role"] == "disqualifier" and not b["value"]]
    all_passed = (len(gate_failures) == 0) and (len(disqualifier_failures) == 0)

    choice_tasks = [r for r in system1_results if r["decision_type"] == "choice" and r["role"] == "policy_tier"]
    verdict = None
    if bool_tasks:
        if not grounded:
            verdict = "Insufficient Knowledge Base Evidence"
        elif all_passed:
            verdict = f"Eligible / All {len(bool_tasks)} condition(s) satisfied"
            if choice_tasks:
                dist = choice_tasks[0].get("distribution", {})
                positive_opts = {k: v for k, v in dist.items() if "ineligible" not in k.lower() and "not " not in k.lower()}
                if positive_opts:
                    best = max(positive_opts, key=lambda k: positive_opts[k])
                    choice_tasks[0]["value"] = best
                    choice_tasks[0]["confidence"] = positive_opts[best]
        else:
            failed_count = len(gate_failures) + len(disqualifier_failures)
            verdict = f"Not Eligible / {failed_count} of {len(bool_tasks)} condition(s) not met"
            if choice_tasks:
                dist = choice_tasks[0].get("distribution", {})
                neg_opts = {k: v for k, v in dist.items() if "ineligible" in k.lower() or "not " in k.lower()}
                if neg_opts:
                    best = max(neg_opts, key=lambda k: neg_opts[k])
                    choice_tasks[0]["value"] = best
                    choice_tasks[0]["confidence"] = max(dist[best], 0.85)

    avg_conf = (
        round(sum(float(r.get("confidence", 0.0)) for r in system1_results) / len(system1_results), 3)
        if system1_results
        else 0.0
    )

    return {
        "grounded": grounded,
        "max_retrieval_score": round(max_retrieval, 4),
        "evidence_support_score": evidence_score,
        "conditions_evaluated": len(bool_tasks),
        "conditions_passed": len(bool_tasks) - len(gate_failures) - len(disqualifier_failures),
        "all_conditions_met": all_passed if bool_tasks else None,
        "verdict": verdict,
        "overall_confidence": avg_conf,
        "parallel_tasks_executed": len(system1_results),
    }


def _dedupe_citations(chunks: List[RetrievedChunk], max_refs: int = 4) -> List[Dict[str, Any]]:
    seen = set()
    citations: List[Dict[str, Any]] = []
    for c in chunks:
        if c.combined_score < settings.grounding_min_relevance * 0.75 and citations:
            continue
        key = (c.filename, c.page_number)
        if key in seen:
            continue
        seen.add(key)
        citations.append(
            {
                "doc_id": c.doc_id,
                "filename": c.filename,
                "page_number": c.page_number,
                "reference": c.citation,
                "relevance_score": c.combined_score,
                "excerpt": c.content[:260] + ("..." if len(c.content) > 260 else ""),
            }
        )
        if len(citations) >= max_refs:
            break
    return citations


async def process_visitor_question(db: Session, token: str, raw_question: str) -> Dict[str, Any]:
    start = time.perf_counter()

    _, org = resolve_assistant_by_token(db, token)
    org_id = org.id
    org_name = org.name

    question = (raw_question or "").strip()
    if not question:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Question cannot be empty. Please enter a question for the assistant.",
        )
    if len(question) > 2000:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Question is too long (maximum 2000 characters).",
        )

    try:
        chunks = await retrieve_org_chunks(db=db, org_id=org_id, query=question, top_k=settings.top_k_chunks)
        analysis = await understand_and_decompose(question, chunks)
        system1_results = await evaluate_decisions_parallel(
            tasks=analysis.decision_tasks,
            chunks=chunks,
            extracted_facts=analysis.extracted_facts,
        )
        combined_decision = _combine_decisions(
            chunks=chunks,
            system1_results=system1_results,
            question_type=analysis.question_type,
        )
        answer_text, answer_provider = await generate_grounded_answer(
            question=question,
            analysis=analysis,
            system1_results=system1_results,
            combined_decision=combined_decision,
            chunks=chunks,
        )

        grounded = bool(combined_decision["grounded"])
        citations = _dedupe_citations(chunks) if grounded else []
        status_label = "answered" if grounded else "unable_to_answer"
        latency_ms = int((time.perf_counter() - start) * 1000)

        pipeline_trace = {
            "organization": org_name,
            "llm_understanding_provider": analysis.provider_used,
            "llm_answer_provider": answer_provider,
            "system1_engine": system1_results[0]["engine"] if system1_results else "none",
            "question_type": analysis.question_type,
            "intent_summary": analysis.intent_summary,
            "extracted_facts": analysis.extracted_facts,
            "parallel_decisions": system1_results,
            "combined_result": combined_decision,
            "retrieved_chunk_count": len(chunks),
            "latency_ms": latency_ms,
        }

        db.add(
            UsageLog(
                org_id=org_id,
                question=question,
                question_type=analysis.question_type,
                status=status_label,
                decision_summary_json=json.dumps(combined_decision),
                citations_json=json.dumps([c["reference"] for c in citations]),
                latency_ms=latency_ms,
            )
        )
        db.commit()

        return {
            "organization_name": org_name,
            "status": status_label,
            "grounded": grounded,
            "answer": answer_text,
            "citations": citations,
            "pipeline_trace": pipeline_trace,
        }
    except HTTPException:
        raise
    except Exception as exc:
        latency_ms = int((time.perf_counter() - start) * 1000)
        db.add(
            UsageLog(
                org_id=org_id,
                question=question,
                question_type="error",
                status="error",
                decision_summary_json=json.dumps({"error": str(exc)}),
                citations_json="[]",
                latency_ms=latency_ms,
            )
        )
        db.commit()
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Assistant pipeline encountered an error: {exc}",
        )
