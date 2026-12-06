"""End-to-end multi-tenant Question Processing Pipeline (SQLAlchemy + Qdrant + LLM + System 1)."""

from __future__ import annotations

import json
import logging
import time
from typing import Any, Dict, List

from fastapi import HTTPException, status
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.core.config import settings
from app.db.models import Assistant, Organization, UsageLog
from app.services.llm_provider import (
    contextualize_and_split_query,
    generate_grounded_answer,
    understand_and_decompose,
)
from app.services.retrieval import RetrievedChunk, retrieve_org_chunks
from app.services.system1_engine import evaluate_decisions_parallel


logger = logging.getLogger("akda.pipeline")


def resolve_assistant_by_token(db: Session, token: str) -> tuple[Assistant, Organization]:
    cleaned = (token or "").strip()
    if not cleaned or not cleaned.startswith("ast_"):
        logger.warning("Rejected invalid assistant token format")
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
        logger.warning("Assistant token not found or revoked (prefix=%s...)", cleaned[:8])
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
    if not settings.enable_decision_model:
        evidence_score = 0.0
        grounded = bool(chunks) and (max_retrieval >= settings.grounding_min_relevance)
    else:
        evidence_score = float(score_tasks[0]["value"]) if score_tasks else 1.0
        grounded = bool(chunks) and (max_retrieval >= settings.grounding_min_relevance) and (evidence_score >= 1.7)
    if question_type == "out_of_scope":
        grounded = False

    bool_tasks = [r for r in system1_results if r["decision_type"] == "boolean"]
    gate_failures = [b for b in bool_tasks if b["role"] == "eligibility_gate" and not b["value"]]
    disqualifier_failures = [b for b in bool_tasks if b["role"] == "disqualifier" and not b["value"]]
    low_conf_bools = [b for b in bool_tasks if float(b.get("confidence", 1.0)) < 0.60]
    all_passed = (len(gate_failures) == 0) and (len(disqualifier_failures) == 0)

    choice_tasks = [r for r in system1_results if r["decision_type"] == "choice" and r["role"] == "policy_tier"]
    verdict = None
    all_conditions_met: bool | None = all_passed if bool_tasks else None
    if bool_tasks:
        if not grounded:
            verdict = "Insufficient Knowledge Base Evidence"
        elif not all_passed:
            failed_count = len(gate_failures) + len(disqualifier_failures)
            verdict = f"Not Eligible / {failed_count} of {len(bool_tasks)} condition(s) not met"
            if choice_tasks:
                dist = choice_tasks[0].get("distribution", {})
                neg_opts = {k: v for k, v in dist.items() if "ineligible" in k.lower() or "not " in k.lower()}
                if neg_opts:
                    best = max(neg_opts, key=lambda k: neg_opts[k])
                    choice_tasks[0]["value"] = best
                    choice_tasks[0]["confidence"] = max(dist[best], 0.85)
        elif low_conf_bools:
            verdict = f"Needs Policy Verification ({len(low_conf_bools)} low-confidence System 1 condition(s))"
            all_conditions_met = None
        else:
            verdict = f"Eligible / All {len(bool_tasks)} condition(s) satisfied"
            if choice_tasks:
                dist = choice_tasks[0].get("distribution", {})
                positive_opts = {k: v for k, v in dist.items() if "ineligible" not in k.lower() and "not " not in k.lower()}
                if positive_opts:
                    best = max(positive_opts, key=lambda k: positive_opts[k])
                    choice_tasks[0]["value"] = best
                    choice_tasks[0]["confidence"] = positive_opts[best]

    avg_conf = (
        round(sum(float(r.get("confidence", 0.0)) for r in system1_results) / len(system1_results), 3)
        if system1_results
        else 0.0
    )

    return {
        "grounded": grounded,
        "decision_model_enabled": settings.enable_decision_model,
        "max_retrieval_score": round(max_retrieval, 4),
        "evidence_support_score": evidence_score,
        "conditions_evaluated": len(bool_tasks),
        "conditions_passed": len(bool_tasks) - len(gate_failures) - len(disqualifier_failures),
        "uncertain_conditions": len(low_conf_bools),
        "all_conditions_met": all_conditions_met,
        "verdict": verdict,
        "overall_confidence": avg_conf,
        "parallel_tasks_executed": len(system1_results),
    }


def _dedupe_citations(chunks: List[RetrievedChunk], max_refs: int = 4) -> List[Dict[str, Any]]:
    seen = set()
    citations: List[Dict[str, Any]] = []
    for c in chunks:
        if c.combined_score < settings.grounding_min_relevance * 0.5 and citations:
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


async def _retrieve_merged_chunks(
    db: Session,
    org_id: int,
    sub_queries: List[str],
    top_k: int,
) -> List[RetrievedChunk]:
    """Retrieve chunks per sub-query and merge while preserving top hits for each sub-topic."""
    if len(sub_queries) <= 1:
        q = sub_queries[0] if sub_queries else ""
        return await retrieve_org_chunks(db=db, org_id=org_id, query=q, top_k=top_k)

    t0 = time.perf_counter()
    by_id: Dict[str, RetrievedChunk] = {}
    guaranteed: List[RetrievedChunk] = []
    per_sub_k = max(3, top_k // len(sub_queries) + 2)
    logger.info(
        "[Retrieval Phase 0: Multi-Query Fanout] org=%s sub_queries=%s per_sub_k=%s",
        org_id,
        len(sub_queries),
        per_sub_k,
    )

    raw_total = 0
    for idx, sq in enumerate(sub_queries, start=1):
        hits = await retrieve_org_chunks(db=db, org_id=org_id, query=sq, top_k=per_sub_k)
        raw_total += len(hits)
        logger.info(
            "[Retrieval Phase 0.%s: Sub-Query Complete] org=%s hits=%s top_score=%.4f",
            idx,
            org_id,
            len(hits),
            hits[0].combined_score if hits else 0.0,
        )
        for rank, chunk in enumerate(hits):
            prev = by_id.get(chunk.chunk_id)
            if prev is None or chunk.combined_score > prev.combined_score:
                by_id[chunk.chunk_id] = chunk
            if rank < 2:
                guaranteed.append(chunk)

    merged: List[RetrievedChunk] = []
    seen: set[str] = set()
    for ch in guaranteed + sorted(by_id.values(), key=lambda c: c.combined_score, reverse=True):
        best = by_id[ch.chunk_id]
        if best.chunk_id not in seen:
            seen.add(best.chunk_id)
            merged.append(best)
    final_chunks = merged[: max(top_k, len(sub_queries) * 2)]
    logger.info(
        "[Retrieval Phase 0: Merge & Deduplicate] org=%s raw_hits=%s unique=%s final=%s latency_ms=%.1f",
        org_id,
        raw_total,
        len(by_id),
        len(final_chunks),
        (time.perf_counter() - t0) * 1000,
    )
    return final_chunks


async def process_visitor_question(
    db: Session,
    token: str,
    raw_question: str,
    history: List[Dict[str, str]] | None = None,
) -> Dict[str, Any]:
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
        query_plan = await contextualize_and_split_query(question, history or [])
        effective_question = query_plan.standalone_question
        logger.info(
            "[Retrieval Phase 0: Query Plan] org=%s is_follow_up=%s sub_queries=%s",
            org_id,
            query_plan.is_follow_up,
            len(query_plan.sub_queries),
        )
        chunks = await _retrieve_merged_chunks(
            db=db,
            org_id=org_id,
            sub_queries=query_plan.sub_queries,
            top_k=settings.top_k_chunks,
        )
        analysis = await understand_and_decompose(
            effective_question,
            chunks,
            override_facts=query_plan.merged_facts if query_plan.is_follow_up else None,
        )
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
            question=effective_question,
            analysis=analysis,
            system1_results=system1_results,
            combined_decision=combined_decision,
            chunks=chunks,
            sub_queries=query_plan.sub_queries,
        )

        grounded = bool(combined_decision["grounded"])
        citations = _dedupe_citations(chunks, max_refs=max(4, len(query_plan.sub_queries) * 2)) if grounded else []
        status_label = "answered" if grounded else "unable_to_answer"
        latency_ms = int((time.perf_counter() - start) * 1000)

        pipeline_trace = {
            "organization": org_name,
            "is_follow_up": query_plan.is_follow_up,
            "standalone_question": effective_question,
            "sub_queries": query_plan.sub_queries,
            "llm_understanding_provider": analysis.provider_used,
            "llm_answer_provider": answer_provider,
            "system1_engine": (
                "disabled"
                if not settings.enable_decision_model
                else (system1_results[0]["engine"] if system1_results else "none")
            ),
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
        logger.info(
            "Pipeline completed org=%s status=%s grounded=%s type=%s chunks=%s decisions=%s uncertain=%s llm=%s s1=%s latency_ms=%s",
            org_id,
            status_label,
            grounded,
            analysis.question_type,
            len(chunks),
            len(system1_results),
            combined_decision.get("uncertain_conditions", 0),
            analysis.provider_used,
            pipeline_trace["system1_engine"],
            latency_ms,
        )

        return {
            "organization_name": org_name,
            "status": status_label,
            "grounded": grounded,
            "answer": answer_text,
            "citations": citations,
            "pipeline_trace": pipeline_trace,
        }
    except HTTPException as exc:
        if exc.status_code >= 500:
            latency_ms = int((time.perf_counter() - start) * 1000)
            logger.error("Pipeline HTTP error org=%s status=%s latency_ms=%s detail=%s", org_id, exc.status_code, latency_ms, exc.detail)
            db.add(
                UsageLog(
                    org_id=org_id,
                    question=question,
                    question_type="error",
                    status="error",
                    decision_summary_json=json.dumps({"error": exc.detail, "status_code": exc.status_code}),
                    citations_json="[]",
                    latency_ms=latency_ms,
                )
            )
            db.commit()
        raise
    except Exception as exc:
        latency_ms = int((time.perf_counter() - start) * 1000)
        logger.exception("Unhandled pipeline failure org=%s latency_ms=%s", org_id, latency_ms)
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
