"""End-to-end multi-tenant Question Processing Pipeline (SQLAlchemy + Qdrant + LLM + System 1).

Query-to-Answer Execution Flow:
0. Token Validation (`resolve_assistant_by_token`): Maps opaque `ast_...` token -> isolated `org_id`.
   Greetings/capability queries short-circuit safely using only that tenant's SQL `Document` catalog.
1. Query Planning (`contextualize_and_split_query`): Resolves multi-turn follow-ups against recent
   history and splits compound questions into <= 3 focused retrieval sub-queries.
2. Hybrid Retrieval (`_retrieve_merged_chunks`): Fans out Qdrant Hybrid Search (Dense + Sparse IDF RRF)
   across sub-queries, guarantees top-2 hits per sub-topic, and deduplicates candidates.
3. System 2 NLU (`understand_and_decompose`): Extracts user facts and decomposes the query into
   parallel atomic System 1 tasks (`classification`, `score`, `boolean`, `choice`).
4. Parallel System 1 (`evaluate_decisions_parallel`): Executes typed decisions concurrently.
5. Application Logic Combiner (`_combine_decisions`): Enforces dimension-aware grounding cutoffs,
   evaluates eligibility gates/disqualifiers, flags low-confidence conditions, and aligns tiers.
6. System 2 NLG (`generate_grounded_answer`) + Telemetry (`UsageLog`): Synthesizes grounded prose
   with `(Filename.pdf — Page N)` citations (or refuses when ungrounded) and logs metrics.
"""

from __future__ import annotations

import json
import logging
import re
import time
from typing import Any, Dict, List

from fastapi import HTTPException, status
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.core.config import settings
from app.db.models import Assistant, Document, Organization, UsageLog
from app.services.llm_provider import (
    contextualize_and_split_query,
    generate_grounded_answer,
    understand_and_decompose,
)
from app.services.retrieval import RetrievedChunk, retrieve_org_chunks
from app.services.system1_engine import evaluate_decisions_parallel


logger = logging.getLogger("akda.pipeline")


def resolve_assistant_by_token(db: Session, token: str) -> tuple[Assistant, Organization]:
    """Validate an opaque public `ast_...` token and resolve its active tenant Organization."""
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


# Polarity markers decouple System 1 choice tier alignment from fixed sample wording
_NEGATIVE_OPTION_MARKERS = (
    "ineligible",
    "not ",
    "denied",
    "disqualified",
    "rejected",
    "prohibited",
    "excluded",
    "unapproved",
    "fail",
)
_REVIEW_OPTION_MARKERS = ("review", "manual", "conditional", "exception", "insufficient")


def _pick_option_by_polarity(dist: Dict[str, float], want_negative: bool) -> str | None:
    """Select the highest-probability positive or negative tier label from a System 1 distribution."""
    if not dist:
        return None
    if want_negative:
        neg = {k: v for k, v in dist.items() if any(m in k.lower() for m in _NEGATIVE_OPTION_MARKERS)}
        if neg:
            return max(neg, key=lambda k: neg[k])
        return None
    unconditional_pos = {
        k: v
        for k, v in dist.items()
        if not any(m in k.lower() for m in _NEGATIVE_OPTION_MARKERS + _REVIEW_OPTION_MARKERS)
    }
    if unconditional_pos:
        return max(unconditional_pos, key=lambda k: unconditional_pos[k])
    pos = {k: v for k, v in dist.items() if not any(m in k.lower() for m in _NEGATIVE_OPTION_MARKERS)}
    return max(pos, key=lambda k: pos[k]) if pos else None


def _combine_decisions(
    chunks: List[RetrievedChunk],
    system1_results: List[Dict[str, Any]],
    question_type: str,
) -> Dict[str, Any]:
    """Deterministic Application Logic Combiner & Grounding Gate (separates rules from LLM prose).

    - Applies a higher relevance cutoff for semantic embeddings (`dim != 384`) whose baseline cosine
      similarities sit higher than 384-dim lexical hashes.
    - Checks every `eligibility_gate` and `disqualifier` boolean task independently.
    - Flags low-confidence System 1 booleans (`< 0.65` for disqualifiers, `< 0.60` for gates) so
      borderline zero-shot classifications require Stage 2 policy verification.
    """
    max_retrieval = chunks[0].combined_score if chunks else 0.0
    is_semantic_dim = bool(chunks) and chunks[0].vector_dim != 384
    min_relevance = (
        settings.grounding_min_relevance_semantic
        if is_semantic_dim
        else settings.grounding_min_relevance
    )
    score_tasks = (
        [r for r in system1_results if r["decision_type"] == "score" and r["role"] == "evidence_support"]
        or [r for r in system1_results if r["decision_type"] == "score"]
    )
    evidence_score = float(score_tasks[0]["value"]) if score_tasks else 1.0

    # Grounding requires sufficient retrieval score AND System 1 evidence support (>= 1.7 / 5.0)
    grounded = bool(chunks) and (max_retrieval >= min_relevance) and (evidence_score >= 1.7)
    if is_semantic_dim and chunks:
        # Prevent pure semantic-baseline cosine drift on unrelated words from passing as grounded
        grounded = grounded and (chunks[0].keyword_score >= 0.05 or chunks[0].vector_score >= 0.55)
    if question_type == "out_of_scope":
        grounded = False

    bool_tasks = [r for r in system1_results if r["decision_type"] == "boolean"]
    gate_failures = [b for b in bool_tasks if b["role"] == "eligibility_gate" and not b["value"]]
    disqualifier_failures = [b for b in bool_tasks if b["role"] == "disqualifier" and not b["value"]]
    low_conf_bools = [
        b
        for b in bool_tasks
        if float(b.get("confidence", 1.0)) < (0.65 if b.get("role") == "disqualifier" else 0.60)
    ]
    all_passed = (len(gate_failures) == 0) and (len(disqualifier_failures) == 0)

    choice_tasks = [r for r in system1_results if r["decision_type"] == "choice" and r["role"] == "policy_tier"]
    verdict = None
    all_conditions_met: bool | None = all_passed if bool_tasks else None
    if bool_tasks:
        if not grounded:
            verdict = "Insufficient Knowledge Base Evidence"
        elif low_conf_bools and not all_passed:
            # Low-confidence external System 1 guesses (< 0.60/0.65) require verification rather than
            # asserting a hard "Not Eligible" contradiction against the retrieved PDF excerpts.
            verdict = f"Needs Policy Verification ({len(low_conf_bools)} low-confidence System 1 condition(s))"
            all_conditions_met = None
        elif not all_passed:
            failed_count = len(gate_failures) + len(disqualifier_failures)
            verdict = f"Not Eligible / {failed_count} of {len(bool_tasks)} condition(s) not met"
            if choice_tasks:
                dist = choice_tasks[0].get("distribution", {})
                best = _pick_option_by_polarity(dist, want_negative=True)
                if best and best != choice_tasks[0].get("value"):
                    choice_tasks[0]["original_value"] = choice_tasks[0].get("value")
                    choice_tasks[0]["adjusted_by_combiner"] = True
                    choice_tasks[0]["value"] = best
                    choice_tasks[0]["confidence"] = max(dist[best], 0.85)
        elif low_conf_bools:
            # Avoid asserting `all_conditions_met=True` when a System 1 gate/disqualifier is near 50/50
            verdict = f"Needs Policy Verification ({len(low_conf_bools)} low-confidence System 1 condition(s))"
            all_conditions_met = None
        else:
            verdict = f"Eligible / All {len(bool_tasks)} condition(s) satisfied"
            if choice_tasks:
                dist = choice_tasks[0].get("distribution", {})
                best = _pick_option_by_polarity(dist, want_negative=False)
                if best and best != choice_tasks[0].get("value"):
                    choice_tasks[0]["original_value"] = choice_tasks[0].get("value")
                    choice_tasks[0]["adjusted_by_combiner"] = True
                    choice_tasks[0]["value"] = best
                    choice_tasks[0]["confidence"] = dist[best]

    avg_conf = (
        round(sum(float(r.get("confidence", 0.0)) for r in system1_results) / len(system1_results), 3)
        if system1_results
        else 0.0
    )

    return {
        "grounded": grounded,
        "grounding_threshold": min_relevance,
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


def _dedupe_citations(
    chunks: List[RetrievedChunk],
    max_refs: int = 4,
    is_compound: bool = False,
) -> List[Dict[str, Any]]:
    """Deduplicate retrieved chunks to unique (filename, page_number) references for the UI."""
    seen = set()
    citations: List[Dict[str, Any]] = []
    top_score = chunks[0].combined_score if chunks else 0.0
    min_cit_score = (
        settings.grounding_min_relevance * 0.5
        if is_compound or top_score < 0.50
        else max(settings.grounding_min_relevance * 0.5, top_score * 0.72)
    )
    for c in chunks:
        # Skip weak tail chunks once at least one strong citation has been selected
        if c.combined_score < min_cit_score and citations:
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
    """Retrieve chunks per sub-query and merge while preserving top hits for each sub-topic.

    For compound questions (e.g., quiet hours AND pet rules), reserving each sub-query's top-2
    chunks prevents a high-scoring single sub-topic from crowding out the second topic.
    """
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


_GREETINGS = {
    "hi", "hii", "hello", "helo", "hey", "greetings",
    "good morning", "good afternoon", "good evening",
}
_CAPABILITY_PHRASES = {
    "help", "what can you do", "what you can do", "what can you do for me",
    "what you can do for me", "how can you help", "how can you help me",
    "who are you", "what are you", "what do you do",
}


def _classify_greeting_or_capability(question: str) -> str | None:
    """Detect pure greetings or meta capability queries so we avoid empty-vector Qdrant lookups."""
    norm = re.sub(r"[^a-z0-9\s]", "", question.lower()).strip()
    norm = re.sub(r"\s+", " ", norm)
    if not norm:
        return None
    if norm in _GREETINGS:
        return "greeting"
    if norm in _CAPABILITY_PHRASES:
        return "capability"
    words = norm.split()
    if len(words) <= 3 and words[0] in {"hi", "hello", "hey"} and len(words) == 2 and words[1] in {"there", "bot", "assistant", "team"}:
        return "greeting"
    return None


async def process_visitor_question(
    db: Session,
    token: str,
    raw_question: str,
    history: List[Dict[str, str]] | None = None,
) -> Dict[str, Any]:
    """Execute the full multi-tenant question-answering and System 1 decision pipeline."""
    start = time.perf_counter()

    # Step 0: Resolve opaque visitor token strictly to its owning tenant Organization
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

    # Fast-path for greetings / capability queries: reply with tenant's own PDF titles only
    # (logged as status="conversational" so grounded KB metrics remain uninflated)
    conv_kind = _classify_greeting_or_capability(question)
    if conv_kind is not None:
        doc_names = db.execute(
            select(Document.filename).where(Document.org_id == org_id).order_by(Document.id.asc())
        ).scalars().all()
        docs_summary = ", ".join(doc_names) if doc_names else "no documents uploaded yet"
        if conv_kind == "greeting":
            answer_text = (
                f"Hello! I am the **{org_name}** Knowledge & Decision Assistant. "
                f"Ask me policy questions, procedure steps, plan comparisons, or multi-condition eligibility questions "
                f"based on this organization's documents ({docs_summary})."
            )
        else:
            answer_text = (
                f"As the **{org_name}** Assistant, I can help you with:\n"
                f"- Direct policy lookups, procedures, and comparisons\n"
                f"- Multi-condition eligibility & rule checks (evaluated via structured System 1 decisions + grounded LLM explanations)\n"
                f"- Grounded answers with exact PDF page citations from: {docs_summary}\n\n"
                f"If a topic is not covered in those documents, I will let you know rather than guessing."
            )
        latency_ms = int((time.perf_counter() - start) * 1000)
        combined_meta = {
            "grounded": False,
            "grounding_threshold": 0.0,
            "max_retrieval_score": 0.0,
            "evidence_support_score": 0.0,
            "conditions_evaluated": 0,
            "conditions_passed": 0,
            "uncertain_conditions": 0,
            "all_conditions_met": None,
            "verdict": None,
            "overall_confidence": 1.0,
            "parallel_tasks_executed": 0,
        }
        pipeline_trace = {
            "organization": org_name,
            "is_follow_up": False,
            "standalone_question": question,
            "sub_queries": [question],
            "llm_understanding_provider": "conversational_guard",
            "llm_answer_provider": "conversational_guard",
            "system1_engine": "none",
            "question_type": "conversational_meta",
            "intent_summary": f"Respond to visitor {conv_kind} using tenant document catalog.",
            "extracted_facts": {},
            "parallel_decisions": [],
            "combined_result": combined_meta,
            "retrieved_chunk_count": 0,
            "latency_ms": latency_ms,
        }
        db.add(
            UsageLog(
                org_id=org_id,
                question=question,
                question_type="conversational_meta",
                status="conversational",
                decision_summary_json=json.dumps(combined_meta),
                citations_json="[]",
                latency_ms=latency_ms,
            )
        )
        db.commit()
        logger.info("[Pipeline: Greeting/Capability] org=%s kind=%s docs=%s latency_ms=%s", org_id, conv_kind, len(doc_names), latency_ms)
        return {
            "organization_name": org_name,
            "status": "conversational",
            "grounded": False,
            "answer": answer_text,
            "citations": [],
            "pipeline_trace": pipeline_trace,
        }

    try:
        # Step 1: Contextualize multi-turn follow-ups and split compound queries for retrieval
        query_plan = await contextualize_and_split_query(question, history or [])
        effective_question = query_plan.standalone_question
        logger.info(
            "[Retrieval Phase 0: Query Plan] org=%s is_follow_up=%s sub_queries=%s",
            org_id,
            query_plan.is_follow_up,
            len(query_plan.sub_queries),
        )
        # Step 2: Tenant-isolated Qdrant Hybrid Search (Dense + Sparse IDF -> RRF) + rerank
        chunks = await _retrieve_merged_chunks(
            db=db,
            org_id=org_id,
            sub_queries=query_plan.sub_queries,
            top_k=settings.top_k_chunks,
        )
        # Step 3: LLM Stage 1 (NLU) extracts facts and emits atomic System 1 decision tasks
        analysis = await understand_and_decompose(
            effective_question,
            chunks,
            override_facts=query_plan.merged_facts if query_plan.is_follow_up else None,
        )
        # Step 4: Execute all System 1 decisions concurrently (or batched in laya_cloud)
        system1_results = await evaluate_decisions_parallel(
            tasks=analysis.decision_tasks,
            chunks=chunks,
            extracted_facts=analysis.extracted_facts,
        )
        # Step 5: Deterministic Application Logic combines System 1 gates + grounding thresholds
        combined_decision = _combine_decisions(
            chunks=chunks,
            system1_results=system1_results,
            question_type=analysis.question_type,
        )
        # Step 6: LLM Stage 2 (NLG) generates grounded answer with page citations (or refuses)
        answer_text, answer_provider = await generate_grounded_answer(
            question=effective_question,
            analysis=analysis,
            system1_results=system1_results,
            combined_decision=combined_decision,
            chunks=chunks,
            sub_queries=query_plan.sub_queries,
        )

        grounded = bool(combined_decision["grounded"])
        citations = (
            _dedupe_citations(
                chunks,
                max_refs=max(4, len(query_plan.sub_queries) * 2),
                is_compound=len(query_plan.sub_queries) > 1,
            )
            if grounded
            else []
        )
        status_label = "answered" if grounded else "unable_to_answer"
        latency_ms = int((time.perf_counter() - start) * 1000)

        pipeline_trace = {
            "organization": org_name,
            "is_follow_up": query_plan.is_follow_up,
            "standalone_question": effective_question,
            "sub_queries": query_plan.sub_queries,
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
