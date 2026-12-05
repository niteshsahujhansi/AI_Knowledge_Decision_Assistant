"""LLM Provider (System 2): Question Understanding/Decomposition & Grounded Answer Generation."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Any, Dict, List

import httpx

from app.core.config import settings
from app.services.retrieval import RetrievedChunk, tokenize


@dataclass
class DecisionTask:
    id: str
    decision_type: str  # classification | boolean | choice | score
    role: str           # question_type | eligibility_gate | disqualifier | policy_tier | evidence_support
    prompt: str
    options: List[str] = field(default_factory=list)
    scale: List[int] = field(default_factory=lambda: [1, 5])
    fact_key: str | None = None
    fact_value: Any = None


@dataclass
class QuestionAnalysis:
    question_type: str
    intent_summary: str
    extracted_facts: Dict[str, Any]
    requires_structured_decisions: bool
    decision_tasks: List[DecisionTask]
    provider_used: str


DECOMPOSE_SYSTEM_PROMPT = """You are the Question Understanding & Decomposition module (System 2 NLU) in a multi-tenant AI Knowledge & Decision Assistant.
Your job is ONLY to understand the visitor's question, extract user-provided facts, classify the question, and decompose any conditions/decisions into atomic System 1 decision tasks.
Do NOT answer the question yourself and do NOT decide eligibility yourself — emit structured decision tasks so System 1 decision models can evaluate each one independently.

Return STRICT JSON with this exact schema:
{
  "question_type": "direct_info | policy | procedural | multi_condition_decision | comparison | out_of_scope",
  "intent_summary": "short 1-sentence summary of what the user is asking",
  "extracted_facts": { "key": "value" },
  "requires_structured_decisions": true,
  "decision_tasks": [
    {
      "id": "d1",
      "decision_type": "classification | boolean | choice | score",
      "role": "question_type | eligibility_gate | disqualifier | policy_tier | evidence_support",
      "prompt": "clear atomic proposition or question for System 1",
      "options": ["option A", "option B"],
      "scale": [1, 5],
      "fact_key": "optional key from extracted_facts",
      "fact_value": "optional value"
    }
  ]
}
Always include at least:
1. A "classification" task (role: "question_type") categorizing the question.
2. A "score" task (role: "evidence_support", scale: [1, 5]) measuring how strongly the retrieved context supports answering the question.
For multi-condition or eligibility/policy-applicability questions, also decompose EACH condition into its own independent "boolean" task (role: "eligibility_gate" or "disqualifier") and, when applicable, a "choice" task (role: "policy_tier") for which policy tier/category applies."""


ANSWER_SYSTEM_PROMPT = """You are the Grounded Answer Synthesis module (System 2 NLG) of an organization's AI Knowledge & Decision Assistant.
You MUST follow these strict rules:
1. Ground every factual claim strictly in the provided Retrieved Knowledge Excerpts and the Combined System 1 Decision Results.
2. Never invent policies, numbers, exceptions, or external facts not present in the excerpts.
3. If the combined decision says grounded=false or the excerpts do not contain the answer, clearly state that the organization's knowledge base does not contain that information.
4. Cite exact document references inline using the format: (Filename.pdf — Page N).
5. Present multi-condition decision outcomes clearly, explaining each evaluated condition and the final combined verdict."""


async def _call_openai_json(system_prompt: str, user_prompt: str) -> Dict[str, Any]:
    async with httpx.AsyncClient(timeout=25.0) as client:
        resp = await client.post(
            "https://api.openai.com/v1/chat/completions",
            headers={
                "Authorization": f"Bearer {settings.openai_api_key.strip()}",
                "Content-Type": "application/json",
            },
            json={
                "model": settings.openai_model,
                "temperature": 0.1,
                "response_format": {"type": "json_object"},
                "messages": [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
            },
        )
        resp.raise_for_status()
        return json.loads(resp.json()["choices"][0]["message"]["content"])


async def _call_openai_text(system_prompt: str, user_prompt: str) -> str:
    async with httpx.AsyncClient(timeout=25.0) as client:
        resp = await client.post(
            "https://api.openai.com/v1/chat/completions",
            headers={
                "Authorization": f"Bearer {settings.openai_api_key.strip()}",
                "Content-Type": "application/json",
            },
            json={
                "model": settings.openai_model,
                "temperature": 0.2,
                "messages": [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
            },
        )
        resp.raise_for_status()
        return resp.json()["choices"][0]["message"]["content"].strip()


async def _call_compat_json(system_prompt: str, user_prompt: str) -> Dict[str, Any]:
    base = settings.openai_compat_base_url.rstrip("/")
    headers = {"Content-Type": "application/json"}
    if settings.openai_compat_api_key.strip():
        headers["Authorization"] = f"Bearer {settings.openai_compat_api_key.strip()}"
    async with httpx.AsyncClient(timeout=25.0) as client:
        resp = await client.post(
            f"{base}/chat/completions",
            headers=headers,
            json={
                "model": settings.openai_compat_model,
                "temperature": 0.1,
                "messages": [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
            },
        )
        resp.raise_for_status()
        raw = resp.json()["choices"][0]["message"]["content"].strip()
        match = re.search(r"\{.*\}", raw, re.DOTALL)
        return json.loads(match.group(0) if match else raw)


async def _call_compat_text(system_prompt: str, user_prompt: str) -> str:
    base = settings.openai_compat_base_url.rstrip("/")
    headers = {"Content-Type": "application/json"}
    if settings.openai_compat_api_key.strip():
        headers["Authorization"] = f"Bearer {settings.openai_compat_api_key.strip()}"
    async with httpx.AsyncClient(timeout=25.0) as client:
        resp = await client.post(
            f"{base}/chat/completions",
            headers=headers,
            json={
                "model": settings.openai_compat_model,
                "temperature": 0.2,
                "messages": [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
            },
        )
        resp.raise_for_status()
        return resp.json()["choices"][0]["message"]["content"].strip()


async def _call_gemini_json(system_prompt: str, user_prompt: str) -> Dict[str, Any]:
    url = (
        f"https://generativelanguage.googleapis.com/v1beta/models/"
        f"{settings.gemini_model}:generateContent?key={settings.gemini_api_key.strip()}"
    )
    async with httpx.AsyncClient(timeout=25.0) as client:
        resp = await client.post(
            url,
            json={
                "systemInstruction": {"parts": [{"text": system_prompt}]},
                "contents": [{"role": "user", "parts": [{"text": user_prompt}]}],
                "generationConfig": {"temperature": 0.1, "responseMimeType": "application/json"},
            },
        )
        resp.raise_for_status()
        return json.loads(resp.json()["candidates"][0]["content"]["parts"][0]["text"])


async def _call_gemini_text(system_prompt: str, user_prompt: str) -> str:
    url = (
        f"https://generativelanguage.googleapis.com/v1beta/models/"
        f"{settings.gemini_model}:generateContent?key={settings.gemini_api_key.strip()}"
    )
    async with httpx.AsyncClient(timeout=25.0) as client:
        resp = await client.post(
            url,
            json={
                "systemInstruction": {"parts": [{"text": system_prompt}]},
                "contents": [{"role": "user", "parts": [{"text": user_prompt}]}],
                "generationConfig": {"temperature": 0.2},
            },
        )
        resp.raise_for_status()
        return resp.json()["candidates"][0]["content"]["parts"][0]["text"].strip()


def _extract_facts_locally(question: str) -> Dict[str, Any]:
    q = question.lower()
    facts: Dict[str, Any] = {}

    gpa_match = re.search(r"(?:gpa\s*(?:of|is|=|:)?\s*([0-4](?:\.[0-9]+)?)|([0-4](?:\.[0-9]+)?)\s*gpa)", q)
    if gpa_match:
        facts["gpa"] = float(gpa_match.group(1) or gpa_match.group(2))

    year_match = re.search(
        r"(?:(\d+)(?:st|nd|rd|th)?[- ]year|year[- ](\d+)|sophomore|junior|senior|freshman)",
        q,
    )
    if year_match:
        if year_match.group(1) or year_match.group(2):
            facts["academic_year"] = int(year_match.group(1) or year_match.group(2))
        elif "freshman" in q:
            facts["academic_year"] = 1
        elif "sophomore" in q:
            facts["academic_year"] = 2
        elif "junior" in q:
            facts["academic_year"] = 3
        elif "senior" in q:
            facts["academic_year"] = 4

    if any(k in q for k in ("sports scholarship", "athletic scholarship", "existing scholarship", "another scholarship")):
        neg = any(p in q for p in ("no sports", "don't have", "do not have", "without any"))
        facts["existing_sports_scholarship"] = not neg

    days_match = re.search(r"(\d+)\s*(?:consecutive\s*)?(?:days?|business days?)", q)
    if days_match:
        facts["requested_days"] = int(days_match.group(1))

    tenure_match = re.search(r"(\d+)\s*(?:months?|mos?)\s*(?:of\s*)?(?:tenure|service|employed|with the company)?", q)
    if tenure_match and ("month" in q or "tenure" in q or "employed" in q):
        facts["tenure_months"] = int(tenure_match.group(1))
    years_emp_match = re.search(r"(\d+)\s*years?\s*(?:of\s*)?(?:service|tenure|employed|with)", q)
    if years_emp_match:
        facts["tenure_months"] = int(years_emp_match.group(1)) * 12

    money_match = re.search(r"\$\s*([0-9]+(?:\.[0-9]+)?)", q)
    if money_match:
        facts["amount_usd"] = float(money_match.group(1))

    if "receipt" in q:
        facts["has_receipt"] = not any(p in q for p in ("no receipt", "lost my receipt", "without a receipt", "missing receipt"))

    if "remote" in q or "work from home" in q or "wfh" in q:
        facts["remote_request"] = True

    if "probation" in q or "probationary" in q:
        facts["in_probation"] = not any(p in q for p in ("not on probation", "completed probation", "past probation"))

    if "full-time" in q or "full time" in q:
        facts["employment_type"] = "full-time"
    elif "part-time" in q or "part time" in q:
        facts["employment_type"] = "part-time"
    elif "contractor" in q or "intern" in q:
        facts["employment_type"] = "contractor"

    return facts


def _local_decompose(question: str, chunks: List[RetrievedChunk]) -> QuestionAnalysis:
    q_lower = question.lower().strip()
    facts = _extract_facts_locally(question)

    is_comparison = any(w in q_lower for w in ("compare", "difference between", "versus", " vs ", "compared to"))
    is_procedural = any(w in q_lower for w in ("how do i", "how can i", "how to ", "steps to", "process for", "apply for", "submit "))
    is_decision_phrase = any(
        w in q_lower
        for w in ("am i eligible", "do i qualify", "can i get", "can i take", "would i be approved", "is this covered", "will my", "qualify for", "eligible for")
    )
    has_multiple_conditions = len(facts) >= 2 or (
        (" and " in q_lower or "," in q_lower) and (is_decision_phrase or len(facts) >= 1)
    )

    if is_comparison:
        q_type = "comparison"
    elif is_decision_phrase and has_multiple_conditions:
        q_type = "multi_condition_decision"
    elif is_decision_phrase or "allowed" in q_lower or "policy" in q_lower or "rule" in q_lower or "limit" in q_lower:
        q_type = "policy" if not has_multiple_conditions else "multi_condition_decision"
    elif is_procedural:
        q_type = "procedural"
    else:
        q_type = "direct_info"

    tasks: List[DecisionTask] = [
        DecisionTask(
            id="d_cls",
            decision_type="classification",
            role="question_type",
            prompt=f"Classify the question type for: {question}",
            options=["direct_info", "policy", "procedural", "multi_condition_decision", "comparison", "out_of_scope"],
        ),
        DecisionTask(
            id="d_score",
            decision_type="score",
            role="evidence_support",
            prompt=f"How strongly do the retrieved document excerpts support answering: {question}",
            scale=[1, 5],
        ),
    ]

    idx = 1
    if "gpa" in facts:
        tasks.append(
            DecisionTask(
                id=f"d_bool_{idx}",
                decision_type="boolean",
                role="eligibility_gate",
                prompt=f"Does a GPA of {facts['gpa']} satisfy the minimum GPA requirement in the policy?",
                fact_key="gpa",
                fact_value=facts["gpa"],
            )
        )
        idx += 1

    if "academic_year" in facts:
        tasks.append(
            DecisionTask(
                id=f"d_bool_{idx}",
                decision_type="boolean",
                role="eligibility_gate",
                prompt=f"Is an academic year {facts['academic_year']} student eligible under the policy?",
                fact_key="academic_year",
                fact_value=facts["academic_year"],
            )
        )
        idx += 1

    if "existing_sports_scholarship" in facts:
        tasks.append(
            DecisionTask(
                id=f"d_bool_{idx}",
                decision_type="boolean",
                role="disqualifier",
                prompt=(
                    "Can a student who already holds a sports scholarship receive this scholarship "
                    "(i.e., NOT disqualified by stacking rules)?"
                    if facts["existing_sports_scholarship"]
                    else "Does having no existing sports scholarship avoid scholarship stacking disqualification?"
                ),
                fact_key="existing_sports_scholarship",
                fact_value=facts["existing_sports_scholarship"],
            )
        )
        idx += 1

    if "tenure_months" in facts:
        tasks.append(
            DecisionTask(
                id=f"d_bool_{idx}",
                decision_type="boolean",
                role="eligibility_gate",
                prompt=f"Does {facts['tenure_months']} months of tenure satisfy the minimum service/tenure requirement?",
                fact_key="tenure_months",
                fact_value=facts["tenure_months"],
            )
        )
        idx += 1

    if "requested_days" in facts:
        tasks.append(
            DecisionTask(
                id=f"d_bool_{idx}",
                decision_type="boolean",
                role="eligibility_gate",
                prompt=f"Is a request of {facts['requested_days']} days within the maximum allowed days/limit?",
                fact_key="requested_days",
                fact_value=facts["requested_days"],
            )
        )
        idx += 1

    if "amount_usd" in facts:
        tasks.append(
            DecisionTask(
                id=f"d_bool_{idx}",
                decision_type="boolean",
                role="eligibility_gate",
                prompt=f"Is an expense amount of ${facts['amount_usd']:.2f} within the reimbursable cap/limit?",
                fact_key="amount_usd",
                fact_value=facts["amount_usd"],
            )
        )
        idx += 1

    if "has_receipt" in facts:
        tasks.append(
            DecisionTask(
                id=f"d_bool_{idx}",
                decision_type="boolean",
                role="eligibility_gate",
                prompt=(
                    "Does having a receipt satisfy the documentation requirement?"
                    if facts["has_receipt"]
                    else "Is a reimbursement without a receipt permitted for this expense?"
                ),
                fact_key="has_receipt",
                fact_value=facts["has_receipt"],
            )
        )
        idx += 1

    if "in_probation" in facts and facts["in_probation"]:
        tasks.append(
            DecisionTask(
                id=f"d_bool_{idx}",
                decision_type="boolean",
                role="disqualifier",
                prompt="Is an employee currently in probation eligible for this benefit/policy?",
                fact_key="in_probation",
                fact_value=True,
            )
        )
        idx += 1

    if "employment_type" in facts:
        tasks.append(
            DecisionTask(
                id=f"d_bool_{idx}",
                decision_type="boolean",
                role="eligibility_gate",
                prompt=f"Is a {facts['employment_type']} employee/student eligible under this policy?",
                fact_key="employment_type",
                fact_value=facts["employment_type"],
            )
        )
        idx += 1

    if q_type in ("policy", "multi_condition_decision"):
        if any(w in q_lower for w in ("scholarship", "merit", "grant", "aid")):
            choice_opts = ["Full Merit Eligible", "Partial / Standard Eligible", "Ineligible / Disqualified", "Requires Manual Review"]
        elif any(w in q_lower for w in ("reimburs", "expense", "receipt", "travel", "meal")):
            choice_opts = ["Auto-Approved Within Cap", "Requires Manager Approval", "Not Reimbursable", "Requires Receipt / Review"]
        elif any(w in q_lower for w in ("leave", "pto", "vacation", "remote", "wfh")):
            choice_opts = ["Eligible Under Standard Policy", "Eligible With Manager Approval", "Ineligible Under Policy", "Requires HR Review"]
        else:
            choice_opts = ["Permitted / Eligible", "Conditionally Permitted", "Not Permitted / Ineligible", "Insufficient Information"]

        tasks.append(
            DecisionTask(
                id="d_choice_tier",
                decision_type="choice",
                role="policy_tier",
                prompt=f"Which policy outcome category best applies to: {question}",
                options=choice_opts,
            )
        )

    return QuestionAnalysis(
        question_type=q_type,
        intent_summary=f"Evaluate {q_type.replace('_', ' ')} query against organization policy documents.",
        extracted_facts=facts,
        requires_structured_decisions=len(tasks) > 2 or q_type in ("policy", "multi_condition_decision", "comparison"),
        decision_tasks=tasks,
        provider_used="local_fallback",
    )


async def understand_and_decompose(question: str, chunks: List[RetrievedChunk]) -> QuestionAnalysis:
    provider = settings.resolved_llm_provider()
    if provider == "local_fallback":
        return _local_decompose(question, chunks)

    context_preview = "\n\n".join(f"[{c.citation}] {c.content[:500]}" for c in chunks[:5])
    user_prompt = (
        f"Visitor Question:\n{question}\n\n"
        f"Retrieved Excerpts (for vocabulary/schema alignment only):\n{context_preview}"
    )

    try:
        if provider == "openai":
            data = await _call_openai_json(DECOMPOSE_SYSTEM_PROMPT, user_prompt)
        elif provider == "gemini":
            data = await _call_gemini_json(DECOMPOSE_SYSTEM_PROMPT, user_prompt)
        elif provider == "openai_compatible":
            data = await _call_compat_json(DECOMPOSE_SYSTEM_PROMPT, user_prompt)
        else:
            return _local_decompose(question, chunks)

        tasks: List[DecisionTask] = []
        for i, raw_t in enumerate(data.get("decision_tasks", []), start=1):
            dtype = str(raw_t.get("decision_type", "boolean")).lower()
            if dtype not in {"classification", "boolean", "choice", "score"}:
                dtype = "boolean"
            tasks.append(
                DecisionTask(
                    id=str(raw_t.get("id") or f"d{i}"),
                    decision_type=dtype,
                    role=str(raw_t.get("role") or "eligibility_gate"),
                    prompt=str(raw_t.get("prompt") or question),
                    options=[str(o) for o in (raw_t.get("options") or [])],
                    scale=[int(x) for x in (raw_t.get("scale") or [1, 5])][:2],
                    fact_key=raw_t.get("fact_key"),
                    fact_value=raw_t.get("fact_value"),
                )
            )
        if not tasks:
            return _local_decompose(question, chunks)

        return QuestionAnalysis(
            question_type=str(data.get("question_type", "direct_info")),
            intent_summary=str(data.get("intent_summary", question)),
            extracted_facts=dict(data.get("extracted_facts") or _extract_facts_locally(question)),
            requires_structured_decisions=bool(data.get("requires_structured_decisions", True)),
            decision_tasks=tasks,
            provider_used=provider,
        )
    except Exception:
        fallback = _local_decompose(question, chunks)
        fallback.provider_used = f"{provider}->local_fallback"
        return fallback


def _select_best_sentences(question: str, chunks: List[RetrievedChunk], max_sentences: int = 5) -> List[tuple[str, str]]:
    q_tokens = set(tokenize(question))
    scored: List[tuple[float, str, str]] = []
    seen = set()

    for chunk in chunks:
        for sent in re.split(r"(?<=[.!?])\s+|\n+", chunk.content):
            s = sent.strip()
            if len(s) < 20:
                continue
            key = s.lower()
            if key in seen:
                continue
            seen.add(key)
            s_tokens = set(tokenize(s))
            overlap = len(q_tokens & s_tokens) / max(len(q_tokens), 1)
            score = 0.65 * overlap + 0.35 * chunk.combined_score
            scored.append((score, s, chunk.citation))

    scored.sort(key=lambda x: x[0], reverse=True)
    return [(s, cit) for _, s, cit in scored[:max_sentences]]


def _local_generate_answer(
    question: str,
    analysis: QuestionAnalysis,
    system1_results: List[Dict[str, Any]],
    combined_decision: Dict[str, Any],
    chunks: List[RetrievedChunk],
) -> str:
    if not combined_decision.get("grounded", False):
        return (
            "I could not find relevant information in this organization's uploaded knowledge base "
            "to answer your question accurately. Please rephrase your question or contact the "
            "organization directly for human review."
        )

    lines: List[str] = []
    verdict = combined_decision.get("verdict")
    bool_decisions = [r for r in system1_results if r["decision_type"] == "boolean"]
    choice_decisions = [r for r in system1_results if r["decision_type"] == "choice"]

    if verdict and bool_decisions:
        lines.append(f"**Decision Summary:** {verdict}")
        if choice_decisions:
            top_choice = choice_decisions[0]
            lines.append(
                f"- **Applicable Category:** {top_choice['value']} "
                f"(confidence: {round(top_choice['confidence'] * 100)}%)"
            )
        lines.append("")
        lines.append("**Condition Checks:**")
        for b in bool_decisions:
            badge = "Met" if b["value"] else "Not Met"
            ev = f" — *Evidence: {b['evidence']}*" if b.get("evidence") else ""
            cit = f" ({b['citation']})" if b.get("citation") else ""
            lines.append(
                f"- **{badge}** ({round(b['confidence'] * 100)}% confidence): {b['prompt']}{ev}{cit}"
            )
        lines.append("")

    best_sents = _select_best_sentences(question, chunks, max_sentences=4)
    if best_sents:
        header = "**Policy Details from Knowledge Base:**" if bool_decisions else "**Answer from Knowledge Base:**"
        lines.append(header)
        for sent, cit in best_sents:
            lines.append(f"- {sent} ({cit})")

    return "\n".join(lines).strip()


async def generate_grounded_answer(
    question: str,
    analysis: QuestionAnalysis,
    system1_results: List[Dict[str, Any]],
    combined_decision: Dict[str, Any],
    chunks: List[RetrievedChunk],
) -> tuple[str, str]:
    if not combined_decision.get("grounded", False):
        return (
            "I could not find relevant information in this organization's uploaded knowledge base "
            "to answer your question accurately. Please contact the organization for further assistance.",
            "grounding_guard",
        )

    provider = settings.resolved_llm_provider()
    if provider == "local_fallback":
        return _local_generate_answer(question, analysis, system1_results, combined_decision, chunks), "local_fallback"

    excerpts = "\n\n".join(f"[{c.citation}]\n{c.content}" for c in chunks)
    user_prompt = (
        f"Visitor Question:\n{question}\n\n"
        f"Question Analysis:\n{json.dumps({'question_type': analysis.question_type, 'extracted_facts': analysis.extracted_facts})}\n\n"
        f"System 1 Structured Decision Outputs:\n{json.dumps(system1_results, indent=2)}\n\n"
        f"Application Logic Combined Result:\n{json.dumps(combined_decision, indent=2)}\n\n"
        f"Retrieved Knowledge Excerpts:\n{excerpts}"
    )

    try:
        if provider == "openai":
            return await _call_openai_text(ANSWER_SYSTEM_PROMPT, user_prompt), provider
        if provider == "gemini":
            return await _call_gemini_text(ANSWER_SYSTEM_PROMPT, user_prompt), provider
        if provider == "openai_compatible":
            return await _call_compat_text(ANSWER_SYSTEM_PROMPT, user_prompt), provider
    except Exception:
        pass

    return (
        _local_generate_answer(question, analysis, system1_results, combined_decision, chunks),
        f"{provider}->local_fallback",
    )
