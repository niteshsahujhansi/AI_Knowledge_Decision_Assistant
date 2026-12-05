"""System 1 Decision Models: Typed, Parallel, Non-Autoregressive Decisions."""

from __future__ import annotations

import asyncio
import math
import re
from typing import Any, Dict, List

import httpx

from app.core.config import settings
from app.services.llm_provider import DecisionTask
from app.services.retrieval import RetrievedChunk, tokenize


def _softmax(logits: List[float]) -> List[float]:
    if not logits:
        return []
    m = max(logits)
    exps = [math.exp(x - m) for x in logits]
    s = sum(exps) or 1.0
    return [round(e / s, 4) for e in exps]


def _sigmoid(x: float) -> float:
    x = max(-12.0, min(12.0, x))
    return round(1.0 / (1.0 + math.exp(-x)), 4)


def _split_evidence_sentences(chunks: List[RetrievedChunk]) -> List[tuple[str, str]]:
    out: List[tuple[str, str]] = []
    for c in chunks:
        for sent in re.split(r"(?<=[.!?])\s+|\n+", c.content):
            s = sent.strip()
            if len(s) >= 15:
                out.append((s, c.citation))
    return out


def _evaluate_numeric_or_attribute_rule(
    task: DecisionTask,
    sentences: List[tuple[str, str]],
    extracted_facts: Dict[str, Any],
) -> Dict[str, Any] | None:
    fkey = task.fact_key
    fval = task.fact_value if task.fact_value is not None else extracted_facts.get(fkey or "")
    if not fkey or fval is None:
        return None

    if fkey == "gpa":
        user_gpa = float(fval)
        best_match = None
        for sent, cit in sentences:
            sl = sent.lower()
            if "gpa" not in sl:
                continue
            m = re.search(r"(?:minimum|at least|>=?|of)\s*([0-4](?:\.[0-9]+)?)", sl)
            if not m:
                m = re.search(r"([0-4](?:\.[0-9]+)?)\s*(?:gpa|or higher|minimum)", sl)
            if m:
                req = float(m.group(1))
                if best_match is None or "merit" in sl or "full" in sl:
                    best_match = (req, sent, cit)
        if best_match:
            req, sent, cit = best_match
            passed = user_gpa >= req
            prob = _sigmoid(4.0 * (user_gpa - req) + (1.2 if passed else -1.2))
            return {
                "value": passed,
                "probability": prob if passed else round(1.0 - prob, 4),
                "confidence": max(prob, round(1.0 - prob, 4)),
                "evidence": f"User GPA {user_gpa} vs required {req}: \"{sent}\"",
                "citation": cit,
            }

    if fkey == "academic_year":
        yr = int(fval)
        for sent, cit in sentences:
            sl = sent.lower()
            if "year" not in sl and "freshman" not in sl and "sophomore" not in sl:
                continue
            if any(p in sl for p in ("first-year", "first year", "year 1", "freshmen")) and any(
                n in sl for n in ("not eligible", "ineligible", "excluded", "except", "second-year", "2nd")
            ):
                passed = yr >= 2
                prob = 0.94 if passed else 0.06
                return {
                    "value": passed,
                    "probability": prob,
                    "confidence": max(prob, 1.0 - prob),
                    "evidence": f"Academic year {yr}: \"{sent}\"",
                    "citation": cit,
                }
            m = re.search(r"(?:second|2nd|year\s*2)\s*(?:year|through|and above|or higher|\+)", sl)
            if m:
                passed = yr >= 2
                prob = 0.93 if passed else 0.08
                return {
                    "value": passed,
                    "probability": prob,
                    "confidence": max(prob, 1.0 - prob),
                    "evidence": f"Academic year {yr}: \"{sent}\"",
                    "citation": cit,
                }

    if fkey == "existing_sports_scholarship":
        has_sports = bool(fval)
        for sent, cit in sentences:
            sl = sent.lower()
            if "sports" in sl or "athletic" in sl or "stack" in sl or "concurrent" in sl:
                disqualified = any(
                    w in sl for w in ("not eligible", "ineligible", "cannot", "may not", "prohibit", "disqualif", "excluded", "no concurrent")
                )
                if disqualified:
                    passed = not has_sports
                    prob = 0.95 if passed else 0.04
                    return {
                        "value": passed,
                        "probability": prob,
                        "confidence": max(prob, 1.0 - prob),
                        "evidence": f"Sports scholarship stacking rule: \"{sent}\"",
                        "citation": cit,
                    }

    if fkey == "tenure_months":
        user_mos = int(fval)
        for sent, cit in sentences:
            sl = sent.lower()
            m_mos = re.search(r"(?:at least|minimum|after|complete[d]?)\s*(\d+)\s*months?", sl)
            m_yrs = re.search(r"(?:at least|minimum|after|complete[d]?)\s*(\d+)\s*years?", sl)
            req_mos = int(m_mos.group(1)) if m_mos else (int(m_yrs.group(1)) * 12 if m_yrs else None)
            if req_mos is not None:
                passed = user_mos >= req_mos
                prob = _sigmoid(0.5 * (user_mos - req_mos) + (1.5 if passed else -1.5))
                return {
                    "value": passed,
                    "probability": prob if passed else round(1.0 - prob, 4),
                    "confidence": max(prob, round(1.0 - prob, 4)),
                    "evidence": f"Tenure {user_mos} months vs required {req_mos} months: \"{sent}\"",
                    "citation": cit,
                }

    if fkey == "requested_days":
        days = int(fval)
        for sent, cit in sentences:
            sl = sent.lower()
            if not any(w in sl for w in ("day", "days", "leave", "pto", "consecutive")):
                continue
            m = re.search(r"(?:up to|maximum(?:\s+of)?|max|not exceed)\s*(\d+)\s*(?:consecutive\s*)?(?:business\s*)?days?", sl)
            if m:
                cap = int(m.group(1))
                passed = days <= cap
                prob = _sigmoid(0.8 * (cap - days) + (1.5 if passed else -1.5))
                return {
                    "value": passed,
                    "probability": prob if passed else round(1.0 - prob, 4),
                    "confidence": max(prob, round(1.0 - prob, 4)),
                    "evidence": f"Requested {days} days vs limit {cap} days: \"{sent}\"",
                    "citation": cit,
                }

    if fkey == "amount_usd":
        amt = float(fval)
        for sent, cit in sentences:
            sl = sent.lower()
            m = re.search(r"(?:up to|maximum(?:\s+of)?|cap(?:\s+of)?|limit(?:\s+of)?|under)\s*\$\s*([0-9]+(?:\.[0-9]+)?)", sl)
            if m:
                cap = float(m.group(1))
                passed = amt <= cap
                prob = _sigmoid(0.1 * (cap - amt) + (1.5 if passed else -1.5))
                return {
                    "value": passed,
                    "probability": prob if passed else round(1.0 - prob, 4),
                    "confidence": max(prob, round(1.0 - prob, 4)),
                    "evidence": f"Amount ${amt:.2f} vs cap ${cap:.2f}: \"{sent}\"",
                    "citation": cit,
                }

    if fkey == "has_receipt":
        has_rec = bool(fval)
        for sent, cit in sentences:
            sl = sent.lower()
            if "receipt" not in sl:
                continue
            m = re.search(r"(?:over|above|exceeding|>=?)\s*\$\s*([0-9]+(?:\.[0-9]+)?)", sl)
            amt = extracted_facts.get("amount_usd")
            if m and amt is not None:
                thresh = float(m.group(1))
                req = float(amt) > thresh
                passed = has_rec or (not req)
                prob = 0.94 if passed else 0.07
                return {
                    "value": passed,
                    "probability": prob,
                    "confidence": max(prob, 1.0 - prob),
                    "evidence": f"Receipt check (amount=${amt}, threshold=${thresh}): \"{sent}\"",
                    "citation": cit,
                }
            if any(w in sl for w in ("required", "must submit", "mandatory")):
                passed = has_rec
                prob = 0.93 if passed else 0.07
                return {
                    "value": passed,
                    "probability": prob,
                    "confidence": max(prob, 1.0 - prob),
                    "evidence": f"Receipt rule: \"{sent}\"",
                    "citation": cit,
                }

    if fkey == "in_probation" and bool(fval):
        for sent, cit in sentences:
            sl = sent.lower()
            if "probation" in sl:
                disqualified = any(w in sl for w in ("not eligible", "ineligible", "cannot", "must complete", "after probation"))
                passed = not disqualified
                prob = 0.93 if passed else 0.07
                return {
                    "value": passed,
                    "probability": prob,
                    "confidence": max(prob, 1.0 - prob),
                    "evidence": f"Probation rule: \"{sent}\"",
                    "citation": cit,
                }

    if fkey == "employment_type":
        etype = str(fval).lower()
        for sent, cit in sentences:
            sl = sent.lower()
            if etype in sl and any(w in sl for w in ("not eligible", "ineligible", "excluded")):
                return {
                    "value": False,
                    "probability": 0.06,
                    "confidence": 0.94,
                    "evidence": f"Employment type '{etype}': \"{sent}\"",
                    "citation": cit,
                }
            if etype in sl and any(w in sl for w in ("eligible", "applies to", "covered")):
                return {
                    "value": True,
                    "probability": 0.94,
                    "confidence": 0.94,
                    "evidence": f"Employment type '{etype}': \"{sent}\"",
                    "citation": cit,
                }

    return None


def _local_system1_evaluate(
    task: DecisionTask,
    chunks: List[RetrievedChunk],
    extracted_facts: Dict[str, Any],
) -> Dict[str, Any]:
    sentences = _split_evidence_sentences(chunks)

    if task.decision_type == "classification":
        options = task.options or ["direct_info", "policy", "procedural", "multi_condition_decision", "comparison", "out_of_scope"]
        p_low = task.prompt.lower()
        logits: List[float] = []
        for opt in options:
            score = 0.2
            if opt == "multi_condition_decision" and (len(extracted_facts) >= 2 or "eligible" in p_low or "qualify" in p_low):
                score += 2.6 if len(extracted_facts) >= 2 else 1.1
            elif opt == "comparison" and any(w in p_low for w in ("compare", "difference", "versus", " vs ")):
                score += 2.8
            elif opt == "procedural" and any(w in p_low for w in ("how ", "steps", "apply", "submit", "process")):
                score += 2.5
            elif opt == "policy" and any(w in p_low for w in ("policy", "rule", "allowed", "eligible", "limit", "cap")):
                score += 2.1
            elif opt == "direct_info":
                score += 1.4
            elif opt == "out_of_scope" and (not chunks or chunks[0].combined_score < settings.grounding_min_relevance):
                score += 3.2
            logits.append(score)
        probs = _softmax(logits)
        dist = dict(zip(options, probs))
        best_opt = max(dist, key=lambda k: dist[k])
        return {
            "id": task.id,
            "decision_type": "classification",
            "role": task.role,
            "prompt": task.prompt,
            "value": best_opt,
            "confidence": dist[best_opt],
            "distribution": dist,
            "engine": "local_system1",
        }

    if task.decision_type == "score":
        scale_min, scale_max = (task.scale[0], task.scale[1]) if len(task.scale) == 2 else (1, 5)
        if not chunks:
            dist = {str(k): (1.0 if k == scale_min else 0.0) for k in range(scale_min, scale_max + 1)}
            return {
                "id": task.id,
                "decision_type": "score",
                "role": task.role,
                "prompt": task.prompt,
                "value": float(scale_min),
                "expected_value": float(scale_min),
                "confidence": 1.0,
                "distribution": dist,
                "engine": "local_system1",
            }
        top_score = chunks[0].combined_score
        avg_top3 = sum(c.combined_score for c in chunks[:3]) / min(3, len(chunks))
        raw_strength = min(1.0, max(0.0, 0.72 * top_score + 0.28 * avg_top3))
        target = min(float(scale_max), max(float(scale_min), scale_min + raw_strength * (scale_max - scale_min) * 1.15))
        levels = list(range(scale_min, scale_max + 1))
        logits = [-((lvl - target) ** 2) * 1.8 for lvl in levels]
        probs = _softmax(logits)
        dist = {str(lvl): p for lvl, p in zip(levels, probs)}
        expected = round(sum(lvl * p for lvl, p in zip(levels, probs)), 2)
        return {
            "id": task.id,
            "decision_type": "score",
            "role": task.role,
            "prompt": task.prompt,
            "value": expected,
            "expected_value": expected,
            "confidence": max(probs),
            "distribution": dist,
            "engine": "local_system1",
        }

    if task.decision_type == "boolean":
        rule_hit = _evaluate_numeric_or_attribute_rule(task, sentences, extracted_facts)
        if rule_hit is not None:
            return {
                "id": task.id,
                "decision_type": "boolean",
                "role": task.role,
                "prompt": task.prompt,
                "value": rule_hit["value"],
                "probability": rule_hit["probability"],
                "confidence": rule_hit["confidence"],
                "evidence": rule_hit["evidence"],
                "citation": rule_hit["citation"],
                "engine": "local_system1",
            }

        p_tokens = set(tokenize(task.prompt))
        best_sent = ""
        best_cit = chunks[0].citation if chunks else ""
        best_overlap = -1.0
        for sent, cit in sentences:
            s_tokens = set(tokenize(sent))
            ov = len(p_tokens & s_tokens) / max(len(p_tokens), 1)
            if ov > best_overlap:
                best_overlap = ov
                best_sent = sent
                best_cit = cit

        sl = best_sent.lower()
        neg_hits = sum(1 for w in ("not eligible", "ineligible", "prohibited", "cannot", "never", "excluded", "denied") if w in sl)
        pos_hits = sum(1 for w in ("eligible", "allowed", "permitted", "approved", "covered", "qualifies", "may ") if w in sl)
        prob_true = _sigmoid((pos_hits - neg_hits) * 1.4 + best_overlap * 1.2)
        val = prob_true >= 0.5
        return {
            "id": task.id,
            "decision_type": "boolean",
            "role": task.role,
            "prompt": task.prompt,
            "value": val,
            "probability": prob_true,
            "confidence": prob_true if val else round(1.0 - prob_true, 4),
            "evidence": best_sent[:220],
            "citation": best_cit,
            "engine": "local_system1",
        }

    options = task.options or ["Eligible", "Conditionally Eligible", "Ineligible"]
    all_text = " ".join(c.content.lower() for c in chunks[:3])
    logits = [0.5 + sum(1 for t in set(tokenize(opt)) if t in all_text) * 0.8 for opt in options]
    probs = _softmax(logits)
    dist = dict(zip(options, probs))
    selected = max(dist, key=lambda k: dist[k])
    return {
        "id": task.id,
        "decision_type": "choice",
        "role": task.role,
        "prompt": task.prompt,
        "value": selected,
        "confidence": dist[selected],
        "distribution": dist,
        "engine": "local_system1",
    }


async def _call_typesafe_jev(
    task: DecisionTask,
    chunks: List[RetrievedChunk],
    extracted_facts: Dict[str, Any],
) -> Dict[str, Any]:
    payload: Dict[str, Any] = {
        "state": {
            "extracted_facts": extracted_facts,
            "evidence": [{"source": c.citation, "text": c.content} for c in chunks[:4]],
        },
        "question": task.prompt,
        "type": "noul" if task.decision_type == "boolean" else task.decision_type,
    }
    if task.options:
        payload["options"] = task.options
    if task.decision_type == "score":
        payload["scale"] = task.scale

    async with httpx.AsyncClient(timeout=12.0) as client:
        resp = await client.post(
            settings.typesafe_api_url,
            headers={
                "Authorization": f"Bearer {settings.typesafe_api_key.strip()}",
                "Content-Type": "application/json",
            },
            json=payload,
        )
        resp.raise_for_status()
        data = resp.json()

    return {
        "id": task.id,
        "decision_type": task.decision_type,
        "role": task.role,
        "prompt": task.prompt,
        "value": data.get("decision", data.get("value")),
        "probability": data.get("probability", data.get("confidence", 0.85)),
        "confidence": data.get("confidence", 0.85),
        "distribution": data.get("probabilities", data.get("distribution", {})),
        "engine": "typesafe_jev",
    }


async def _evaluate_single_task(
    task: DecisionTask,
    chunks: List[RetrievedChunk],
    extracted_facts: Dict[str, Any],
) -> Dict[str, Any]:
    provider = settings.resolved_system1_provider()
    if provider == "typesafe_jev" and settings.typesafe_api_key.strip():
        try:
            return await _call_typesafe_jev(task, chunks, extracted_facts)
        except Exception:
            res = _local_system1_evaluate(task, chunks, extracted_facts)
            res["engine"] = "typesafe_jev->local_system1"
            return res

    if provider == "laya":
        try:
            import laya  # type: ignore  # pragma: no cover

            context_text = "\n".join(f"[{c.citation}] {c.content}" for c in chunks[:3])
            if hasattr(laya, "decide"):
                out = await asyncio.to_thread(
                    laya.decide,
                    state={"facts": extracted_facts, "context": context_text},
                    question=task.prompt,
                    decision_type=task.decision_type,
                    options=task.options,
                )
                return {
                    "id": task.id,
                    "decision_type": task.decision_type,
                    "role": task.role,
                    "prompt": task.prompt,
                    "value": out.get("value"),
                    "confidence": float(out.get("confidence", 0.8)),
                    "distribution": out.get("distribution", {}),
                    "engine": "laya",
                }
        except Exception:
            res = _local_system1_evaluate(task, chunks, extracted_facts)
            res["engine"] = "laya->local_system1"
            return res

    return await asyncio.to_thread(_local_system1_evaluate, task, chunks, extracted_facts)


async def evaluate_decisions_parallel(
    tasks: List[DecisionTask],
    chunks: List[RetrievedChunk],
    extracted_facts: Dict[str, Any],
) -> List[Dict[str, Any]]:
    if not tasks:
        return []
    return list(await asyncio.gather(*[_evaluate_single_task(t, chunks, extracted_facts) for t in tasks]))
