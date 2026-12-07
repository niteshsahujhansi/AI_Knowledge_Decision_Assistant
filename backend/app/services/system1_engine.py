"""System 1 Decision Models: Typed, Parallel, Non-Autoregressive Decisions.

Evaluates structured tasks emitted by Stage 1 LLM (`classification`, `boolean`, `choice`, `score`)
using either external System 1 engines (`laya_cloud`, `typesafe_jev`, `laya`) or the calibrated
deterministic local engine (`local_system1`) with explicit rule matching + generic numeric threshold
parsing, softmax probability distributions, and sigmoid confidence scoring.
"""

from __future__ import annotations

import asyncio
import logging
import math
import re
import time
from typing import Any, Dict, List

import httpx
from fastapi import HTTPException, status

from app.core.config import settings
from app.services.llm_provider import DecisionTask
from app.services.retrieval import RetrievedChunk, tokenize


logger = logging.getLogger("akda.system1")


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
        # Collapse single line-wrap newlines from PDF layout extraction so multi-line rules stay intact
        unwrapped = re.sub(r"(?<!\n)\n(?!\n)", " ", c.content)
        for sent in re.split(r"(?<=[.!?])\s+|\n{2,}", unwrapped):
            s = re.sub(r"\s+", " ", sent).strip()
            if len(s) >= 15:
                out.append((s, c.citation))
    return out


def _prompt_overlap(prompt_tokens: set[str], sentence: str) -> int:
    """Count non-stopword prompt tokens appearing in `sentence` to pick topic-matched rules."""
    if not prompt_tokens:
        return 0
    return len(prompt_tokens & set(tokenize(sentence)))


def _coerce_float(val: Any) -> float | None:
    """Safely parse numbers or formatted strings like '92%', 'INR 900', '$60'."""
    if isinstance(val, bool) or val is None:
        return None
    if isinstance(val, (int, float)):
        return float(val)
    if isinstance(val, str):
        m = re.search(r"-?[0-9]+(?:\.[0-9]+)?", val.replace(",", ""))
        if m:
            return float(m.group(0))
    return None


def _coerce_int(val: Any) -> int | None:
    num = _coerce_float(val)
    return int(round(num)) if num is not None else None


def _coerce_bool(val: Any) -> bool | None:
    if isinstance(val, bool):
        return val
    if isinstance(val, str):
        low = val.strip().lower()
        if low in {"true", "yes", "1"}:
            return True
        if low in {"false", "no", "0", "none"}:
            return False
    return bool(val) if val is not None else None


def _evaluate_numeric_or_attribute_rule(
    task: DecisionTask,
    sentences: List[tuple[str, str]],
    extracted_facts: Dict[str, Any],
) -> Dict[str, Any] | None:
    fkey = task.fact_key
    fval = task.fact_value if task.fact_value is not None else extracted_facts.get(fkey or "")
    if not fkey or fval is None:
        return None
    p_tokens = set(tokenize(task.prompt))

    if fkey == "gpa":
        user_gpa = _coerce_float(fval)
        if user_gpa is None:
            return None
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

    if fkey == "board_percentage":
        pct = _coerce_float(fval)
        if pct is None:
            return None
        best_pct: tuple[int, float, str, str] | None = None
        for sent, cit in sentences:
            sl = sent.lower()
            if not any(w in sl for w in ("aggregate", "marks", "board", "waiver", "stream", "score", "secure")):
                continue
            m = re.search(r"(?:at least|minimum(?:\s+of)?|>=?)\s*(\d+(?:\.\d+)?)\s*%", sl)
            if m:
                req = float(m.group(1))
                ov = _prompt_overlap(p_tokens, sent)
                if "full merit" in sl:
                    ov += 1
                if best_pct is None or ov > best_pct[0]:
                    best_pct = (ov, req, sent, cit)
        if best_pct is not None:
            _, req, sent, cit = best_pct
            passed = pct >= req
            prob = _sigmoid(0.35 * (pct - req) + (1.4 if passed else -1.4))
            return {
                "value": passed,
                "probability": prob if passed else round(1.0 - prob, 4),
                "confidence": max(prob, round(1.0 - prob, 4)),
                "evidence": f"Marks {pct}% vs required {req}%: \"{sent}\"",
                "citation": cit,
            }

    if fkey == "attendance_percentage":
        att = _coerce_float(fval)
        if att is None:
            return None
        best_att: tuple[int, float, str, str] | None = None
        for sent, cit in sentences:
            sl = sent.lower()
            if "attendance" not in sl:
                continue
            m = re.search(r"(?:at least|minimum(?:\s+of)?|>=?)\s*(\d+(?:\.\d+)?)\s*%\s*attendance", sl)
            if not m:
                m = re.search(r"less than\s*(\d+(?:\.\d+)?)\s*%\s*attendance", sl)
            if m:
                req = float(m.group(1))
                ov = _prompt_overlap(p_tokens, sent)
                if "full merit" in sl or "waiver" in sl:
                    ov += 1
                if best_att is None or ov > best_att[0]:
                    best_att = (ov, req, sent, cit)
        if best_att is not None:
            _, req, sent, cit = best_att
            passed = att >= req
            prob = _sigmoid(0.35 * (att - req) + (1.4 if passed else -1.4))
            return {
                "value": passed,
                "probability": prob if passed else round(1.0 - prob, 4),
                "confidence": max(prob, round(1.0 - prob, 4)),
                "evidence": f"Attendance {att}% vs required {req}%: \"{sent}\"",
                "citation": cit,
            }

    if fkey == "academic_year":
        yr = _coerce_int(fval)
        if yr is None:
            return None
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
        has_sports = bool(_coerce_bool(fval))
        best_sports: tuple[int, str, str] | None = None
        for sent, cit in sentences:
            sl = sent.lower()
            if any(w in sl for w in ("sports", "athletic", "stack", "concurrent", "concession", "government scholarship")):
                disqualified = any(
                    w in sl for w in ("not eligible", "ineligible", "cannot", "may not", "prohibit", "disqualif", "excluded", "no concurrent", "no double")
                )
                if disqualified:
                    score = _prompt_overlap(p_tokens, sent)
                    if any(w in sl for w in ("sports", "athletic")):
                        score += 3
                    if "government scholarship" in sl or "no double" in sl:
                        score += 2
                    if best_sports is None or score > best_sports[0]:
                        best_sports = (score, sent, cit)
        if best_sports is not None:
            _, sent, cit = best_sports
            passed = not has_sports
            prob = 0.95 if passed else 0.04
            return {
                "value": passed,
                "probability": prob,
                "confidence": max(prob, 1.0 - prob),
                "evidence": f"Sports concession/scholarship stacking rule: \"{sent}\"",
                "citation": cit,
            }

    if fkey == "tenure_months":
        user_mos = _coerce_int(fval)
        if user_mos is None:
            return None
        best_tenure: tuple[int, int, str, str] | None = None
        for sent, cit in sentences:
            sl = sent.lower()
            m_mos = re.search(r"(?:at least|minimum|after|complete[d]?)\s*(\d+)\s*months?", sl)
            m_yrs = re.search(r"(?:at least|minimum|after|complete[d]?)\s*(\d+)\s*years?", sl)
            req_mos = int(m_mos.group(1)) if m_mos else (int(m_yrs.group(1)) * 12 if m_yrs else None)
            if req_mos is not None:
                ov = _prompt_overlap(p_tokens, sent)
                if best_tenure is None or ov > best_tenure[0]:
                    best_tenure = (ov, req_mos, sent, cit)
        if best_tenure is not None:
            _, req_mos, sent, cit = best_tenure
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
        days = _coerce_int(fval)
        if days is None:
            return None
        best_days: tuple[int, int, str, str] | None = None
        for sent, cit in sentences:
            sl = sent.lower()
            if not any(w in sl for w in ("day", "days", "leave", "pto", "consecutive")):
                continue
            m = re.search(r"(?:up to|maximum(?:\s+of)?|max|not exceed)\s*(\d+)\s*(?:consecutive\s*)?(?:business\s*)?days?", sl)
            if m:
                cap = int(m.group(1))
                ov = _prompt_overlap(p_tokens, sent)
                if best_days is None or ov > best_days[0]:
                    best_days = (ov, cap, sent, cit)
        if best_days is not None:
            _, cap, sent, cit = best_days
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
        amt = _coerce_float(fval)
        if amt is None:
            return None
        best_amt: tuple[int, float, str, str] | None = None
        for sent, cit in sentences:
            sl = sent.lower()
            m = re.search(r"(?:up to|maximum(?:\s+of)?|cap(?:\s+of)?|limit(?:\s+of)?|under)\s*\$\s*([0-9]+(?:\.[0-9]+)?)", sl)
            if m:
                cap = float(m.group(1))
                ov = _prompt_overlap(p_tokens, sent)
                if best_amt is None or ov > best_amt[0]:
                    best_amt = (ov, cap, sent, cit)
        if best_amt is not None:
            _, cap, sent, cit = best_amt
            passed = amt <= cap
            prob = _sigmoid(0.1 * (cap - amt) + (1.5 if passed else -1.5))
            return {
                "value": passed,
                "probability": prob if passed else round(1.0 - prob, 4),
                "confidence": max(prob, round(1.0 - prob, 4)),
                "evidence": f"Amount ${amt:.2f} vs cap ${cap:.2f}: \"{sent}\"",
                "citation": cit,
            }

    if fkey == "amount_inr":
        amt = _coerce_float(fval)
        if amt is None:
            return None
        best_inr: tuple[int, float, str, str] | None = None
        for sent, cit in sentences:
            sl = sent.lower()
            m = re.search(
                r"(?:up to|maximum(?:\s+of)?|max|cap(?:\s+of)?|limit(?:\s+of)?|under)\s*(?:a\s+maximum\s+cap\s+of\s*)?(?:inr|rs\.?|₹)\s*([0-9,]+(?:\.[0-9]+)?)",
                sl,
            )
            if m:
                cap = float(m.group(1).replace(",", ""))
                ov = _prompt_overlap(p_tokens, sent)
                if best_inr is None or ov > best_inr[0]:
                    best_inr = (ov, cap, sent, cit)
        if best_inr is not None:
            _, cap, sent, cit = best_inr
            passed = amt <= cap
            prob = _sigmoid(0.01 * (cap - amt) + (1.5 if passed else -1.5))
            return {
                "value": passed,
                "probability": prob if passed else round(1.0 - prob, 4),
                "confidence": max(prob, round(1.0 - prob, 4)),
                "evidence": f"Amount INR {amt:.0f} vs cap INR {cap:.0f}: \"{sent}\"",
                "citation": cit,
            }

    if fkey == "has_receipt":
        has_rec = bool(_coerce_bool(fval))
        for sent, cit in sentences:
            sl = sent.lower()
            if "receipt" not in sl:
                continue
            m = re.search(r"(?:over|above|exceeding|>=?)\s*(?:\$|inr|rs\.?|₹)\s*([0-9,]+(?:\.[0-9]+)?)", sl)
            amt = _coerce_float(extracted_facts.get("amount_usd") or extracted_facts.get("amount_inr"))
            if m and amt is not None:
                thresh = float(m.group(1).replace(",", ""))
                req = amt > thresh
                passed = has_rec or (not req)
                prob = 0.94 if passed else 0.07
                return {
                    "value": passed,
                    "probability": prob,
                    "confidence": max(prob, 1.0 - prob),
                    "evidence": f"Receipt check (amount={amt}, threshold={thresh}): \"{sent}\"",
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

    if fkey == "in_probation":
        in_prob = bool(_coerce_bool(fval))
        for sent, cit in sentences:
            sl = sent.lower()
            if "probation" in sl:
                rule_restricts = any(w in sl for w in ("not eligible", "ineligible", "cannot", "must complete", "after probation", "before taking"))
                passed = (not in_prob) if rule_restricts else True
                prob = 0.93 if passed else 0.07
                return {
                    "value": passed,
                    "probability": prob,
                    "confidence": max(prob, 1.0 - prob),
                    "evidence": f"Probation rule (in_probation={in_prob}): \"{sent}\"",
                    "citation": cit,
                }

    if fkey == "employment_type":
        etype = str(fval).lower()
        best_emp: tuple[int, bool, float, str, str] | None = None
        for sent, cit in sentences:
            sl = sent.lower()
            if etype not in sl:
                continue
            ov = _prompt_overlap(p_tokens, sent)
            if any(w in sl for w in ("not eligible", "ineligible", "excluded")):
                if best_emp is None or ov > best_emp[0]:
                    best_emp = (ov, False, 0.06, sent, cit)
            elif any(w in sl for w in ("eligible", "applies to", "covered", "accrue", "receive")):
                if best_emp is None or ov > best_emp[0]:
                    best_emp = (ov, True, 0.94, sent, cit)
        if best_emp is not None:
            _, passed, prob, sent, cit = best_emp
            return {
                "value": passed,
                "probability": prob,
                "confidence": 0.94,
                "evidence": f"Employment type '{etype}': \"{sent}\"",
                "citation": cit,
            }

    # Generic numeric comparator fallback for arbitrary uploaded PDFs and fact keys
    if isinstance(fval, (int, float)) and not isinstance(fval, bool):
        user_num = float(fval)
        key_tokens = set(tokenize(fkey.replace("_", " ")) + tokenize(task.prompt))
        best_candidate: tuple[int, str, str, float, str] | None = None
        for sent, cit in sentences:
            sl = sent.lower()
            s_tokens = set(tokenize(sl))
            overlap = len(key_tokens & s_tokens)
            if overlap == 0:
                continue
            m_min = re.search(
                r"(?:at least|minimum(?:\s+of)?|min(?:imum)?|>=?)\s*\$?\s*([0-9]+(?:\.[0-9]+)?)",
                sl,
            )
            m_max = re.search(
                r"(?:at most|maximum(?:\s+of)?|max(?:imum)?|up to|no more than|<=|not exceed|cap(?:\s+of)?|within)\s*\$?\s*([0-9]+(?:\.[0-9]+)?)",
                sl,
            )
            m_gt = re.search(r"(?:over|above|more than|greater than|>)\s*\$?\s*([0-9]+(?:\.[0-9]+)?)", sl)
            m_lt = re.search(r"(?:under|below|less than|<)\s*\$?\s*([0-9]+(?:\.[0-9]+)?)", sl)

            op: str | None = None
            thresh: float | None = None
            if m_min:
                op, thresh = ">=", float(m_min.group(1))
            elif m_max:
                op, thresh = "<=", float(m_max.group(1))
            elif m_gt:
                op, thresh = ">", float(m_gt.group(1))
            elif m_lt:
                op, thresh = "<", float(m_lt.group(1))

            if op is not None and thresh is not None:
                if best_candidate is None or overlap > best_candidate[0]:
                    best_candidate = (overlap, sent, cit, thresh, op)

        if best_candidate is not None:
            _, sent, cit, thresh, op = best_candidate
            if op == ">=":
                passed = user_num >= thresh
                delta = user_num - thresh
            elif op == "<=":
                passed = user_num <= thresh
                delta = thresh - user_num
            elif op == ">":
                passed = user_num > thresh
                delta = user_num - thresh
            else:
                passed = user_num < thresh
                delta = thresh - user_num
            scale = max(1.0, abs(thresh) * 0.15)
            prob = _sigmoid((delta / scale) * 2.0 + (1.2 if passed else -1.2))
            return {
                "value": passed,
                "probability": prob if passed else round(1.0 - prob, 4),
                "confidence": max(prob, round(1.0 - prob, 4)),
                "evidence": f"{fkey}={user_num} vs policy {op} {thresh}: \"{sent}\"",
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
            "evidence": [{"source": c.citation, "text": c.content} for c in chunks[:6]],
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


_LAYA_AGENT = None


def _get_laya_agent():
    global _LAYA_AGENT
    if _LAYA_AGENT is None:
        from laya import Agent  # type: ignore  # pragma: no cover

        _LAYA_AGENT = Agent(settings.laya_model_name)
    return _LAYA_AGENT


def _format_laya_state(
    chunks: List[RetrievedChunk],
    extracted_facts: Dict[str, Any],
) -> str:
    """Format user facts cleanly (avoiding raw Python True/False tokens) alongside top policy excerpts.

    Formatting booleans as 'yes'/'no' avoids lexical collision between Python's `True` token
    and System 1 choice labels when evaluated by Laya's non-autoregressive encoder.
    """
    fact_parts: List[str] = []
    for k, v in extracted_facts.items():
        if isinstance(v, bool):
            fact_parts.append(f"{k}={'yes' if v else 'no'}")
        else:
            fact_parts.append(f"{k}={v}")
    facts_line = ", ".join(fact_parts) if fact_parts else "none"
    excerpts = "\n\n".join(f"[{c.citation}] {c.content}" for c in chunks[:6])
    return f"Applicant / User Facts: {facts_line}\n\nPolicy Excerpts:\n{excerpts}"


def _build_laya_question_spec(task: DecisionTask) -> Dict[str, Any]:
    if task.decision_type == "boolean":
        # Keep instructions polarity-aligned with task.prompt ("Is ... permitted?"), while avoiding "true"/"false" collisions.
        if task.role == "disqualifier":
            return {
                "type": "choice",
                "instructions": task.prompt,
                "criteria": {
                    "permitted": "yes, allowed and no policy exclusion, prohibition, or non-stacking rule blocks it",
                    "disqualified": "no, prohibited or disqualified by a policy exclusion or non-stacking rule",
                },
            }
        return {
            "type": "choice",
            "instructions": task.prompt,
            "criteria": {
                "pass": "yes, requirement satisfied and permitted by the policy",
                "fail": "no, requirement not met or fails policy threshold",
            },
        }
    if task.decision_type in ("choice", "classification"):
        opts = task.options or ["Eligible", "Ineligible"]
        return {
            "type": "choice",
            "instructions": task.prompt,
            "criteria": {o: o for o in opts},
        }
    # score
    s_min, s_max = (task.scale[0], task.scale[1]) if len(task.scale) == 2 else (1, 5)
    return {
        "type": "score",
        "instructions": task.prompt,
        "criteria": [str(i) for i in range(s_min, s_max + 1)],
    }


def _parse_laya_response(task: DecisionTask, answers: Dict[str, Any], engine: str) -> Dict[str, Any]:
    ans = answers.get(task.id, answers.get("q", {}))
    probs = ans.get("probabilities") or ans.get("distribution") or {}
    if task.decision_type == "boolean":
        raw_choice = str(ans.get("choice", ans.get("value", "fail"))).lower().strip()
        val = raw_choice in ("pass", "permitted", "true", "yes")
        if "pass" in probs:
            p_true = float(probs["pass"])
        elif "permitted" in probs:
            p_true = float(probs["permitted"])
        elif "true" in probs:
            p_true = float(probs["true"])
        else:
            p_true = float(ans.get("probability", 0.8 if val else 0.2))
        return {
            "id": task.id,
            "decision_type": "boolean",
            "role": task.role,
            "prompt": task.prompt,
            "value": val,
            "probability": round(p_true, 4),
            "confidence": round(max(p_true, 1.0 - p_true), 4),
            "engine": engine,
        }
    if task.decision_type == "score":
        raw_val = ans.get("score", ans.get("expected_value", ans.get("value", 3)))
        try:
            num_val = float(raw_val)
            # Laya's score primitive returns 0-indexed scores (0..N-1) even for ["1".."5"] criteria
            if isinstance(probs, dict) and "0" in probs and task.scale and task.scale[0] == 1:
                num_val += 1.0
        except Exception:
            num_val = 3.0
        conf = float(
            ans.get(
                "answer_confidence",
                max(probs.values()) if isinstance(probs, dict) and probs else ans.get("confidence", 0.75),
            )
        )
        return {
            "id": task.id,
            "decision_type": "score",
            "role": task.role,
            "prompt": task.prompt,
            "value": round(num_val, 2),
            "expected_value": round(num_val, 2),
            "confidence": round(conf, 4),
            "distribution": probs,
            "engine": engine,
        }
    val = ans.get("choice", ans.get("value", (task.options or ["unknown"])[0]))
    default_prob = probs.get(val, 0.75) if isinstance(probs, dict) else 0.75
    conf = float(ans.get("answer_confidence", default_prob))
    return {
        "id": task.id,
        "decision_type": task.decision_type,
        "role": task.role,
        "prompt": task.prompt,
        "value": val,
        "confidence": round(conf, 4),
        "distribution": probs,
        "engine": engine,
    }


async def _call_laya_cloud_batch(
    tasks: List[DecisionTask],
    chunks: List[RetrievedChunk],
    extracted_facts: Dict[str, Any],
) -> List[Dict[str, Any]]:
    """Call a remote hosted Laya HTTP endpoint once for all tasks in a single forward pass."""
    state_text = _format_laya_state(chunks, extracted_facts)
    headers = {"Content-Type": "application/json"}
    if settings.laya_api_key.strip():
        headers["Authorization"] = f"Bearer {settings.laya_api_key.strip()}"

    payload = {
        "state": state_text,
        "questions": {t.id: _build_laya_question_spec(t) for t in tasks},
    }
    async with httpx.AsyncClient(timeout=30.0) as client:
        resp = await client.post(settings.laya_api_url.strip(), headers=headers, json=payload)
        resp.raise_for_status()
        data = resp.json()

    answers = data.get("answers", data)
    return [_parse_laya_response(t, answers, engine="laya_cloud") for t in tasks]


async def _call_laya_cloud(
    task: DecisionTask,
    chunks: List[RetrievedChunk],
    extracted_facts: Dict[str, Any],
) -> Dict[str, Any]:
    results = await _call_laya_cloud_batch([task], chunks, extracted_facts)
    return results[0]


def _resolve_system1_or_raise() -> str:
    provider = settings.resolved_system1_provider()
    if provider == "typesafe_jev" and not settings.typesafe_api_key.strip():
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="SYSTEM1_PROVIDER=typesafe_jev requires TYPESAFE_API_KEY (or set SYSTEM1_PROVIDER=local_system1).",
        )
    if provider == "laya_cloud" and not settings.laya_api_url.strip():
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="SYSTEM1_PROVIDER=laya_cloud requires LAYA_API_URL (or set SYSTEM1_PROVIDER=local_system1).",
        )
    if provider not in {"typesafe_jev", "laya_cloud", "laya", "local_system1"}:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=(
                f"Unsupported SYSTEM1_PROVIDER='{provider}'. "
                "Expected auto, typesafe_jev, laya_cloud, laya, or local_system1."
            ),
        )
    return provider


async def _evaluate_single_task(
    task: DecisionTask,
    chunks: List[RetrievedChunk],
    extracted_facts: Dict[str, Any],
) -> Dict[str, Any]:
    provider = _resolve_system1_or_raise()

    if provider == "typesafe_jev":
        try:
            return await _call_typesafe_jev(task, chunks, extracted_facts)
        except Exception as exc:
            logger.warning("TypeSafe Jev task=%s failed: %s", task.id, exc)
            raise HTTPException(
                status_code=status.HTTP_502_BAD_GATEWAY,
                detail=f"System 1 provider 'typesafe_jev' failed: {exc}",
            )

    if provider == "laya_cloud":
        try:
            return await _call_laya_cloud(task, chunks, extracted_facts)
        except Exception as exc:
            logger.warning("Laya Cloud task=%s failed: %s", task.id, exc)
            raise HTTPException(
                status_code=status.HTTP_502_BAD_GATEWAY,
                detail=f"System 1 provider 'laya_cloud' failed: {exc}",
            )

    if provider == "laya":
        try:
            agent = _get_laya_agent()
            state_text = _format_laya_state(chunks, extracted_facts)
            out = await asyncio.to_thread(
                agent.predict,
                state_text,
                {task.id: _build_laya_question_spec(task)},
            )
            return _parse_laya_response(task, out.get("answers", out), engine="laya")
        except Exception as exc:
            logger.warning("Local Laya task=%s failed: %s", task.id, exc)
            raise HTTPException(
                status_code=status.HTTP_502_BAD_GATEWAY,
                detail=f"System 1 provider 'laya' failed: {exc}",
            )

    return await asyncio.to_thread(_local_system1_evaluate, task, chunks, extracted_facts)


async def evaluate_decisions_parallel(
    tasks: List[DecisionTask],
    chunks: List[RetrievedChunk],
    extracted_facts: Dict[str, Any],
) -> List[Dict[str, Any]]:
    """Run all System 1 decisions concurrently (`laya_cloud` batches in a single forward pass)."""
    if not tasks:
        return []
    t0 = time.perf_counter()
    provider = _resolve_system1_or_raise()
    if provider == "laya_cloud":
        try:
            results = await _call_laya_cloud_batch(tasks, chunks, extracted_facts)
            logger.debug("System 1 batch provider=laya_cloud tasks=%s latency_ms=%.1f", len(results), (time.perf_counter() - t0) * 1000)
            return results
        except Exception as exc:
            logger.warning("Laya Cloud batch failed: %s", exc)
            raise HTTPException(
                status_code=status.HTTP_502_BAD_GATEWAY,
                detail=f"System 1 provider 'laya_cloud' failed: {exc}",
            )
    results = list(await asyncio.gather(*[_evaluate_single_task(t, chunks, extracted_facts) for t in tasks]))
    logger.debug("System 1 parallel provider=%s tasks=%s latency_ms=%.1f", provider, len(results), (time.perf_counter() - t0) * 1000)
    return results
