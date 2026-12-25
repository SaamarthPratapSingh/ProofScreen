import json
from typing import Optional

VERDICT_MULTIPLIERS = {
    "met": 1.0,
    "adjacent": 0.7,
    "partial": 0.5,
    "unclear": 0.25,
    "missing": 0.0,
}


def _safe_json_list(raw: Optional[str]) -> list:
    if not raw:
        return []
    try:
        parsed = json.loads(raw)
        return parsed if isinstance(parsed, list) else []
    except (TypeError, json.JSONDecodeError):
        return []


def compute_candidate_score(
    criteria: list,
    evaluations: list,
    gap_questions: Optional[list] = None,
) -> dict:
    eval_by_crit = {ev.criterion_id: ev for ev in evaluations}
    gap_by_crit = {}
    for gq in gap_questions or []:
        if gq.criterion_id not in gap_by_crit or gq.answer_text is not None:
            gap_by_crit[gq.criterion_id] = gq

    ordered_criteria = sorted(criteria, key=lambda c: (getattr(c, "position", 0), c.id))

    total_weight = 0.0
    earned_weight = 0.0
    knockout_failed = False
    knockout_adjacent_review = False
    unverified_claims = 0
    adjacent_count = 0
    gaps_answered_count = 0
    gaps_resolved_count = 0
    details = []

    for c in ordered_criteria:
        ev = eval_by_crit.get(c.id)
        if not ev:
            continue

        gq = gap_by_crit.get(c.id)
        has_answer = (
            gq is not None
            and bool((gq.answer_text or "").strip())
            and gq.answer_verdict is not None
        )
        is_human = ev.human_override_verdict is not None
        flagged_unverified = False
        effective_source = "resume_ai"

        # Strict precedence: Human override > Verified gap answer > Original resume AI
        if is_human:
            effective_verdict = ev.human_override_verdict.lower()
            effective_source = "human_override"
        elif has_answer:
            gaps_answered_count += 1
            raw_ans = gq.answer_verdict.lower()
            if not gq.answer_quote_verified and raw_ans in ("met", "adjacent", "partial"):
                unverified_claims += 1
                flagged_unverified = True
                effective_verdict = "unclear"
                effective_source = "gap_answer_unverified"
            else:
                effective_verdict = raw_ans
                effective_source = "gap_answer"
                if effective_verdict in ("met", "adjacent", "partial"):
                    gaps_resolved_count += 1
        else:
            effective_verdict = (ev.ai_verdict or "missing").lower()
            if not ev.quote_verified and effective_verdict in ("met", "adjacent", "partial"):
                unverified_claims += 1
                flagged_unverified = True
                effective_verdict = "unclear"

        if effective_verdict == "adjacent":
            adjacent_count += 1

        if c.is_knockout:
            max_points = 0.0
            points_earned = 0.0
            if effective_verdict != "met":
                knockout_failed = True
                if effective_verdict == "adjacent":
                    knockout_adjacent_review = True
        else:
            max_points = float(c.weight)
            points_earned = round(
                max_points * VERDICT_MULTIPLIERS.get(effective_verdict, 0.0), 2
            )
            total_weight += max_points
            earned_weight += points_earned

        gap_followup = None
        if gq is not None:
            gap_followup = {
                "question_id": gq.id,
                "question": gq.question,
                "what_good_looks_like": gq.what_good_looks_like,
                "answer_text": gq.answer_text,
                "answer_verdict": gq.answer_verdict,
                "answer_quote": gq.answer_quote,
                "answer_quote_verified": bool(gq.answer_quote_verified) if has_answer else None,
                "answer_match_type": gq.answer_match_type if has_answer else None,
                "answer_note": gq.answer_note,
                "answer_injection_hits": _safe_json_list(gq.answer_injection_hits_json),
                "applied_to_score": effective_source in ("gap_answer", "gap_answer_unverified"),
            }

        details.append(
            {
                "evaluation_id": ev.id,
                "criterion_id": c.id,
                "criterion": c.name,
                "is_knockout": c.is_knockout,
                "weight": float(c.weight),
                "ai_verdict": ev.ai_verdict,
                "human_override_verdict": ev.human_override_verdict,
                "effective_verdict": effective_verdict,
                "effective_source": effective_source,
                "quoted_evidence": ev.quoted_evidence,
                "ai_note": ev.ai_note,
                "human_note": ev.human_note,
                "quote_verified": bool(ev.quote_verified),
                "match_type": ev.match_type,
                "match_confidence": float(ev.match_confidence),
                "flagged_unverified": flagged_unverified,
                "points_earned": points_earned,
                "max_points": max_points,
                "gap_followup": gap_followup,
            }
        )

    score_pct = round((earned_weight / total_weight) * 100, 1) if total_weight > 0 else 0.0
    return {
        "score_pct": score_pct,
        "earned_points": round(earned_weight, 2),
        "max_points": round(total_weight, 2),
        "knockout_failed": knockout_failed,
        "knockout_adjacent_review": knockout_adjacent_review,
        "unverified_claims": unverified_claims,
        "adjacent_count": adjacent_count,
        "gaps_answered_count": gaps_answered_count,
        "gaps_resolved_count": gaps_resolved_count,
        "details": details,
    }