"""Live 0-9 signal score: how much more polished an answer is than the candidate's usual.

UNCALIBRATED. The weights and bands are hand-picked defaults with no ground truth behind
them. A high score means "this answer was delivered unusually smoothly for this person -
consider a follow-up question". It is not a probability of AI use and must never be used
to reject a candidate. Fluent delivery also comes from preparation, rehearsal or expertise.

Each signal is the relative change against the candidate's own median (from
``answer_features.compare_to_self``), clipped to 0..1 in the "more polished" direction:
fewer long pauses, faster speech, fewer fillers, fewer self-corrections. Signals that move
in the "less polished" direction contribute 0, never negative points.
"""

from __future__ import annotations

from typing import Any, Sequence

SCORE_MAX = 9
SCORE_KIND = "demo_tuned_delivery_signal"

# feature -> (weight, direction, full_scale).
#   direction -1: lower than the candidate's usual is "more polished"; +1: higher is.
#   full_scale: the relative change from usual (0.4 = 40%) at which the signal is at full
#   strength; smaller changes scale linearly. Tuned on SIMULATED answers, see
#   docs/signal-score-tuning.md. Self-corrections are measured but not scored: duplicated
#   words from overlapping STT windows used to inflate them.
SIGNALS: dict[str, tuple[float, int, float]] = {
    "long_pauses_per_100_words": (0.35, -1, 0.70),
    "words_per_minute": (0.45, +1, 0.30),
    # Lower weight: Whisper-style ASR drops "um"/"uh", so live filler counts run low.
    "filler_rate_per_100_words": (0.20, -1, 0.70),
    "self_corrections_per_100_words": (0.0, -1, 1.00),
}
LABELS = {
    "long_pauses_per_100_words": "fewer long pauses than usual",
    "words_per_minute": "faster speech than usual",
    "filler_rate_per_100_words": "fewer fillers than usual",
    "self_corrections_per_100_words": "fewer self-corrections than usual",
}

# Bands from the panel mock-up: 0-3 low, 4-5 worth a second look, 6-9 high.
def band(score: int) -> str:
    return "low" if score <= 3 else "second_look" if score <= 5 else "high"


def _relative(value: float, median: float, direction: int, full_scale: float = 1.0) -> float:
    if median <= 0:
        # Nothing to be "fewer" than; for speed, a zero median means no usable baseline.
        return 0.0
    change = direction * (value - median) / median
    return max(0.0, min(1.0, change / full_scale))


def score_answer(
    measurement: dict[str, Any], signals: dict[str, tuple[float, int, float]] | None = None
) -> dict[str, Any]:
    signals = SIGNALS if signals is None else signals
    comp = measurement.get("self_comparison") or {}
    if not measurement.get("complete"):
        return {"status": "waiting", "reason": "answer_in_progress"}
    if comp.get("status") != "compared":
        return {"status": "waiting", "reason": "building_baseline",
                "baseline_answers": comp.get("baseline_answers", 0)}
    features = comp.get("features") or {}
    contributions, used_weight, total = [], 0.0, 0.0
    for name, (weight, direction, full_scale) in signals.items():
        if weight <= 0:
            continue
        f = features.get(name) or {}
        if f.get("value") is None or f.get("self_median") is None:
            continue  # unmeasurable: excluded, and its weight is not counted
        rel = _relative(float(f["value"]), float(f["self_median"]), direction, full_scale)
        used_weight += weight
        total += weight * rel
        contributions.append({
            "signal": name, "label": LABELS[name], "weight": weight,
            "value": f["value"], "self_median": f["self_median"],
            "strength": round(rel, 3), "points": round(SCORE_MAX * weight * rel, 2),
        })
    if used_weight == 0:
        return {"status": "waiting", "reason": "no_measurable_signals"}
    # Renormalise so missing signals do not cap the scale.
    score = int(round(SCORE_MAX * total / used_weight))
    contributions.sort(key=lambda c: c["points"], reverse=True)
    return {"status": "scored", "score": score, "band": band(score), "score_kind": SCORE_KIND,
            "contributions": contributions}


# Follow-up questions: a fixed bank, chosen by the strongest signal, plus one question that
# quotes the answer. Nothing is sent to an external model. Each asks the candidate to
# reason in their own words, which is hard to do from a script.
FOLLOWUP_BANK: dict[str, tuple[str, ...]] = {
    "words_per_minute": (
        "Could you explain that again more slowly, as if to a new teammate?",
        "Which part of that was the hardest to get right, and why?",
    ),
    "long_pauses_per_100_words": (
        "Walk me through how you arrived at that, step by step.",
        "What would you have done differently if you had half the time?",
    ),
    "filler_rate_per_100_words": (
        "Can you give a specific example from your own experience?",
        "What trade-offs did you consider before deciding?",
    ),
}
GENERIC_FOLLOWUPS = (
    "Can you give a specific example from your own experience?",
    "What trade-offs did you consider before deciding?",
)
FOLLOWUP_MIN_SCORE = 3  # suggest follow-ups from the top of the low band upward


def _quote(text: str, max_words: int = 8) -> str:
    words = text.split()
    snippet = " ".join(words[:max_words]).rstrip(",.;:")
    return snippet + ("..." if len(words) > max_words else "")


def suggest_followups(scored: dict[str, Any], answer_text: str) -> dict[str, Any] | None:
    """Two follow-up questions for an answer that scored FOLLOWUP_MIN_SCORE or more."""
    if scored.get("status") != "scored" or scored.get("score", 0) < FOLLOWUP_MIN_SCORE:
        return None
    top = next((c for c in scored.get("contributions", []) if c.get("points", 0) > 0), None)
    bank = FOLLOWUP_BANK.get(top["signal"], GENERIC_FOLLOWUPS) if top else GENERIC_FOLLOWUPS
    questions = []
    if answer_text.strip():
        questions.append(f'You said "{_quote(answer_text)}". Can you go one level deeper on that?')
    questions.append(bank[0])
    return {
        "answer_index": scored.get("answer_index"),
        "reason": top["label"] if top else "delivery differed from this candidate's usual",
        "questions": questions[:2],
        "source": "question_bank",
    }


def session_signal(
    answers: Sequence[dict[str, Any]], signals: dict[str, tuple[float, int, float]] | None = None
) -> dict[str, Any]:
    """Gauge value: the most recent scored answer, plus every answer's score for history."""
    per_answer = []
    for a in answers:
        s = score_answer(a.get("measurements") or {}, signals)
        entry = {"answer_index": a["index"], "start_seconds": a["start_seconds"],
                 "end_seconds": a["end_seconds"], **s}
        # Per-answer follow-ups so a post-interview reviewer sees them for every flagged answer.
        entry["followup"] = suggest_followups({**entry}, a.get("text", ""))
        per_answer.append(entry)
    scored = [p for p in per_answer if p["status"] == "scored"]
    current = scored[-1] if scored else None
    followup = None
    if current is not None:
        text = next((a.get("text", "") for a in answers if a["index"] == current["answer_index"]), "")
        followup = suggest_followups(current, text)
    return {
        "score_kind": SCORE_KIND,
        "calibrated": False,
        "scale": {"min": 0, "max": SCORE_MAX, "bands": {"low": [0, 3], "second_look": [4, 5], "high": [6, 9]}},
        "status": "scored" if current else "waiting",
        "current": current,
        "followup": followup,
        "answers": per_answer,
        "note": "Delivery compared with this candidate's own answers. Not a probability of AI use.",
    }


def session_summary(signal: dict[str, Any]) -> dict[str, Any]:
    """Compact numbers for a sessions list: answers, scored, flagged (>= follow-up score), max."""
    answers = signal.get("answers") or []
    scored = [a for a in answers if a.get("status") == "scored"]
    scores = [int(a["score"]) for a in scored]
    return {
        "answers": len(answers),
        "scored": len(scored),
        "flagged": sum(1 for s in scores if s >= FOLLOWUP_MIN_SCORE),
        "max_score": max(scores) if scores else None,
        "scores": [a.get("score") if a.get("status") == "scored" else None for a in answers],
    }
