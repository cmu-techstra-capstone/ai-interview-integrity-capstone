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


def session_signal(
    answers: Sequence[dict[str, Any]], signals: dict[str, tuple[float, int, float]] | None = None
) -> dict[str, Any]:
    """Gauge value: the most recent scored answer, plus every answer's score for history."""
    per_answer = []
    for a in answers:
        s = score_answer(a.get("measurements") or {}, signals)
        per_answer.append({"answer_index": a["index"], "start_seconds": a["start_seconds"],
                           "end_seconds": a["end_seconds"], **s})
    scored = [p for p in per_answer if p["status"] == "scored"]
    current = scored[-1] if scored else None
    return {
        "score_kind": SCORE_KIND,
        "calibrated": False,
        "scale": {"min": 0, "max": SCORE_MAX, "bands": {"low": [0, 3], "second_look": [4, 5], "high": [6, 9]}},
        "status": "scored" if current else "waiting",
        "current": current,
        "answers": per_answer,
        "note": "Delivery compared with this candidate's own answers. Not a probability of AI use.",
    }
