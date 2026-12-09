"""Within-answer delivery measurements, compared with the candidate's own other answers.

Measurements only. Nothing here is a score, a threshold for AI use, or a verdict; the
score that consumes these is a separate, still-undecided step (decision D4).

Why within-person: comparing an answer with the same candidate's other answers avoids
penalising accents, non-native speakers or a habitually careful style. This mirrors
``fusion/followup.py`` (``long_pause_s``, ``min_answers_for_self_baseline``).

Caveat: Whisper-style ASR often drops "um"/"uh", so live filler counts undercount real
disfluency. A low filler rate from ASR is weak evidence on its own.

Baseline eligibility: only *substantive* complete answers feed the self-baseline
(greetings / mic checks are skipped). Interviewers may also set an explicit
``baseline_started_seconds`` anchor so earlier chit-chat is excluded.
"""

from __future__ import annotations

import re
import statistics
from typing import Any, Sequence

from ..features.linguistic import extract_linguistic_features
from .answers import AnswerWindow, segment_answers

TYPICAL_WORD_SECONDS = 0.5     # longer words are assumed to include a pause
LONG_PAUSE_SECONDS = 1.0        # same default as FollowupConfig.long_pause_s
MIN_BASELINE_ANSWERS = 3        # same default as FollowupConfig.min_answers_for_self_baseline

# Substantive-answer gate for baseline learning (Q&A: skip greetings / mic checks).
MIN_SUBSTANTIVE_WORDS = 12
MIN_SUBSTANTIVE_SECONDS = 8.0
# Short answers that match these are treated as logistics, not baseline material.
_NON_SUBSTANTIVE = tuple(
    re.compile(p, re.IGNORECASE)
    for p in (
        r"^(hi|hello|hey|yo)\b",
        r"\bhow are you\b",
        r"\bnice to meet\b",
        r"\bgood (morning|afternoon|evening)\b",
        r"\bcan you hear me\b",
        r"\b(are you|you) (there|ready)\b",
        r"\b(one|a) (sec|second|minute|moment)\b",
        r"\b(testing|check check|mic check)\b",
        r"\b(give me|need) a (sec|second|minute|moment)\b",
    )
)

# Features compared with the candidate's own median.
COMPARED = (
    "words_per_minute",
    "long_pauses_per_100_words",
    "filler_rate_per_100_words",
    "self_corrections_per_100_words",
)


def _r(x: float | None, d: int = 3) -> float | None:
    return None if x is None else round(x, d)


def is_substantive_for_baseline(
    text: str,
    *,
    word_count: int,
    duration_seconds: float,
) -> bool:
    """True when an answer is long enough / contentful enough to learn delivery from.

    Short logistical exchanges ("hi", "can you hear me") never enter the baseline pool.
    Longer answers (>= 20 words) are accepted even if they open with a greeting.
    """
    if word_count < MIN_SUBSTANTIVE_WORDS and duration_seconds < MIN_SUBSTANTIVE_SECONDS:
        return False
    if word_count >= 20:
        return True
    normalized = re.sub(r"\s+", " ", (text or "").strip())
    return not any(p.search(normalized) for p in _NON_SUBSTANTIVE)


def measure_answer(
    answer: AnswerWindow,
    *,
    long_pause_seconds: float = LONG_PAUSE_SECONDS,
    baseline_started_seconds: float | None = None,
) -> dict[str, Any]:
    words = answer.words
    n = answer.word_count
    duration = answer.end_seconds - answer.start_seconds
    # Whisper often stretches the word before a pause across the silence, so a pause can
    # show up as an over-long word instead of a gap. Count the excess over a typical word
    # (TYPICAL_WORD_SECONDS) as pause time as well as the gap between words.
    gaps = [
        float(b["start"]) - float(a["end"]) + max(0.0, float(a["end"]) - float(a["start"]) - TYPICAL_WORD_SECONDS)
        for a, b in zip(words, words[1:])
    ]
    long_pauses = [g for g in gaps if g >= long_pause_seconds]
    ling = extract_linguistic_features(answer.text)
    corrections = ling["self_correction_count"]
    substantive = is_substantive_for_baseline(
        answer.text, word_count=n, duration_seconds=duration
    )
    after_anchor = (
        True
        if baseline_started_seconds is None
        else answer.start_seconds >= float(baseline_started_seconds)
    )
    eligible = bool(answer.complete and substantive and after_anchor)
    return {
        "answer_index": answer.index,
        "complete": answer.complete,
        "word_count": n,
        "duration_seconds": _r(duration),
        "words_per_minute": _r(60.0 * n / duration, 1) if duration > 0 else None,
        "long_pause_count": len(long_pauses),
        "long_pauses_per_100_words": _r(100.0 * len(long_pauses) / n) if n else None,
        "max_pause_seconds": _r(max(gaps)) if gaps else None,
        "filler_word_count": ling["filler_word_count"],
        "filler_rate_per_100_words": ling["filler_rate_per_100_words"],
        "self_correction_count": corrections,
        "self_corrections_per_100_words": _r(100.0 * corrections / n) if n else None,
        "substantive": substantive,
        "baseline_eligible": eligible,
        "baseline_excluded_reason": (
            None
            if eligible
            else (
                "incomplete"
                if not answer.complete
                else "before_baseline_start"
                if not after_anchor
                else "non_substantive"
            )
        ),
    }


def compare_to_self(
    measurements: Sequence[dict[str, Any]], *, min_baseline: int | None = None
) -> list[dict[str, Any]]:
    """Add a ``self_comparison`` to each measurement.

    The baseline for an answer is the median of the candidate's OTHER complete
    *baseline-eligible* answers (leave-one-out), so greetings / pre-anchor speech
    never pull the baseline. Incomplete or non-eligible answers may still be compared
    once enough eligible peers exist.
    """
    min_baseline = MIN_BASELINE_ANSWERS if min_baseline is None else min_baseline
    eligible = [m for m in measurements if m.get("baseline_eligible")]
    out = []
    for m in measurements:
        others = [o for o in eligible if o["answer_index"] != m["answer_index"]]
        if len(others) < min_baseline:
            out.append({
                **m,
                "self_comparison": {
                    "status": "insufficient_baseline",
                    "baseline_answers": len(others),
                },
            })
            continue
        features = {}
        for f in COMPARED:
            vals = [o[f] for o in others if o.get(f) is not None]
            value = m.get(f)
            if value is None or len(vals) < min_baseline:
                features[f] = {"value": value, "self_median": None, "difference": None}
                continue
            med = statistics.median(vals)
            features[f] = {"value": value, "self_median": _r(med), "difference": _r(value - med)}
        out.append({
            **m,
            "self_comparison": {
                "status": "compared",
                "baseline_answers": len(others),
                "features": features,
            },
        })
    return out


def measure_answers(
    answers: Sequence[AnswerWindow],
    *,
    baseline_started_seconds: float | None = None,
) -> list[dict[str, Any]]:
    return compare_to_self([
        measure_answer(a, baseline_started_seconds=baseline_started_seconds) for a in answers
    ])


def answers_view(
    segments: Sequence[dict[str, Any]],
    *,
    now_seconds: float | None,
    session_open: bool,
    baseline_started_seconds: float | None = None,
) -> list[dict[str, Any]]:
    """Answers + measurements for a stored session, in the API/panel shape.

    Only final transcript segments are used. For a stopped session every answer is
    complete (the candidate cannot still be speaking); for an open one, the last answer
    stays incomplete until ``now_seconds`` is far enough past it.
    """
    words = [w for s in segments if s.get("is_final") for w in (s.get("words") or [])]
    now = now_seconds if session_open else float("inf")
    answers = segment_answers(words, now_seconds=now)
    measured = {
        m["answer_index"]: m
        for m in measure_answers(answers, baseline_started_seconds=baseline_started_seconds)
    }
    return [{**a.to_dict(), "measurements": measured[a.index]} for a in answers]


def baseline_summary(
    answers: Sequence[dict[str, Any]],
    *,
    baseline_started_seconds: float | None,
) -> dict[str, Any]:
    """Compact baseline status for the panel / dashboard."""
    measurements = [a.get("measurements") or {} for a in answers]
    eligible = sum(1 for m in measurements if m.get("baseline_eligible"))
    excluded = sum(1 for m in measurements if m.get("complete") and not m.get("baseline_eligible"))
    return {
        "started_seconds": baseline_started_seconds,
        "mode": "anchored" if baseline_started_seconds is not None else "auto",
        "eligible_complete": eligible,
        "excluded_complete": excluded,
        "min_baseline_answers": MIN_BASELINE_ANSWERS,
        "note": (
            "Baseline uses substantive answers only (greetings and mic checks are skipped). "
            "Click Start baseline after logistics if you want to ignore earlier speech."
        ),
    }
