"""Split a live word stream into answer windows by silence (pure function, no I/O).

Assumption (verify on a real call): Meet tab capture carries the *remote* participant's
audio, so the stream is the candidate speaking. The interviewer's questions are NOT in it.
A long silence therefore means "the candidate stopped talking" - it could be the
interviewer asking, the candidate thinking, or both. ``gap_before_seconds`` records that
silence without claiming which it was; do not read it as response latency.

Thresholds are engineering defaults, not validated values.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Iterable

ANSWER_GAP_SECONDS = 2.5   # silence at least this long ends an answer
MIN_ANSWER_WORDS = 5       # shorter runs are back-channel ("yes", "okay"), not answers


@dataclass(frozen=True)
class AnswerWindow:
    index: int
    start_seconds: float
    end_seconds: float
    word_count: int
    text: str
    gap_before_seconds: float | None  # silence since the previous answer ended; None for the first
    complete: bool                    # False while the final run may still be growing
    words: tuple[dict[str, Any], ...] = field(default=(), repr=False, compare=False)

    def to_dict(self) -> dict[str, Any]:
        return {
            "index": self.index,
            "start_seconds": self.start_seconds,
            "end_seconds": self.end_seconds,
            "word_count": self.word_count,
            "text": self.text,
            "gap_before_seconds": self.gap_before_seconds,
            "complete": self.complete,
        }


def segment_answers(
    words: Iterable[dict[str, Any]],
    *,
    now_seconds: float | None = None,
    gap_seconds: float = ANSWER_GAP_SECONDS,
    min_words: int = MIN_ANSWER_WORDS,
) -> list[AnswerWindow]:
    """Group timestamped words (``{"text","start","end"}``) into answers.

    The last run is ``complete`` only if ``now_seconds`` is at least ``gap_seconds`` past
    its end; otherwise the candidate may still be speaking. Words without usable
    timestamps are skipped rather than guessed.
    """
    ordered = sorted(
        (w for w in words if w.get("text") and w.get("start") is not None and w.get("end") is not None),
        key=lambda w: (float(w["start"]), float(w["end"])),
    )
    runs: list[list[dict[str, Any]]] = []
    for w in ordered:
        if runs and float(w["start"]) - float(runs[-1][-1]["end"]) < gap_seconds:
            runs[-1].append(w)
        else:
            runs.append([w])

    out: list[AnswerWindow] = []
    prev_end: float | None = None
    for i, run in enumerate(runs):
        start, end = float(run[0]["start"]), float(run[-1]["end"])
        is_last = i == len(runs) - 1
        complete = (not is_last) or (now_seconds is not None and now_seconds - end >= gap_seconds)
        if len(run) < min_words:
            continue  # too short to be an answer; does not move prev_end
        out.append(
            AnswerWindow(
                index=len(out),
                start_seconds=start,
                end_seconds=end,
                word_count=len(run),
                text=" ".join(str(w["text"]).strip() for w in run),
                gap_before_seconds=None if prev_end is None else round(start - prev_end, 3),
                complete=complete,
                words=tuple(run),
            )
        )
        prev_end = end
    return out
