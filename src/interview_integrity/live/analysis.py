"""Background analysis of persisted live evidence (never on the capture path).

Contract for every stored/served result (see ``build_results_view``):

``modality``/``target``       what is analysed (e.g. audio / reading_vs_spontaneous_delivery)
``status``                    available | insufficient_evidence | model_unavailable | failed | no_result
``label`` / ``evidence``      model-provided text only; ``label`` is None unless status == available
``model_id`` / ``model_version``
``window_start_seconds`` / ``window_end_seconds``   session time the result covers
``input_revision``            revision of the input it was computed from
``stale``                     True when newer input exists than ``input_revision``
``is_fixture``                True for the clearly-labelled stand-ins below
``raw_score``                 only ever present for status == available; never a default 0

No score formula lives here: scores/labels are passed through from adapters.
"""

from __future__ import annotations

import logging
import threading
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import Any, Protocol

from .repository import SessionRepository
from .research import (
    AudioDeliveryResearchAdapter,
    ResearchModelResult,
    TranscriptAuthorshipResearchAdapter,
)

log = logging.getLogger(__name__)

RESULT_STATUSES = frozenset({"available", "insufficient_evidence", "model_unavailable", "failed"})
MIN_FIXTURE_SPEECH_SECONDS = 3.0
MIN_FIXTURE_WORDS = 20


@dataclass(frozen=True)
class AnalysisInput:
    session_id: str
    audio_revision: int
    text_revision: int
    audio_summary: dict[str, Any] | None
    audio_window: tuple[float, float] | None
    transcript_text: str
    text_window: tuple[float, float] | None


class AnalysisTarget(Protocol):
    modality: str  # "audio" | "text" — drives grouping in the UI, nothing provider-specific
    research_target: str

    def has_input(self, data: AnalysisInput) -> bool: ...
    def window(self, data: AnalysisInput) -> tuple[float, float] | None: ...
    def revision(self, data: AnalysisInput) -> int: ...
    def run(self, data: AnalysisInput) -> Any: ...


class AudioTarget:
    modality = "audio"

    def __init__(self, adapter: Any) -> None:
        self.adapter = adapter
        self.research_target = adapter.research_target

    def has_input(self, data: AnalysisInput) -> bool:
        return data.audio_summary is not None

    def window(self, data: AnalysisInput) -> tuple[float, float] | None:
        return data.audio_window

    def revision(self, data: AnalysisInput) -> int:
        return data.audio_revision

    def run(self, data: AnalysisInput) -> Any:
        summary = data.audio_summary or {}
        return self.adapter.infer(
            speech_seconds=float(summary.get("speech_seconds") or 0.0), feature_summary=summary or None
        )


class TextTarget:
    modality = "text"

    def __init__(self, adapter: Any) -> None:
        self.adapter = adapter
        self.research_target = adapter.research_target

    def has_input(self, data: AnalysisInput) -> bool:
        return bool(data.transcript_text.strip())

    def window(self, data: AnalysisInput) -> tuple[float, float] | None:
        return data.text_window

    def revision(self, data: AnalysisInput) -> int:
        return data.text_revision

    def run(self, data: AnalysisInput) -> Any:
        return self.adapter.infer(transcript_text=data.transcript_text)


# ---------------------------------------------------------------- fixtures (labelled)


@dataclass(frozen=True)
class FixtureResult(ResearchModelResult):
    model_version: str | None = "fixture-0"
    is_fixture: bool = True


_FIXTURE_NOTICE = "FIXTURE OUTPUT - fixed stand-in, not produced by a real model. Do not interpret."


class FixtureAudioAdapter:
    """Stand-in used only when real audio models are unavailable (opt-in)."""

    model_id = "fixture-audio"
    research_target = "reading_vs_spontaneous_delivery"
    model_version = "fixture-0"

    def infer(self, *, speech_seconds: float, feature_summary: dict[str, Any] | None = None) -> FixtureResult:
        del feature_summary
        if speech_seconds < MIN_FIXTURE_SPEECH_SECONDS:
            return FixtureResult(
                self.model_id, self.research_target, "insufficient_evidence", None,
                f"{_FIXTURE_NOTICE} Needs a longer speech window.",
            )
        return FixtureResult(
            self.model_id, self.research_target, "available", "fixture-label-audio",
            f"{_FIXTURE_NOTICE} Window had {speech_seconds:.1f}s of speech.",
        )


class FixtureTextAdapter:
    model_id = "fixture-text"
    research_target = "ai_vs_human_written_text"
    model_version = "fixture-0"

    def infer(self, *, transcript_text: str) -> FixtureResult:
        n = len([w for w in transcript_text.split() if w])
        if n < MIN_FIXTURE_WORDS:
            return FixtureResult(
                self.model_id, self.research_target, "insufficient_evidence", None,
                f"{_FIXTURE_NOTICE} Needs more transcript text.",
            )
        return FixtureResult(
            self.model_id, self.research_target, "available", "fixture-label-text",
            f"{_FIXTURE_NOTICE} Transcript had {n} words.",
        )


def default_targets(*, use_fixtures: bool = False) -> list[AnalysisTarget]:
    if use_fixtures:
        return [AudioTarget(FixtureAudioAdapter()), TextTarget(FixtureTextAdapter())]
    return [AudioTarget(AudioDeliveryResearchAdapter()), TextTarget(TranscriptAuthorshipResearchAdapter())]


# ---------------------------------------------------------------- result building


def _normalise(target: AnalysisTarget, raw: Any, data: AnalysisInput) -> dict[str, Any]:
    status = getattr(raw, "status", "failed")
    if status not in RESULT_STATUSES:
        status = "failed"
    win = target.window(data)
    available = status == "available"
    return {
        "modality": target.modality,
        "target": getattr(raw, "research_target", None) or target.research_target,
        "status": status,
        "label": getattr(raw, "label", None) if available else None,
        "evidence": getattr(raw, "evidence", "") or "",
        "model_id": getattr(raw, "model_id", "unknown"),
        "model_version": getattr(raw, "model_version", None),
        "window_start_seconds": win[0] if win else None,
        "window_end_seconds": win[1] if win else None,
        "input_revision": target.revision(data),
        "is_fixture": bool(getattr(raw, "is_fixture", False)),
        # Provenance must survive persistence: without it the dashboard cannot tell a
        # fixture result from a real trained-artifact prediction.
        "used_real_artifact": bool(getattr(raw, "used_real_artifact", False)) and available,
        "score_type": getattr(raw, "score_type", None) if available else None,
        # Pass through only for real "available" results; missing is None, never 0.
        "raw_score": getattr(raw, "raw_score", None) if available else None,
    }


def _failed(target: AnalysisTarget, data: AnalysisInput, message: str) -> dict[str, Any]:
    win = target.window(data)
    return {
        "modality": target.modality,
        "target": target.research_target,
        "status": "failed",
        "label": None,
        "evidence": message,
        "model_id": getattr(getattr(target, "adapter", None), "model_id", "unknown"),
        "model_version": None,
        "window_start_seconds": win[0] if win else None,
        "window_end_seconds": win[1] if win else None,
        "input_revision": target.revision(data),
        "is_fixture": False,
        "used_real_artifact": False,
        "score_type": None,
        "raw_score": None,
    }


def load_input(repo: SessionRepository, session_id: str) -> AnalysisInput | None:
    row = repo.session_row(session_id)
    if row is None:
        return None
    finals = [s for s in repo.list_segments(session_id) if s["is_final"]]
    audio_ev = [e for e in repo.list_evidence(session_id) if e["kind"] == "audio_window"]
    summary = audio_ev[-1]["payload"] if audio_ev else None
    audio_window = (
        (audio_ev[-1]["window_start_seconds"], audio_ev[-1]["window_end_seconds"]) if audio_ev else None
    )
    text_window = (finals[0]["start_seconds"], finals[-1]["end_seconds"]) if finals else None
    return AnalysisInput(
        session_id=session_id,
        audio_revision=row["audio_revision"],
        text_revision=row["text_revision"],
        audio_summary=summary,
        audio_window=audio_window,
        transcript_text=" ".join(s["text"] for s in finals),
        text_window=text_window,
    )


def run_analysis(repo: SessionRepository, targets: list[AnalysisTarget], session_id: str) -> int:
    """Compute and append results for every target whose input changed. Returns rows written."""
    written = 0
    data = load_input(repo, session_id)
    if data is None:
        return 0
    latest = {(r["modality"], r["target"]): r for r in repo.latest_results(session_id)}
    for target in targets:
        if not target.has_input(data):
            continue  # missing input stays "no_result"; it is never turned into a score
        prev = latest.get((target.modality, target.research_target))
        if prev is not None and prev["input_revision"] >= target.revision(data):
            continue
        try:
            result = _normalise(target, target.run(data), data)
        except Exception as exc:  # noqa: BLE001 - analysis failures must stay isolated
            log.exception("live analysis target failed")
            result = _failed(target, data, f"Analysis failed ({type(exc).__name__}).")
        try:
            repo.add_result(session_id, result)
            written += 1
        except Exception:  # noqa: BLE001 - session deleted mid-run
            log.warning("could not store analysis result (session removed?)")
            break
    return written


class AnalysisScheduler:
    """Runs analysis off the request/capture path; coalesces bursts per session."""

    def __init__(
        self,
        repo: SessionRepository,
        targets: list[AnalysisTarget],
        *,
        synchronous: bool = False,
    ) -> None:
        self.repo = repo
        self.targets = targets
        self._synchronous = synchronous
        self._pool = None if synchronous else ThreadPoolExecutor(max_workers=1, thread_name_prefix="iic-analysis")
        self._lock = threading.Lock()
        self._running: set[str] = set()
        self._dirty: set[str] = set()
        self._idle = threading.Condition(self._lock)

    def submit(self, session_id: str) -> None:
        if self._synchronous:
            run_analysis(self.repo, self.targets, session_id)
            return
        with self._lock:
            if session_id in self._running:
                self._dirty.add(session_id)
                return
            self._running.add(session_id)
        assert self._pool is not None
        self._pool.submit(self._loop, session_id)

    def _loop(self, session_id: str) -> None:
        try:
            while True:
                try:
                    run_analysis(self.repo, self.targets, session_id)
                except Exception:  # noqa: BLE001
                    log.exception("analysis loop failed")
                with self._lock:
                    if session_id in self._dirty:
                        self._dirty.discard(session_id)
                        continue
                    self._running.discard(session_id)
                    self._idle.notify_all()
                    return
        except BaseException:
            with self._lock:
                self._running.discard(session_id)
                self._idle.notify_all()
            raise

    def is_busy(self, session_id: str) -> bool:
        with self._lock:
            return session_id in self._running

    def wait_idle(self, timeout: float = 5.0) -> bool:
        with self._idle:
            return self._idle.wait_for(lambda: not self._running, timeout=timeout)

    def shutdown(self) -> None:
        if self._pool is not None:
            self._pool.shutdown(wait=True, cancel_futures=True)


def build_results_view(
    repo: SessionRepository,
    targets: list[AnalysisTarget],
    session_id: str,
    *,
    refreshing: bool = False,
) -> list[dict[str, Any]]:
    """One entry per registered target, current-vs-stale explicit, missing never scored."""
    row = repo.session_row(session_id)
    if row is None:
        return []
    revisions = {"audio": row["audio_revision"], "text": row["text_revision"]}
    latest = {(r["modality"], r["target"]): r for r in repo.latest_results(session_id)}
    out: list[dict[str, Any]] = []
    for t in targets:
        r = latest.get((t.modality, t.research_target))
        if r is None:
            out.append(
                {
                    "modality": t.modality,
                    "target": t.research_target,
                    "status": "no_result",
                    "label": None,
                    "evidence": "No input has been analysed for this target yet.",
                    "model_id": None,
                    "model_version": None,
                    "window_start_seconds": None,
                    "window_end_seconds": None,
                    "input_revision": None,
                    "is_fixture": False,
                    "raw_score": None,
                    "stale": False,
                    "refreshing": refreshing,
                }
            )
            continue
        current = revisions.get(t.modality, 0)
        r = dict(r)
        r["stale"] = r["input_revision"] < current
        r["refreshing"] = refreshing and r["stale"]
        out.append(r)
    return out

