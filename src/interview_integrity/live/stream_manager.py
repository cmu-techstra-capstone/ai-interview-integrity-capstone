"""Per-session streaming-STT workers for the live Meet path.

This is the seam between the capture endpoint and ``LiveStreamWorker``. The endpoint
calls :meth:`LiveStreamManager.submit`, which enqueues and returns; transcription and
persistence happen on the worker thread.

The manager owns the honesty rules that span a session:

* A streaming transcriber that cannot be created (missing optional dependency, no
  API key, external upload not authorized) leaves the session in an explicit
  ``unavailable``/``failed`` state. It never silently falls back to a different
  provider and never yields an empty transcript that reads as a clean interview.
* Segment writes go through ``on_segment`` so partial/final revisions reuse one
  segment id and update the stored row in place.
"""

from __future__ import annotations

import logging
from typing import Any, Callable

from ..transcription.streaming import StreamingTranscriber
from .session import LiveSession
from .stream_worker import LiveStreamWorker

log = logging.getLogger(__name__)

StreamingFactory = Callable[..., StreamingTranscriber]


class LiveStreamManager:
    def __init__(
        self,
        *,
        streaming_name: str,
        factory: StreamingFactory | None = None,
        queue_seconds: float = 20.0,
        on_segment_for: Callable[[LiveSession], Any] | None = None,
    ) -> None:
        self.streaming_name = streaming_name
        self.queue_seconds = queue_seconds
        self._factory = factory
        self._on_segment_for = on_segment_for
        self._workers: dict[str, LiveStreamWorker] = {}

    def _create(self, name: str) -> StreamingTranscriber:
        if self._factory is not None:
            return self._factory(name)
        from ..transcription.streaming_registry import create_streaming_transcriber

        return create_streaming_transcriber(name)

    def worker_for(self, session: LiveSession) -> LiveStreamWorker | None:
        """Return the session's worker, starting it on first use. None if unavailable."""
        existing = self._workers.get(session.session_id)
        if existing is not None:
            return existing

        def on_status(status: str, message: str | None) -> None:
            session.stt_status = status
            session.stt_message = message

        def on_warning(code: str, message: str) -> None:
            if not any(w.get("code") == code for w in session.quality_warnings):
                session.quality_warnings.append(
                    {"id": f"live-{code.replace('_', '-')}", "code": code, "message": message}
                )

        on_segment = (
            self._on_segment_for(session)
            if self._on_segment_for is not None
            else _append_to_session(session)
        )

        try:
            transcriber = self._create(self.streaming_name)
        except Exception as exc:  # noqa: BLE001
            # Missing dependency / missing key / unapproved upload all land here. Be
            # explicit: an unavailable transcriber is not a quiet no-result.
            session.stt_status = "unavailable"
            session.stt_message = (
                f"Streaming STT {self.streaming_name!r} is unavailable: {exc}"
            )
            log.warning("live streaming transcriber unavailable: %s", exc)
            return None

        worker = LiveStreamWorker(
            transcriber,
            sample_rate=session.target_sample_rate,
            on_segment=on_segment,
            on_status=on_status,
            on_warning=on_warning,
            max_queued_seconds=self.queue_seconds,
        )
        if not worker.start():
            return None
        self._workers[session.session_id] = worker
        return worker

    def submit(self, session: LiveSession, pcm: bytes) -> bool:
        worker = self.worker_for(session)
        if worker is None:
            return False
        return worker.submit(pcm)

    def finish(self, session_id: str, *, timeout: float = 10.0) -> dict[str, Any] | None:
        worker = self._workers.pop(session_id, None)
        if worker is None:
            return None
        worker.finish(timeout=timeout)
        return worker.stats.to_dict()

    def stats(self, session_id: str) -> dict[str, Any] | None:
        worker = self._workers.get(session_id)
        return worker.stats.to_dict() if worker is not None else None

    def shutdown(self) -> None:
        for session_id in list(self._workers):
            self.finish(session_id, timeout=2.0)


def _append_to_session(session: LiveSession):
    """Fallback sink: keep the in-memory transcript in revision-correct order."""
    from .session import TranscriptUpdate

    def on_segment(segment_id, text, start, end, is_final, words):
        for index, existing in enumerate(session.transcript_segments):
            if existing.id == segment_id:
                session.transcript_segments[index] = TranscriptUpdate(
                    id=segment_id, text=text, start_seconds=start, end_seconds=end,
                    is_final=is_final, words=words,
                )
                return
        session.transcript_segments.append(
            TranscriptUpdate(id=segment_id, text=text, start_seconds=start,
                             end_seconds=end, is_final=is_final, words=words)
        )

    return on_segment
