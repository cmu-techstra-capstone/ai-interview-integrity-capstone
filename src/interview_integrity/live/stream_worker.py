"""Run a StreamingTranscriber for one live session, off the capture request path.

The chunk endpoint must never wait on transcription. ``submit()`` only enqueues and
returns; a single background thread owns the transcriber and feeds it in order.

Design constraints this module exists to satisfy:

* Bounded memory. The queue holds at most ``max_queued_seconds`` of audio. When it
  is full we DROP the newest chunk and record it, because silently keeping audio we
  cannot process is how a backlog turns into unbounded RAM.
* Dropped audio is never silence. Every drop raises a ``audio_dropped`` quality
  warning so a gap in the transcript can never be read as "the candidate said
  nothing".
* Revisions keep their identity. One utterance keeps ONE segment id across its
  partials and its final, so a revision updates that segment in place instead of
  appending a duplicate (see repository.upsert_segment / the ``ordinal`` column).
* Failure is explicit. A transcriber that cannot open, or that dies mid-stream,
  leaves an error status and message; it never degrades into an empty transcript
  that looks like a clean interview.
"""

from __future__ import annotations

import logging
import queue
import threading
from dataclasses import dataclass, field
from typing import Any, Callable

from ..transcription.streaming import (
    StreamEvent,
    StreamingTranscriber,
    StreamingTranscriptionError,
)

log = logging.getLogger(__name__)

# (segment_id, text, start, end, is_final, words)
OnSegment = Callable[[str, str, float, float, bool, list[dict[str, Any]]], None]
OnStatus = Callable[[str, str | None], None]
OnWarning = Callable[[str, str], None]


@dataclass
class StreamWorkerStats:
    submitted_chunks: int = 0
    submitted_bytes: int = 0
    forwarded_chunks: int = 0
    dropped_chunks: int = 0
    dropped_seconds: float = 0.0
    gaps: list[tuple[float, float]] = field(default_factory=list)
    partial_events: int = 0
    final_events: int = 0
    errors: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "submitted_chunks": self.submitted_chunks,
            "forwarded_chunks": self.forwarded_chunks,
            "dropped_chunks": self.dropped_chunks,
            "dropped_seconds": round(self.dropped_seconds, 3),
            "gaps": [list(g) for g in self.gaps],
            "partial_events": self.partial_events,
            "final_events": self.final_events,
            "errors": list(self.errors),
        }


class LiveStreamWorker:
    """Owns one streaming STT session on a background thread."""

    def __init__(
        self,
        transcriber: StreamingTranscriber,
        *,
        sample_rate: int = 16000,
        on_segment: OnSegment,
        on_status: OnStatus | None = None,
        on_warning: OnWarning | None = None,
        max_queued_seconds: float = 20.0,
        segment_id_prefix: str = "live",
    ) -> None:
        self._transcriber = transcriber
        self._sample_rate = sample_rate
        self._bytes_per_second = sample_rate * 2
        self._on_segment = on_segment
        self._on_status = on_status
        self._on_warning = on_warning
        self._segment_id_prefix = segment_id_prefix

        # Queue depth in CHUNKS, derived from a seconds budget so the bound is
        # expressed in the unit that matters for memory.
        approx_chunk_seconds = 1.0
        self._queue: queue.Queue[bytes | None] = queue.Queue(
            maxsize=max(1, int(max_queued_seconds / approx_chunk_seconds))
        )
        self.max_queued_seconds = max_queued_seconds

        self._thread: threading.Thread | None = None
        self._lock = threading.RLock()
        self._opened = False
        self._closed = False
        self._failed = False
        # Absolute position (seconds) of audio handed to the transcriber, used only
        # when an adapter reports an event without timestamps.
        self._forwarded_seconds = 0.0
        # Seconds of audio dropped before reaching the transcriber. Added to the
        # timeline base so a drop leaves a GAP rather than pulling later speech
        # earlier by the dropped duration.
        self._dropped_seconds = 0.0
        self._gaps: list[tuple[float, float]] = []
        self._utterance_index = 0
        self._current_segment_id: str | None = None
        self.stats = StreamWorkerStats()

    # ----------------------------------------------------------------- lifecycle

    @property
    def is_running(self) -> bool:
        return self._thread is not None and self._thread.is_alive()

    @property
    def failed(self) -> bool:
        return self._failed

    def start(self) -> bool:
        """Open the transcriber and start the pump. False if it could not open."""
        with self._lock:
            if self._thread is not None:
                return not self._failed
            try:
                self._transcriber.open(sample_rate=self._sample_rate, on_event=self._handle_event)
            except (StreamingTranscriptionError, Exception) as exc:  # noqa: BLE001
                self._failed = True
                message = f"Streaming STT could not start: {type(exc).__name__}"
                self.stats.errors.append(message)
                self._status("failed", message)
                log.exception("live streaming open failed")
                return False
            self._opened = True
            self._thread = threading.Thread(
                target=self._pump, name="live-stream-worker", daemon=True
            )
            self._thread.start()
            self._status("ready", f"Streaming STT ready ({getattr(self._transcriber, 'name', '?')})")
            return True

    def submit(self, pcm: bytes) -> bool:
        """Enqueue one chunk. Never blocks. False means the chunk was dropped."""
        if not pcm:
            return True
        self.stats.submitted_chunks += 1
        self.stats.submitted_bytes += len(pcm)
        if self._failed or self._closed or not self._opened:
            return False
        try:
            self._queue.put_nowait(pcm)
            return True
        except queue.Full:
            seconds = len(pcm) / float(self._bytes_per_second)
            gap_start = self._timeline_seconds()
            self.stats.dropped_chunks += 1
            self.stats.dropped_seconds += seconds
            self._dropped_seconds += seconds
            self._gaps.append((round(gap_start, 3), round(gap_start + seconds, 3)))
            self.stats.gaps = list(self._gaps)
            self._warn(
                "audio_dropped",
                "Transcription fell behind capture; some audio was discarded and is "
                "not represented in the transcript.",
            )
            return False

    def finish(self, *, timeout: float = 10.0) -> None:
        """Drain the queue, flush trailing finals, and stop. Idempotent."""
        with self._lock:
            if self._closed:
                return
            self._closed = True
        self._queue.put(None)  # sentinel; unbounded put is fine, it is one item
        thread = self._thread
        if thread is not None:
            thread.join(timeout=timeout)
        try:
            self._transcriber.close(timeout=max(1.0, timeout))
        except Exception:  # noqa: BLE001
            log.exception("live streaming close failed")

    def queue_depth(self) -> int:
        return self._queue.qsize()

    def _timeline_seconds(self) -> float:
        """Capture-time position: everything forwarded plus everything dropped."""
        return self._forwarded_seconds + self._dropped_seconds

    @property
    def gaps(self) -> list[tuple[float, float]]:
        """Capture-time spans that never reached the transcriber."""
        return list(self._gaps)

    def crosses_gap(self, start_seconds: float, end_seconds: float) -> bool:
        return any(gs < end_seconds and ge > start_seconds for gs, ge in self._gaps)

    # ------------------------------------------------------------------ internals

    def _pump(self) -> None:
        while True:
            item = self._queue.get()
            if item is None:
                return
            try:
                self._transcriber.send_chunk(item)
                self.stats.forwarded_chunks += 1
                self._forwarded_seconds += len(item) / float(self._bytes_per_second)
            except Exception as exc:  # noqa: BLE001
                self._failed = True
                message = f"Streaming STT failed mid-session: {type(exc).__name__}"
                self.stats.errors.append(message)
                self._status("failed", message)
                log.exception("live streaming send failed")
                return

    def _handle_event(self, event: StreamEvent) -> None:
        """Called from the adapter's thread. Must not raise back into the adapter."""
        try:
            kind = event.kind
            if kind == "error":
                self._failed = True
                message = event.text or "Streaming STT reported an error"
                self.stats.errors.append(message)
                self._status("failed", message)
                return
            if kind in ("ready", "speech_started"):
                return
            if kind not in ("partial", "final"):
                return

            text = (event.text or "").strip()
            if not text:
                return

            is_final = kind == "final"
            if is_final:
                self.stats.final_events += 1
            else:
                self.stats.partial_events += 1

            # One id per utterance: partials and the final share it, so a revision
            # updates that row rather than appending a near-duplicate.
            if self._current_segment_id is None:
                self._utterance_index += 1
                self._current_segment_id = (
                    f"{self._segment_id_prefix}-u{self._utterance_index:04d}"
                )
            segment_id = self._current_segment_id

            # Adapter timestamps are relative to stream start, and we feed every
            # captured chunk in order, so stream time IS session time. When an
            # adapter omits them we fall back to how much audio we have forwarded,
            # which is the best honest estimate available.
            # Adapter timestamps are relative to the audio IT received, which excludes
            # anything we dropped, so shift them by the dropped total to get capture time.
            offset = self._dropped_seconds
            base = self._timeline_seconds()
            start = (float(event.start) + offset) if event.start is not None else max(0.0, base)
            end = (float(event.end) + offset) if event.end is not None else max(start, base)
            if end < start:
                start, end = end, start

            words = [
                {"text": w.text, "start": w.start, "end": w.end}
                for w in event.words
                if w.text
            ]
            self._on_segment(segment_id, text, float(start), float(end), is_final, words)

            if is_final:
                # Next event belongs to a new utterance.
                self._current_segment_id = None
        except Exception:  # noqa: BLE001
            log.exception("live streaming event handling failed")

    def _status(self, status: str, message: str | None) -> None:
        if self._on_status is not None:
            try:
                self._on_status(status, message)
            except Exception:  # noqa: BLE001
                log.exception("stream worker status callback failed")

    def _warn(self, code: str, message: str) -> None:
        if self._on_warning is not None:
            try:
                self._on_warning(code, message)
            except Exception:  # noqa: BLE001
                log.exception("stream worker warning callback failed")
