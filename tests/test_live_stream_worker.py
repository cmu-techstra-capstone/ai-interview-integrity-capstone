"""Tests for running streaming STT off the live capture request path."""

from __future__ import annotations

import threading
import time

import pytest

from interview_integrity.live.repository import SessionRepository
from interview_integrity.live.session import UNKNOWN_SPEAKER
from interview_integrity.live.stream_worker import LiveStreamWorker
from interview_integrity.transcription.streaming import (
    StreamEvent,
    StreamingTranscriber,
    StreamingTranscriptionError,
    StreamWord,
)

RATE = 16000
ONE_SECOND = b"\x00\x01" * RATE


class ScriptedTranscriber(StreamingTranscriber):
    """Emits a scripted partial/final pair every ``every`` chunks."""

    name = "scripted"

    def __init__(self, *, every: int = 2, send_delay: float = 0.0):
        self.every = every
        self.send_delay = send_delay
        self.chunks = 0
        self.closed = False
        self._on_event = None

    def open(self, *, sample_rate, on_event):
        self._on_event = on_event
        on_event(StreamEvent(kind="ready"))

    def send_chunk(self, pcm_s16le):
        if self.send_delay:
            time.sleep(self.send_delay)
        self.chunks += 1
        if self.chunks % self.every == 0:
            n = self.chunks // self.every
            self._on_event(StreamEvent(kind="partial", text=f"utterance {n} par",
                                       start=float(self.chunks - self.every), end=float(self.chunks)))
            self._on_event(StreamEvent(
                kind="final", text=f"utterance {n} final",
                start=float(self.chunks - self.every), end=float(self.chunks),
                words=(StreamWord(f"utterance", float(self.chunks - self.every), float(self.chunks - 1)),
                       StreamWord(f"{n}", float(self.chunks - 1), float(self.chunks))),
            ))

    def close(self, *, timeout=5.0):
        self.closed = True


def collect(segments):
    def on_segment(segment_id, text, start, end, is_final, words):
        segments.append({"id": segment_id, "text": text, "start": start,
                         "end": end, "is_final": is_final, "words": words})
    return on_segment


def drain(worker, *, timeout=5.0):
    deadline = time.monotonic() + timeout
    while worker.queue_depth() > 0 and time.monotonic() < deadline:
        time.sleep(0.01)
    time.sleep(0.05)


# --------------------------------------------------------------- off the request path

def test_submit_does_not_block_on_slow_inference():
    """The capture endpoint must return immediately even when STT is slow."""
    segments = []
    slow = ScriptedTranscriber(every=2, send_delay=0.20)  # 200 ms per chunk
    worker = LiveStreamWorker(slow, sample_rate=RATE, on_segment=collect(segments))
    assert worker.start() is True

    started = time.monotonic()
    for _ in range(10):
        worker.submit(ONE_SECOND)
    elapsed = time.monotonic() - started

    # 10 chunks x 200 ms = 2 s of work. Enqueueing must cost almost nothing.
    assert elapsed < 0.25, f"submit() blocked for {elapsed:.3f}s — inference is on the request path"
    assert slow.chunks < 10, "work should still be in flight, not completed synchronously"
    worker.finish(timeout=10.0)


def test_inference_runs_on_a_separate_thread():
    seen_threads = set()
    this_thread = threading.get_ident()

    class ThreadRecording(ScriptedTranscriber):
        def send_chunk(self, pcm_s16le):
            seen_threads.add(threading.get_ident())
            super().send_chunk(pcm_s16le)

    worker = LiveStreamWorker(ThreadRecording(), sample_rate=RATE, on_segment=collect([]))
    worker.start()
    for _ in range(4):
        worker.submit(ONE_SECOND)
    drain(worker)
    worker.finish()
    assert seen_threads and this_thread not in seen_threads


# --------------------------------------------------------------- bounded / overload

def test_queue_is_bounded_and_drops_are_reported_not_silent():
    segments = []
    # Block the pump so the queue must fill.
    gate = threading.Event()

    class Blocking(ScriptedTranscriber):
        def send_chunk(self, pcm_s16le):
            gate.wait(timeout=5.0)
            super().send_chunk(pcm_s16le)

    warnings = []
    worker = LiveStreamWorker(
        Blocking(), sample_rate=RATE, on_segment=collect(segments),
        on_warning=lambda code, message: warnings.append((code, message)),
        max_queued_seconds=3.0,
    )
    worker.start()
    accepted = [worker.submit(ONE_SECOND) for _ in range(20)]

    assert False in accepted, "a bounded queue must eventually refuse"
    assert worker.queue_depth() <= 4
    assert worker.stats.dropped_chunks > 0
    assert worker.stats.dropped_seconds > 0
    assert any(code == "audio_dropped" for code, _ in warnings)
    message = next(m for c, m in warnings if c == "audio_dropped")
    assert "discarded" in message.lower()
    assert "not represented" in message.lower(), "a gap must not read as silence"

    gate.set()
    worker.finish(timeout=10.0)


def test_dropped_audio_is_counted_in_stats_payload():
    worker = LiveStreamWorker(ScriptedTranscriber(), sample_rate=RATE,
                              on_segment=collect([]), max_queued_seconds=2.0)
    worker.start()
    for _ in range(4):
        worker.submit(ONE_SECOND)
    drain(worker)
    worker.finish()
    payload = worker.stats.to_dict()
    assert payload["submitted_chunks"] == 4
    assert payload["forwarded_chunks"] + payload["dropped_chunks"] == 4


# --------------------------------------------------------------- revisions

def test_partial_then_final_share_one_segment_id():
    segments = []
    worker = LiveStreamWorker(ScriptedTranscriber(every=2), sample_rate=RATE,
                              on_segment=collect(segments))
    worker.start()
    for _ in range(2):
        worker.submit(ONE_SECOND)
    drain(worker)
    worker.finish()

    assert len(segments) == 2
    partial, final = segments
    assert partial["is_final"] is False and final["is_final"] is True
    assert partial["id"] == final["id"], "a revision must not get a new id"


def test_successive_utterances_get_distinct_ids():
    segments = []
    worker = LiveStreamWorker(ScriptedTranscriber(every=2), sample_rate=RATE,
                              on_segment=collect(segments))
    worker.start()
    for _ in range(6):
        worker.submit(ONE_SECOND)
    drain(worker)
    worker.finish()

    finals = [s for s in segments if s["is_final"]]
    assert len(finals) == 3
    assert len({s["id"] for s in finals}) == 3


def test_revision_through_the_repository_updates_in_place_and_keeps_order():
    """The whole point of sharing an id: no duplicate rows, no reordering."""
    repo = SessionRepository()
    repo.create_session(session_id="s1", stt_name="scripted", sample_rate=RATE)

    def on_segment(segment_id, text, start, end, is_final, words):
        repo.upsert_segment("s1", segment_id=segment_id, text=text, start_seconds=start,
                            end_seconds=end, is_final=is_final, words=words)

    worker = LiveStreamWorker(ScriptedTranscriber(every=2), sample_rate=RATE, on_segment=on_segment)
    worker.start()
    for _ in range(6):
        worker.submit(ONE_SECOND)
    drain(worker)
    worker.finish()

    rows = repo.list_segments("s1")
    assert len(rows) == 3, f"expected one row per utterance, got {[r['text'] for r in rows]}"
    assert [r["text"] for r in rows] == [
        "utterance 1 final", "utterance 2 final", "utterance 3 final",
    ], "finals must replace their partials in place, in order"
    assert all(r["is_final"] for r in rows)
    assert all(r["speaker"] == UNKNOWN_SPEAKER for r in rows)
    repo.close()


def test_final_flush_on_finish_is_delivered():
    """Trailing finals emitted during close must still reach the callback."""
    segments = []

    class FlushOnClose(ScriptedTranscriber):
        def close(self, *, timeout=5.0):
            self._on_event(StreamEvent(kind="final", text="trailing words", start=9.0, end=10.0))
            super().close(timeout=timeout)

    worker = LiveStreamWorker(FlushOnClose(every=99), sample_rate=RATE, on_segment=collect(segments))
    worker.start()
    worker.submit(ONE_SECOND)
    worker.finish(timeout=5.0)

    assert any(s["text"] == "trailing words" and s["is_final"] for s in segments)


# --------------------------------------------------------------- failure honesty

def test_failure_to_open_is_explicit_and_not_an_empty_transcript():
    class WontOpen(ScriptedTranscriber):
        def open(self, *, sample_rate, on_event):
            raise StreamingTranscriptionError("no credentials")

    statuses = []
    segments = []
    worker = LiveStreamWorker(WontOpen(), sample_rate=RATE, on_segment=collect(segments),
                              on_status=lambda s, m: statuses.append((s, m)))
    assert worker.start() is False
    assert worker.failed is True
    assert statuses and statuses[-1][0] == "failed"
    assert worker.submit(ONE_SECOND) is False, "a failed worker must not pretend to accept audio"
    assert segments == []
    assert worker.stats.errors


def test_mid_stream_failure_sets_an_error_status():
    class DiesMidStream(ScriptedTranscriber):
        def send_chunk(self, pcm_s16le):
            self.chunks += 1
            if self.chunks == 2:
                raise RuntimeError("socket closed")

    statuses = []
    worker = LiveStreamWorker(DiesMidStream(), sample_rate=RATE, on_segment=collect([]),
                              on_status=lambda s, m: statuses.append((s, m)))
    worker.start()
    for _ in range(3):
        worker.submit(ONE_SECOND)
    deadline = time.monotonic() + 3.0
    while not worker.failed and time.monotonic() < deadline:
        time.sleep(0.01)

    assert worker.failed is True
    assert any(s == "failed" for s, _ in statuses)
    assert worker.stats.errors
    worker.finish()


def test_error_event_from_the_adapter_is_surfaced():
    class ErrorEvent(ScriptedTranscriber):
        def send_chunk(self, pcm_s16le):
            self._on_event(StreamEvent(kind="error", text="provider rejected the stream"))

    statuses = []
    worker = LiveStreamWorker(ErrorEvent(), sample_rate=RATE, on_segment=collect([]),
                              on_status=lambda s, m: statuses.append((s, m)))
    worker.start()
    worker.submit(ONE_SECOND)
    drain(worker)
    assert worker.failed is True
    assert ("failed", "provider rejected the stream") in statuses
    worker.finish()


def test_finish_is_idempotent_and_closes_the_transcriber():
    transcriber = ScriptedTranscriber()
    worker = LiveStreamWorker(transcriber, sample_rate=RATE, on_segment=collect([]))
    worker.start()
    worker.submit(ONE_SECOND)
    worker.finish()
    worker.finish()
    assert transcriber.closed is True


def test_empty_events_are_ignored():
    segments = []

    class Noise(ScriptedTranscriber):
        def send_chunk(self, pcm_s16le):
            self._on_event(StreamEvent(kind="partial", text="   "))
            self._on_event(StreamEvent(kind="speech_started"))
            self._on_event(StreamEvent(kind="unknown_kind", text="ignore me"))

    worker = LiveStreamWorker(Noise(), sample_rate=RATE, on_segment=collect(segments))
    worker.start()
    worker.submit(ONE_SECOND)
    drain(worker)
    worker.finish()
    assert segments == []
