"""Failure and overload must not rewrite history.

Three invariants, each previously unverified:

* An adapter/STT failure marks SUBSEQUENT processing failed and leaves every
  already-finalized segment intact. Earlier valid speech is never erased.
* Dropped audio leaves a GAP on the capture timeline. Later timestamps include the
  dropped duration rather than sliding earlier, and any audio metric whose window
  crosses a gap is marked incomplete instead of reported as a quieter answer.
* Stop, final flush and a backend restart preserve stored results.
"""

from __future__ import annotations

import struct
import threading
import time

import pytest

from interview_integrity.live.analysis import AnalysisScheduler, default_targets
from interview_integrity.live.fake_stt import FakeLiveTranscriber
from interview_integrity.live.pcm import PcmChunk
from interview_integrity.live.processor import LiveProcessor, LiveProcessorConfig
from interview_integrity.live.repository import SessionRepository
from interview_integrity.live.service import LiveService
from interview_integrity.live.session import LiveSession
from interview_integrity.live.stream_worker import LiveStreamWorker
from interview_integrity.transcription.streaming import (
    StreamEvent,
    StreamingTranscriber,
)

RATE = 16000
BYTES_PER_SEC = RATE * 2
ONE_SECOND = b"\x00\x01" * RATE


def pcm(seconds: float) -> PcmChunk:
    n = int(seconds * RATE)
    raw = b"".join(struct.pack("<h", 2500 if (i // 40) % 2 == 0 else -2500) for i in range(n))
    return PcmChunk(sample_rate=RATE, channels=1, samples=raw, duration_ms=seconds * 1000)


def new_session() -> LiveSession:
    return LiveSession.create(consent_confirmed=True, stt_name="fake-live")


class RotatingTranscriber:
    provider = "fake-live"

    def __init__(self) -> None:
        self.calls = 0
        self._sets = [("alpha", "bravo", "charlie"), ("delta", "echo", "foxtrot"),
                      ("golf", "hotel", "india"), ("juliet", "kilo", "lima")]

    def transcribe(self, path):
        words = self._sets[min(self.calls, len(self._sets) - 1)]
        self.calls += 1
        return FakeLiveTranscriber(words=words).transcribe(path)


class FailAfter:
    """Transcribes normally, then fails permanently from call ``n`` onward."""

    provider = "fake-live"

    def __init__(self, n: int) -> None:
        self.n = n
        self.calls = 0
        self._inner = RotatingTranscriber()

    def transcribe(self, path):
        self.calls += 1
        if self.calls >= self.n:
            raise RuntimeError("adapter exploded")
        return self._inner.transcribe(path)


def feed(session, processor, chunks, *, seconds=1.0):
    for i in range(chunks):
        session.accept_chunk(sequence=session.next_expected_sequence, chunk=pcm(seconds),
                             max_session_bytes=64 * 1024 * 1024,
                             client_rel_start_ms=i * seconds * 1000)
        processor.process_after_chunk(session, build=False)


# ------------------------------------------------- failure preserves history

def test_adapter_failure_preserves_already_finalized_transcript():
    session = new_session()
    failing = FailAfter(3)
    processor = LiveProcessor(transcriber_factory=lambda _n: failing)
    feed(session, processor, 24)

    assert session.stt_status == "failed", "later processing must be marked failed"
    assert session.transcript_segments, "earlier valid speech must survive the failure"
    texts = " ".join(s.text for s in session.transcript_segments)
    assert "alpha" in texts, f"the first successful window was erased: {texts!r}"
    starts = [s.start_seconds for s in session.transcript_segments]
    assert starts == sorted(starts)


def test_failure_does_not_invent_transcript_or_a_score():
    session = new_session()
    processor = LiveProcessor(transcriber_factory=lambda _n: FailAfter(1))
    feed(session, processor, 12)
    assert session.stt_status == "failed"
    assert session.transcript_segments == []
    assert session.finalized_text == ""


def test_persisted_history_survives_an_adapter_failure(tmp_path):
    repo = SessionRepository(tmp_path / "live.sqlite3")
    service = LiveService(repo, AnalysisScheduler(repo, default_targets(use_fixtures=False)),
                          retention_days=None)
    session = new_session()
    service.on_started(session)
    processor = LiveProcessor(transcriber_factory=lambda _n: FailAfter(3))

    for i in range(24):
        session.accept_chunk(sequence=session.next_expected_sequence, chunk=pcm(1.0),
                             max_session_bytes=64 * 1024 * 1024, client_rel_start_ms=i * 1000)
        processor.process_after_chunk(session, build=False)
        service.sync(session)

    rows = repo.list_segments(session.session_id)
    assert rows, "stored transcript was erased by the failure"
    assert "alpha" in " ".join(r["text"] for r in rows)
    repo.close()


def test_stream_worker_failure_keeps_segments_already_delivered():
    delivered = []

    class DiesAfterOne(StreamingTranscriber):
        name = "dies"

        def __init__(self):
            self.chunks = 0
            self._on_event = None

        def open(self, *, sample_rate, on_event):
            self._on_event = on_event

        def send_chunk(self, pcm_s16le):
            self.chunks += 1
            if self.chunks == 1:
                self._on_event(StreamEvent(kind="final", text="first real answer",
                                           start=0.0, end=1.0))
                return
            raise RuntimeError("socket died")

        def close(self, *, timeout=5.0):
            pass

    worker = LiveStreamWorker(DiesAfterOne(), sample_rate=RATE,
                              on_segment=lambda *a: delivered.append(a))
    worker.start()
    for _ in range(4):
        worker.submit(ONE_SECOND)
    deadline = time.monotonic() + 3.0
    while not worker.failed and time.monotonic() < deadline:
        time.sleep(0.01)
    worker.finish()

    assert worker.failed is True
    assert [d[1] for d in delivered] == ["first real answer"], (
        "a mid-stream failure must not retract what was already delivered"
    )


# ------------------------------------------------- gaps keep capture-time offsets

def test_discarded_audio_records_a_gap_and_advances_the_timeline():
    session = new_session()
    processor = LiveProcessor(
        config=LiveProcessorConfig(max_buffer_seconds=10.0),
        transcriber_factory=lambda _n: (_ for _ in ()).throw(RuntimeError("no stt")),
    )
    feed(session, processor, 40)

    assert session.audio_gaps, "discarded audio must be recorded as a gap"
    # The anchor plus what is resident must still equal all audio captured, so later
    # timestamps include the gap instead of sliding earlier.
    assert session.buffer_start_seconds + session.buffered_seconds == pytest.approx(
        session.session_audio_seconds, abs=0.05
    )
    total_gap = sum(ge - gs for gs, ge in session.audio_gaps)
    assert total_gap > 0
    assert session.buffer_start_seconds >= total_gap - 0.05


def test_metrics_spanning_a_gap_are_marked_incomplete():
    session = new_session()
    session.record_audio_gap(5.0, 12.0)
    assert session.window_crosses_gap(10.0, 18.0) is True
    assert session.window_crosses_gap(12.0, 18.0) is False
    assert session.window_crosses_gap(0.0, 5.0) is False


def test_feature_summary_is_flagged_when_its_window_spans_a_gap():
    session = new_session()
    processor = LiveProcessor(transcriber_factory=lambda _n: RotatingTranscriber())
    feed(session, processor, 8)
    assert session.audio_feature_summary.get("incomplete") is False

    # Inject a gap overlapping the next window, then force another inference.
    session.record_audio_gap(session.session_audio_seconds - 1.0,
                             session.session_audio_seconds + 3.0)
    feed(session, processor, 8)
    summary = session.audio_feature_summary
    assert summary.get("incomplete") is True
    assert "discarded audio" in summary.get("incomplete_reason", "")
    assert summary.get("audio_gaps")


def test_stream_worker_drop_leaves_a_gap_not_a_shifted_timeline():
    gate = threading.Event()
    segments = []

    class Blocking(StreamingTranscriber):
        name = "blocking"

        def __init__(self):
            self.chunks = 0
            self._on_event = None

        def open(self, *, sample_rate, on_event):
            self._on_event = on_event

        def send_chunk(self, pcm_s16le):
            gate.wait(timeout=5.0)
            self.chunks += 1
            # Adapter timestamps count only the audio IT received.
            self._on_event(StreamEvent(kind="final", text=f"seg{self.chunks}",
                                       start=float(self.chunks - 1), end=float(self.chunks)))

        def close(self, *, timeout=5.0):
            pass

    worker = LiveStreamWorker(Blocking(), sample_rate=RATE,
                              on_segment=lambda *a: segments.append(a),
                              max_queued_seconds=2.0)
    worker.start()
    accepted = [worker.submit(ONE_SECOND) for _ in range(10)]
    assert False in accepted, "queue should have overflowed"

    dropped = worker.stats.dropped_seconds
    assert dropped > 0
    assert worker.gaps, "a drop must be recorded as a capture-time gap"
    gap_total = sum(ge - gs for gs, ge in worker.gaps)
    assert gap_total == pytest.approx(dropped, abs=0.01)

    gate.set()
    worker.finish(timeout=10.0)

    # Every emitted segment must be shifted past the gap, never reported at the
    # adapter's gap-free offsets.
    emitted = [(s[2], s[3]) for s in segments]
    assert emitted, "expected some segments"
    assert all(start >= 0 for start, _ in emitted)
    later = [start for start, _ in emitted if start > 0]
    if later:
        assert max(later) >= dropped - 0.01, (
            f"timestamps after a {dropped}s gap must include it; got {emitted}"
        )
    assert worker.stats.to_dict()["gaps"], "gaps must be reported in the stats payload"


# ------------------------------------------------- stop / restart durability

def test_stop_flush_and_restart_preserve_stored_results(tmp_path):
    db = tmp_path / "live.sqlite3"
    repo = SessionRepository(db)
    service = LiveService(repo, AnalysisScheduler(repo, default_targets(use_fixtures=False)),
                          retention_days=None)
    session = new_session()
    service.on_started(session)
    processor = LiveProcessor(transcriber_factory=lambda _n: RotatingTranscriber())

    for i in range(16):
        session.accept_chunk(sequence=session.next_expected_sequence, chunk=pcm(1.0),
                             max_session_bytes=64 * 1024 * 1024, client_rel_start_ms=i * 1000)
        processor.process_after_chunk(session, build=False)
        service.sync(session)

    processor.process_after_chunk(session, force=True, build=False)  # final flush
    service.finish(session)
    before = [(r["text"], r["start_seconds"], r["end_seconds"]) for r in repo.list_segments(session.session_id)]
    assert before, "nothing was stored"
    repo.close()

    # Simulate a backend restart: brand new repository over the same file.
    reopened = SessionRepository(db)
    restarted = LiveService(reopened, AnalysisScheduler(reopened, default_targets(use_fixtures=False)),
                            retention_days=None)
    restarted.recover_after_restart()

    after = [(r["text"], r["start_seconds"], r["end_seconds"]) for r in reopened.list_segments(session.session_id)]
    assert after == before, "stop + restart changed the stored transcript"
    row = reopened.session_row(session.session_id)
    assert row is not None and row["status"] in ("stopped", "interrupted")
    reopened.close()


def test_restart_marks_an_open_session_interrupted_without_losing_its_transcript(tmp_path):
    db = tmp_path / "live.sqlite3"
    repo = SessionRepository(db)
    service = LiveService(repo, AnalysisScheduler(repo, default_targets(use_fixtures=False)),
                          retention_days=None)
    session = new_session()
    service.on_started(session)
    processor = LiveProcessor(transcriber_factory=lambda _n: RotatingTranscriber())
    for i in range(12):
        session.accept_chunk(sequence=session.next_expected_sequence, chunk=pcm(1.0),
                             max_session_bytes=64 * 1024 * 1024, client_rel_start_ms=i * 1000)
        processor.process_after_chunk(session, build=False)
        service.sync(session)
    stored = [r["text"] for r in repo.list_segments(session.session_id)]
    assert stored
    repo.close()  # crash: never stopped

    reopened = SessionRepository(db)
    restarted = LiveService(reopened, AnalysisScheduler(reopened, default_targets(use_fixtures=False)),
                            retention_days=None)
    restarted.recover_after_restart()

    row = reopened.session_row(session.session_id)
    assert row["status"] == "interrupted"
    assert [r["text"] for r in reopened.list_segments(session.session_id)] == stored
    reopened.close()
