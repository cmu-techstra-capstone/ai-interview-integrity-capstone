"""Regressions for the live session timeline, buffer bounds and persisted order.

Each test here corresponds to a defect that the previous suite did not catch:

* STT windows were anchored to the *buffer* length, not elapsed session audio, so
  after the first buffer trim every segment claimed to start at t=0.
* Persisted segments were ordered by ``start_s`` with a random-uuid tiebreaker, so
  with tied timestamps the served transcript came back shuffled.
* A failing transcriber returned before trimming, so the PCM buffer grew without bound.
* The memory limit was checked against a lifetime byte counter, ending healthy
  sessions after ~4 minutes.
* Segments asserted ``speaker="Candidate"`` with no diarization behind it.
"""

from __future__ import annotations

import struct

import pytest

from interview_integrity.live.fake_stt import FakeLiveTranscriber
from interview_integrity.live.pcm import PcmChunk
from interview_integrity.live.processor import (
    LiveProcessor,
    LiveProcessorConfig,
    _drop_already_transcribed,
)
from interview_integrity.live.repository import SessionRepository
from interview_integrity.live.session import UNKNOWN_SPEAKER, LiveSession, LiveSessionError
from interview_integrity.transcription.adapters.base import ModelNotAvailable

# Segment ids as the processor really mints them: random, so lexicographic order
# carries no information. Deliberately NOT sorted, so a test that relies on
# insertion order cannot pass by accident if ordering falls back to segment_id.
SHUFFLED_IDS = [
    "live-f3a91c04be", "live-0b7d22e5aa", "live-9c1e04d7f2", "live-41aa8e0b63",
    "live-e70c5a1d98", "live-2d6b93f0c1", "live-bb04e7a259", "live-57f1c8d3e0",
    "live-a2e06b4f17", "live-18d7fa9c35", "live-cc3b50e8d4", "live-6e9a21c70b",
]
assert SHUFFLED_IDS != sorted(SHUFFLED_IDS), "fixture ids must not be pre-sorted"

RATE = 16000
BYTES_PER_SEC = RATE * 2


def pcm(seconds: float, rate: int = RATE) -> PcmChunk:
    """Audible square wave so the energy VAD sees speech, not silence."""
    n = int(seconds * rate)
    raw = b"".join(struct.pack("<h", 2500 if (i // 40) % 2 == 0 else -2500) for i in range(n))
    return PcmChunk(sample_rate=rate, channels=1, samples=raw, duration_ms=seconds * 1000)


def _w(text: str, start: float, end: float) -> dict:
    return {"text": text, "start": start, "end": end}


def new_session(**kw) -> LiveSession:
    return LiveSession.create(consent_confirmed=True, stt_name="fake-live", **kw)


def feed(session: LiveSession, processor: LiveProcessor, chunks: int, *, seconds: float = 1.0,
         max_session_bytes: int = 64 * 1024 * 1024, max_session_seconds: float | None = None) -> None:
    for i in range(chunks):
        session.accept_chunk(
            sequence=session.next_expected_sequence,
            chunk=pcm(seconds),
            max_session_bytes=max_session_bytes,
            client_rel_start_ms=i * seconds * 1000,
            max_session_seconds=max_session_seconds,
        )
        processor.process_after_chunk(session, build=False)


class RotatingTranscriber:
    """Distinct words per window so dedupe cannot mask a timestamp error."""

    provider = "fake-live"

    def __init__(self) -> None:
        self.calls = 0
        self._sets = [
            ("alpha", "bravo", "charlie", "delta"),
            ("echo", "foxtrot", "golf", "hotel"),
            ("india", "juliet", "kilo", "lima"),
            ("mike", "november", "oscar", "papa"),
            ("quebec", "romeo", "sierra", "tango"),
        ]

    def transcribe(self, path):
        words = self._sets[min(self.calls, len(self._sets) - 1)]
        self.calls += 1
        return FakeLiveTranscriber(words=words).transcribe(path)


# --------------------------------------------------------------- timeline anchor

def test_windows_stay_anchored_to_elapsed_session_audio_across_many_windows():
    session = new_session()
    processor = LiveProcessor(transcriber_factory=lambda _n: RotatingTranscriber())
    feed(session, processor, 20)

    segments = session.transcript_segments
    assert len(segments) >= 4, "expected several inference windows"

    starts = [s.start_seconds for s in segments]
    assert starts == sorted(starts), f"segment starts must be non-decreasing, got {starts}"
    assert sum(1 for s in starts if s == 0.0) <= 1, (
        f"only the first window may start at 0; got {starts} — buffer-local regression"
    )
    # Every window must end no later than the audio actually captured.
    assert all(s.end_seconds <= session.session_audio_seconds + 1e-6 for s in segments)
    # The final window must reach the end of captured audio.
    assert segments[-1].end_seconds == pytest.approx(session.session_audio_seconds, abs=0.05)


def test_buffer_trim_advances_the_absolute_anchor():
    session = new_session()
    before = session.buffer_start_seconds
    session.accept_chunk(sequence=1, chunk=pcm(4.0), max_session_bytes=10**9, client_rel_start_ms=0)
    discarded = session.trim_buffer_tail(2 * BYTES_PER_SEC, bytes_per_second=BYTES_PER_SEC)

    assert discarded == pytest.approx(2.0)
    assert session.buffer_start_seconds == pytest.approx(before + 2.0)
    assert session.buffered_seconds == pytest.approx(2.0)
    # Anchor + resident buffer must still equal all audio ever accepted.
    assert session.buffer_start_seconds + session.buffered_seconds == pytest.approx(
        session.session_audio_seconds
    )


def test_overlap_word_timestamps_are_absolute_and_within_their_segment():
    session = new_session()
    processor = LiveProcessor(transcriber_factory=lambda _n: RotatingTranscriber())
    feed(session, processor, 16)

    for segment in session.transcript_segments:
        assert segment.words, "each segment should carry word timings"
        for word in segment.words:
            assert word["start"] <= word["end"]
            assert segment.start_seconds - 1e-6 <= word["start"]
            assert word["end"] <= segment.end_seconds + 1e-6
        # word order within a segment must be non-decreasing
        word_starts = [w["start"] for w in segment.words]
        assert word_starts == sorted(word_starts)
        # the segment text must be exactly its kept words, in order
        assert segment.text == " ".join(w["text"] for w in segment.words)


def test_overlap_re_transcription_is_deduped_but_later_repeats_are_kept():
    """Dedupe the shared overlap audio; never delete speech from new audio.

    Supersedes an earlier test that asserted identical windows collapse to a single
    segment. That rule also deleted genuine repetition, which is the worse failure:
    we cannot distinguish "the model is stuck on a phrase" from "the candidate said
    it twice", so the tie is broken in favour of keeping real speech. Unbounded
    growth is bounded by the 200-segment cap instead.
    """
    kept = _drop_already_transcribed(
        [_w("correct", 6.5, 7.2), _w("yes", 7.2, 8.0), _w("and", 8.3, 8.7)],
        through_seconds=8.0, existing_tokens="i think that is correct yes".split(),
    )
    assert [k["text"] for k in kept] == ["and"], "overlap must not be appended twice"


def test_genuinely_repeated_speech_is_retained():
    """A word repeated just after the transcribed point is new speech, not a duplicate."""
    kept = _drop_already_transcribed(
        [_w("yes", 8.5, 9.0), _w("it", 9.0, 9.3), _w("is", 9.3, 9.6)],
        through_seconds=8.0, existing_tokens="i think that is correct yes".split(),
    )
    assert [k["text"] for k in kept] == ["yes", "it", "is"], (
        "text-only dedupe used to delete the second 'yes'"
    )


def test_a_phrase_repeated_much_later_is_retained_in_full():
    kept = _drop_already_transcribed(
        [_w("lets", 120.0, 120.4), _w("start", 120.4, 120.8), _w("again", 120.8, 121.2)],
        through_seconds=119.0, existing_tokens="one two lets start again".split(),
    )
    assert [k["text"] for k in kept] == ["lets", "start", "again"], (
        "a repeated phrase minutes later used to vanish entirely"
    )


def test_words_without_timestamps_are_kept_rather_than_guessed_away():
    kept = _drop_already_transcribed(
        [{"text": "yes", "start": None, "end": None}],
        through_seconds=8.0, existing_tokens=["yes"],
    )
    assert [k["text"] for k in kept] == ["yes"]


def test_repeated_windows_through_the_processor_keep_distinct_timestamps():
    session = new_session()
    processor = LiveProcessor(transcriber_factory=lambda _n: FakeLiveTranscriber(words=("same", "words", "again")))
    feed(session, processor, 16)

    segments = session.transcript_segments
    assert segments, "repeated speech must not be erased"
    starts = [s.start_seconds for s in segments]
    assert starts == sorted(starts)
    assert len(segments) <= 200, "segment list must stay bounded"


# --------------------------------------------------------------- memory / overload

def test_memory_limit_counts_resident_bytes_not_lifetime_bytes():
    """A long session with a draining buffer must not hit the memory limit."""
    session = new_session()
    processor = LiveProcessor(transcriber_factory=lambda _n: RotatingTranscriber())
    cap = 8 * 1024 * 1024  # the old default: ~4m22s if counted cumulatively

    feed(session, processor, 400, max_session_bytes=cap)  # 400 s of audio

    assert session.session_audio_seconds == pytest.approx(400.0)
    assert session.bytes_accepted > cap, "this session exceeded the cap cumulatively"
    assert len(session.pcm_buffer) <= cap, "resident buffer must stay under the cap"


def test_resident_buffer_limit_still_rejects_a_real_backlog():
    session = new_session()
    small = 3 * BYTES_PER_SEC  # 3 s of resident audio
    session.accept_chunk(sequence=1, chunk=pcm(2.0), max_session_bytes=small, client_rel_start_ms=0)
    with pytest.raises(LiveSessionError) as exc:
        session.accept_chunk(sequence=2, chunk=pcm(2.0), max_session_bytes=small, client_rel_start_ms=2000)
    assert exc.value.code == "buffer_memory_limit"


def test_failed_stt_bounds_the_buffer_and_warns_instead_of_looking_silent():
    class Failing:
        provider = "failing"

        def transcribe(self, path):
            raise RuntimeError("stt exploded")

    session = new_session()
    processor = LiveProcessor(
        config=LiveProcessorConfig(max_buffer_seconds=10.0),
        transcriber_factory=lambda _n: Failing(),
    )
    feed(session, processor, 60)

    assert session.stt_status == "failed"
    resident_seconds = len(session.pcm_buffer) / BYTES_PER_SEC
    assert resident_seconds <= 10.0 + 1.0, f"buffer grew unbounded: {resident_seconds}s"
    codes = {w["code"] for w in session.quality_warnings}
    assert "audio_dropped" in codes, "discarded audio must be reported, never pass as silence"
    assert not session.transcript_segments, "a failed STT must not invent transcript"


def test_unavailable_model_also_bounds_the_buffer():
    class Unavailable:
        provider = "unavailable"

        def transcribe(self, path):
            raise ModelNotAvailable("weights not installed")

    session = new_session()
    processor = LiveProcessor(
        config=LiveProcessorConfig(max_buffer_seconds=8.0),
        transcriber_factory=lambda _n: Unavailable(),
    )
    feed(session, processor, 40)

    assert session.stt_status == "unavailable"
    assert len(session.pcm_buffer) / BYTES_PER_SEC <= 8.0 + 1.0


def test_transcriber_that_cannot_be_constructed_still_bounds_the_buffer():
    """Regression: _run_inference returned before the bound when init itself failed.

    Only transcribe() errors were covered, so a missing dependency or bad config let
    the PCM buffer grow for the whole session.
    """
    def explodes(_name):
        raise RuntimeError("cannot construct transcriber")

    session = new_session()
    processor = LiveProcessor(
        config=LiveProcessorConfig(max_buffer_seconds=10.0),
        transcriber_factory=explodes,
    )
    feed(session, processor, 60)

    assert session.stt_status == "failed"
    resident_seconds = len(session.pcm_buffer) / BYTES_PER_SEC
    assert resident_seconds <= 10.0 + 1.0, f"buffer grew unbounded: {resident_seconds}s"
    assert any(w["code"] == "audio_dropped" for w in session.quality_warnings)


def test_session_duration_limit_is_explicit_and_reported():
    session = new_session()
    processor = LiveProcessor(transcriber_factory=lambda _n: RotatingTranscriber())
    with pytest.raises(LiveSessionError) as exc:
        feed(session, processor, 30, max_session_seconds=10.0)
    assert exc.value.code == "session_duration_limit"
    assert "duration" in exc.value.message.lower()


# --------------------------------------------------------------- speaker honesty

def test_segments_do_not_assert_a_candidate_speaker():
    session = new_session()
    processor = LiveProcessor(transcriber_factory=lambda _n: RotatingTranscriber())
    feed(session, processor, 8)

    for segment in session.transcript_segments:
        assert segment.speaker == UNKNOWN_SPEAKER
        assert segment.to_dict()["speaker"] == UNKNOWN_SPEAKER
    assert all(s.to_dict()["speaker"] != "Candidate" for s in session.transcript_segments)


def test_repository_default_speaker_is_unknown():
    repo = SessionRepository()
    repo.create_session(session_id="s1", stt_name="fake-live", sample_rate=RATE)
    repo.upsert_segment("s1", segment_id="a", text="hello there", start_seconds=0.0,
                        end_seconds=1.0, is_final=True)
    assert repo.list_segments("s1")[0]["speaker"] == UNKNOWN_SPEAKER


# --------------------------------------------------------------- persisted order

def _repo_with(session_id: str) -> SessionRepository:
    repo = SessionRepository()
    repo.create_session(session_id=session_id, stt_name="fake-live", sample_rate=RATE)
    return repo


def test_persisted_order_is_insertion_order_even_when_timestamps_tie():
    """The exact shape that used to shuffle: every segment at start_s == 0.0."""
    repo = _repo_with("s1")
    texts = [f"segment number {i}" for i in range(12)]
    for seg_id, text in zip(SHUFFLED_IDS, texts):
        repo.upsert_segment("s1", segment_id=seg_id, text=text,
                            start_seconds=0.0, end_seconds=0.0, is_final=True)
    assert [r["text"] for r in repo.list_segments("s1")] == texts


def test_persisted_order_ignores_out_of_order_timestamps():
    repo = _repo_with("s1")
    # Deliberately decreasing start times; insertion order must still win.
    for i, start in enumerate([9.0, 7.0, 5.0, 3.0, 1.0]):
        repo.upsert_segment("s1", segment_id=f"seg{i}", text=f"t{i}",
                            start_seconds=start, end_seconds=start + 1, is_final=True)
    assert [r["text"] for r in repo.list_segments("s1")] == ["t0", "t1", "t2", "t3", "t4"]


def test_revision_updates_in_place_without_moving_or_duplicating():
    repo = _repo_with("s1")
    repo.upsert_segment("s1", segment_id="live-f3a91c04be", text="first", start_seconds=0.0, end_seconds=1.0, is_final=False)
    repo.upsert_segment("s1", segment_id="live-0b7d22e5aa", text="second", start_seconds=1.0, end_seconds=2.0, is_final=False)
    repo.upsert_segment("s1", segment_id="live-9c1e04d7f2", text="third", start_seconds=2.0, end_seconds=3.0, is_final=False)

    # Revise the FIRST segment, promoting it to final with new text and a new window.
    changed = repo.upsert_segment("s1", segment_id="live-f3a91c04be", text="first revised",
                                  start_seconds=0.0, end_seconds=1.4, is_final=True)
    assert changed is True

    rows = repo.list_segments("s1")
    assert [r["text"] for r in rows] == ["first revised", "second", "third"], "revision must not move"
    assert len(rows) == 3, "revision must not duplicate"
    assert rows[0]["is_final"] is True
    assert rows[0]["end_seconds"] == pytest.approx(1.4)

    # A late partial must not downgrade the final, and must not reorder anything.
    assert repo.upsert_segment("s1", segment_id="live-f3a91c04be", text="stale partial",
                               start_seconds=0.0, end_seconds=1.0, is_final=False) is False
    assert [r["text"] for r in repo.list_segments("s1")] == ["first revised", "second", "third"]


def test_persisted_order_survives_reload_from_disk(tmp_path):
    db = tmp_path / "live.sqlite3"
    repo = SessionRepository(db)
    repo.create_session(session_id="s1", stt_name="fake-live", sample_rate=RATE)
    texts = [f"line {i}" for i in range(10)]
    for seg_id, text in zip(SHUFFLED_IDS, texts):
        repo.upsert_segment("s1", segment_id=seg_id, text=text,
                            start_seconds=0.0, end_seconds=0.0, is_final=True)
    first = [r["text"] for r in repo.list_segments("s1")]
    repo.close()

    reopened = SessionRepository(db)
    assert [r["text"] for r in reopened.list_segments("s1")] == first == texts
    reopened.close()


def test_end_to_end_live_order_and_timestamps_match_in_memory(tmp_path):
    """Capture -> transcript -> persistence must preserve order and the timeline."""
    from interview_integrity.live.analysis import AnalysisScheduler, default_targets
    from interview_integrity.live.service import LiveService

    repo = SessionRepository(tmp_path / "live.sqlite3")
    service = LiveService(repo, AnalysisScheduler(repo, default_targets(use_fixtures=False)),
                          retention_days=None)
    session = new_session()
    service.on_started(session)
    processor = LiveProcessor(transcriber_factory=lambda _n: RotatingTranscriber())

    for i in range(20):
        session.accept_chunk(sequence=session.next_expected_sequence, chunk=pcm(1.0),
                             max_session_bytes=64 * 1024 * 1024, client_rel_start_ms=i * 1000)
        processor.process_after_chunk(session, build=False)
        service.sync(session)

    in_memory = [(s.text, s.start_seconds, s.end_seconds) for s in session.transcript_segments]
    served = [(r["text"], r["start_seconds"], r["end_seconds"]) for r in repo.list_segments(session.session_id)]
    assert served == in_memory

    starts = [s[1] for s in served]
    assert starts == sorted(starts)
    assert sum(1 for s in starts if s == 0.0) <= 1
    repo.close()
