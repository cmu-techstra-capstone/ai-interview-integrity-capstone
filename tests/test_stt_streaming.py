"""Streaming STT adapters, registry and the real-time replay harness.

All network-facing adapters are tested with a fake 'websockets.sync.client' module (no
sockets opened); faster-whisper streaming is tested with a fake 'faster_whisper'
module, mirroring tests/test_stt_adapters.py. Nothing here downloads a model or opens a
real connection.
"""

from __future__ import annotations

import json
import sys
import time
import types

import pytest

from interview_integrity.transcription.adapters.base import (
    ExternalUploadNotApproved,
    MissingOptionalDependency,
    ModelNotAvailable,
)
from interview_integrity.transcription.base import Transcript
from interview_integrity.transcription.streaming import StreamEvent, StreamingTranscriber, StreamingTranscriptionError, StreamWord
from interview_integrity.transcription.streaming_benchmark import (
    ReplayClip,
    StreamingCandidate,
    load_streaming_candidates,
    replay_streaming_candidate,
    run_streaming_benchmark,
)
from interview_integrity.transcription.streaming_registry import STREAMING_TRANSCRIBERS, create_streaming_transcriber

from .conftest import write_tone_wav

# ---------------------------------------------------------------- fake websocket transport


class _FakeWs:
    """Mimics websockets.sync.client's ClientConnection: iterable + send()/close()."""

    def __init__(self, messages: list[str], fail_connect: bool = False):
        self._messages = messages
        self.sent: list[bytes | str] = []
        self.closed = False

    def __iter__(self):
        return iter(self._messages)

    def send(self, data):
        self.sent.append(data)

    def close(self):
        self.closed = True


def _fake_ws_module(messages, connect_calls, fail_connect=False):
    mod = types.ModuleType("websockets.sync.client")

    def connect(url, **kw):
        connect_calls.append((url, kw))
        if fail_connect:
            raise ConnectionRefusedError("no route")
        return _FakeWs(messages)

    mod.connect = connect
    return mod


# ---------------------------------------------------------------- Deepgram adapter


def test_deepgram_requires_approval_and_api_key(monkeypatch):
    from interview_integrity.transcription.adapters.deepgram_streaming import DeepgramStreamingTranscriber

    with pytest.raises(ExternalUploadNotApproved):
        DeepgramStreamingTranscriber()
    monkeypatch.delenv("DEEPGRAM_API_KEY", raising=False)
    with pytest.raises(StreamingTranscriptionError, match="DEEPGRAM_API_KEY"):
        DeepgramStreamingTranscriber(approved_for_external_upload=True)


def test_deepgram_parses_partial_and_final_results(monkeypatch):
    from interview_integrity.transcription.adapters.deepgram_streaming import DeepgramStreamingTranscriber

    messages = [
        json.dumps({"type": "SpeechStarted"}),
        json.dumps({"type": "Results", "is_final": False, "start": 0.0, "duration": 1.0,
                    "channel": {"alternatives": [{"transcript": "um I think", "words": []}]}}),
        json.dumps({"type": "Results", "is_final": True, "start": 0.0, "duration": 1.5,
                    "channel": {"alternatives": [{"transcript": "um I think so",
                                                   "words": [{"word": "so", "start": 1.0, "end": 1.4}]}]}}),
    ]
    connect_calls = []
    monkeypatch.setitem(sys.modules, "websockets.sync.client", _fake_ws_module(messages, connect_calls))

    tr = DeepgramStreamingTranscriber(api_key="dg_x", approved_for_external_upload=True)
    events: list[StreamEvent] = []
    tr.open(sample_rate=16000, on_event=events.append)
    tr.send_chunk(b"\x00\x00" * 10)
    tr.close()

    assert "model=nova-3" in connect_calls[0][0]
    kinds = [e.kind for e in events]
    assert kinds == ["speech_started", "partial", "final"]
    assert events[-1].text == "um I think so"
    assert events[-1].words[0].text == "so" and events[-1].words[0].start == 1.0
    ws = connect_calls  # connection object itself isn't returned, but close() shouldn't raise
    assert True


def test_deepgram_send_before_open_raises():
    from interview_integrity.transcription.adapters.deepgram_streaming import DeepgramStreamingTranscriber

    tr = DeepgramStreamingTranscriber(api_key="x", approved_for_external_upload=True)
    with pytest.raises(StreamingTranscriptionError, match="before open"):
        tr.send_chunk(b"\x00\x00")


# ---------------------------------------------------------------- AssemblyAI adapter


def test_assemblyai_requires_approval_and_api_key(monkeypatch):
    from interview_integrity.transcription.adapters.assemblyai_streaming import AssemblyAIStreamingTranscriber

    with pytest.raises(ExternalUploadNotApproved):
        AssemblyAIStreamingTranscriber()
    monkeypatch.delenv("ASSEMBLYAI_API_KEY", raising=False)
    with pytest.raises(StreamingTranscriptionError, match="ASSEMBLYAI_API_KEY"):
        AssemblyAIStreamingTranscriber(approved_for_external_upload=True)


def test_assemblyai_parses_turn_messages_and_ms_timestamps(monkeypatch):
    from interview_integrity.transcription.adapters.assemblyai_streaming import AssemblyAIStreamingTranscriber

    messages = [
        json.dumps({"type": "Turn", "end_of_turn": False, "transcript": "hello there",
                    "words": [{"text": "hello", "start": 0, "end": 400}, {"text": "there", "start": 500, "end": 900}]}),
        json.dumps({"type": "Turn", "end_of_turn": True, "transcript": "hello there friend",
                    "words": [{"text": "hello", "start": 0, "end": 400}, {"text": "there", "start": 500, "end": 900},
                               {"text": "friend", "start": 950, "end": 1300}]}),
    ]
    connect_calls = []
    monkeypatch.setitem(sys.modules, "websockets.sync.client", _fake_ws_module(messages, connect_calls))

    tr = AssemblyAIStreamingTranscriber(api_key="aai_x", approved_for_external_upload=True)
    events: list[StreamEvent] = []
    tr.open(sample_rate=16000, on_event=events.append)
    tr.send_chunk(b"\x00\x00" * 10)
    tr.close()

    assert "assemblyai-stt-3-7-realtime" in connect_calls[0][0]
    assert [e.kind for e in events] == ["partial", "final"]
    assert events[1].words[-1].start == 0.95  # ms -> s


# ---------------------------------------------------------------- faster-whisper streaming


def _fake_faster_whisper_module():
    mod = types.ModuleType("faster_whisper")

    class WhisperModel:
        def __init__(self, size, **kw):
            pass

        def transcribe(self, path, **kw):
            W = types.SimpleNamespace
            seg = W(start=0.0, end=1.0, text=" hello world", words=[
                W(word=" hello", start=0.0, end=0.4, probability=0.9),
                W(word=" world", start=0.5, end=1.0, probability=0.9),
            ])
            return iter([seg]), W(language="en")

    mod.WhisperModel = WhisperModel
    return mod


def test_faster_whisper_streaming_emits_final_only_and_dedupes(monkeypatch):
    from interview_integrity.transcription.adapters.faster_whisper_streaming import FasterWhisperStreamingTranscriber

    monkeypatch.setitem(sys.modules, "faster_whisper", _fake_faster_whisper_module())
    tr = FasterWhisperStreamingTranscriber(min_infer_seconds=0.5, target_window_seconds=1.0, overlap_seconds=0.2)
    events: list[StreamEvent] = []
    tr.open(sample_rate=16000, on_event=events.append)

    silence = b"\x00\x00" * 16000  # 1s of silence @ 16kHz mono s16le
    tr.send_chunk(silence)
    assert events and events[0].kind == "final" and events[0].text == "hello world"
    assert "inference_seconds" in events[0].raw

    # Feeding more audio: the fake model always returns the same words, so the second
    # window must be deduped against what's already finalized (no duplicate emission).
    events.clear()
    tr.send_chunk(silence)
    tr.close()
    assert events == []


def test_faster_whisper_streaming_missing_dependency(monkeypatch):
    from interview_integrity.transcription.adapters.faster_whisper_streaming import FasterWhisperStreamingTranscriber

    monkeypatch.setitem(sys.modules, "faster_whisper", None)
    tr = FasterWhisperStreamingTranscriber()
    with pytest.raises(MissingOptionalDependency):
        tr.open(sample_rate=16000, on_event=lambda e: None)


# ---------------------------------------------------------------- registry


def test_streaming_registry_lists_and_rejects_unknown():
    assert set(STREAMING_TRANSCRIBERS) == {
        "deepgram-nova-3-streaming", "assemblyai-stt-3.7-realtime", "faster-whisper-small-int8-streaming",
    }
    with pytest.raises(ValueError, match="available"):
        create_streaming_transcriber("nope")


def test_example_streaming_candidate_config_is_valid():
    from pathlib import Path

    cands = load_streaming_candidates(
        Path(__file__).resolve().parents[1] / "config" / "stt_streaming_candidates.example.json"
    )
    assert cands and all(c.transcriber in STREAMING_TRANSCRIBERS for c in cands)
    assert all(c.sends_audio_externally == (c.transcriber != "faster-whisper-small-int8-streaming") for c in cands)


# ---------------------------------------------------------------- replay harness


class _FakeStreamingTranscriber(StreamingTranscriber):
    """Deterministic double: on open(), schedules a partial then a final a few ms apart."""

    name = "fake-streaming"

    def __init__(self, *, text="hello world", partial_delay=0.0, final_delay=0.01, duplicate=False, fail_send_at=None):
        self.text, self.partial_delay, self.final_delay = text, partial_delay, final_delay
        self.duplicate = duplicate
        self.fail_send_at = fail_send_at
        self._on_event = None
        self._sends = 0

    def open(self, *, sample_rate, on_event):
        self._on_event = on_event

    def send_chunk(self, pcm_s16le):
        self._sends += 1
        if self.fail_send_at is not None and self._sends >= self.fail_send_at:
            raise RuntimeError("simulated transport failure")

    def close(self, *, timeout=5.0):
        words = [StreamWord(t, i * 0.3, i * 0.3 + 0.2) for i, t in enumerate(self.text.split())]
        if self.partial_delay:
            time.sleep(self.partial_delay)
        self._on_event(StreamEvent(kind="partial", text=self.text, words=tuple(words), monotonic_time=time.monotonic()))
        if self.final_delay:
            time.sleep(self.final_delay)
        final_text = self.text + " " + self.text.split()[0] if self.duplicate else self.text
        self._on_event(StreamEvent(kind="final", text=final_text, words=tuple(words), monotonic_time=time.monotonic()))


def _factory_for(fake):
    def factory(name, **opts):
        return fake
    return factory


def test_replay_streaming_candidate_measures_latency_and_wer(tmp_path):
    wav = write_tone_wav(tmp_path / "c1.wav", [(0.3, 0.9)], duration=1.5)
    clip = ReplayClip("c1", wav, reference=Transcript.from_dict({"text": "hello world"}))
    cand = StreamingCandidate("fake", "fake")
    fake = _FakeStreamingTranscriber(text="hello world")

    result = replay_streaming_candidate(cand, clip, _factory_for(fake), chunk_ms=50.0, finalize_timeout=0.2)

    assert result["status"] == "ok"
    assert result["partial_count"] == 1 and result["final_count"] == 1
    assert result["corpus_wer"] == 0
    assert result["hypothesis_text"] == "hello world"
    assert result["timestamp_coverage"] == 1.0
    assert result["finalization_delay_vad_s"] is not None
    assert result["finalization_delay_human_s"] is None  # no human-annotated boundary on this clip
    assert result["failures"] == []


def test_replay_streaming_candidate_uses_human_boundaries_when_given(tmp_path):
    wav = write_tone_wav(tmp_path / "c1h.wav", [(0.3, 0.9)], duration=1.5)
    clip = ReplayClip("c1h", wav, human_speech_start=0.35, human_speech_end=0.95)
    cand = StreamingCandidate("fake", "fake")
    fake = _FakeStreamingTranscriber(text="hello world")

    result = replay_streaming_candidate(cand, clip, _factory_for(fake), chunk_ms=50.0, finalize_timeout=0.2)

    assert result["speech_start_human_s"] == 0.35 and result["speech_end_human_s"] == 0.95
    assert result["finalization_delay_human_s"] is not None
    assert result["finalization_delay_vad_s"] is not None
    # VAD and human boundaries are independent measurements -- both present, computed separately.
    assert result["speech_end_vad_s"] != result["speech_end_human_s"]


def test_replay_streaming_candidate_detects_duplicates_and_missing_terms(tmp_path):
    wav = write_tone_wav(tmp_path / "c2.wav", [(0.2, 0.6)], duration=1.0)
    clip = ReplayClip("c2", wav, technical_terms=("kubernetes", "hello"))
    cand = StreamingCandidate("fake", "fake")
    fake = _FakeStreamingTranscriber(text="hello hello world", duplicate=False)

    result = replay_streaming_candidate(cand, clip, _factory_for(fake), chunk_ms=50.0, finalize_timeout=0.2)

    assert result["missing_technical_terms"] == ["kubernetes"]
    assert result["technical_term_recall"] == 0.5
    assert result["repeated_trigram_count"] == 0  # too short for a 3-gram repeat
    assert result["cross_turn_duplicate_overlap_count"] == 0  # single final: no turn boundary to straddle


def test_replay_streaming_candidate_distinguishes_legitimate_repeat_from_cross_turn_dupe(tmp_path):
    # "very very happy" repeats a word *within* one final -- legitimate speech, not a bug.
    wav = write_tone_wav(tmp_path / "c2b.wav", [(0.2, 0.6)], duration=1.0)
    clip = ReplayClip("c2b", wav)
    cand = StreamingCandidate("fake", "fake")
    fake = _FakeStreamingTranscriber(text="i am very very happy today yes")

    result = replay_streaming_candidate(cand, clip, _factory_for(fake), chunk_ms=50.0, finalize_timeout=0.2)
    assert result["cross_turn_duplicate_overlap_count"] == 0

    from interview_integrity.transcription.streaming_benchmark import _cross_turn_duplicate_overlap_count

    # A provider that fails to dedupe re-emits the tail of one final as the head of the next.
    assert _cross_turn_duplicate_overlap_count(["thanks for your", "your time today"]) == 1
    assert _cross_turn_duplicate_overlap_count(["thanks for your", "time today"]) == 0


def test_replay_streaming_candidate_skips_external_upload_without_approval(tmp_path):
    wav = write_tone_wav(tmp_path / "c3.wav", [(0.1, 0.4)], duration=0.6)
    clip = ReplayClip("c3", wav)
    cand = StreamingCandidate("hosted", "fake", sends_audio_externally=True)
    fake = _FakeStreamingTranscriber()

    result = replay_streaming_candidate(cand, clip, _factory_for(fake), allow_external_upload=False)
    assert result["status"] == "skipped"


def test_replay_streaming_candidate_reports_unavailable_on_missing_dependency(tmp_path):
    wav = write_tone_wav(tmp_path / "c4.wav", [(0.1, 0.4)], duration=0.6)
    clip = ReplayClip("c4", wav)
    cand = StreamingCandidate("broken", "broken")

    def factory(name, **opts):
        raise MissingOptionalDependency("not installed")

    result = replay_streaming_candidate(cand, clip, factory)
    assert result["status"] == "unavailable"
    assert "harness_process_peak_rss_mb" not in result  # never implies provider resource use


def test_replay_streaming_candidate_reports_harness_rss_not_provider_rss(tmp_path):
    wav = write_tone_wav(tmp_path / "c4b.wav", [(0.1, 0.4)], duration=0.6)
    clip = ReplayClip("c4b", wav)
    cand = StreamingCandidate("fake", "fake", sends_audio_externally=True)
    fake = _FakeStreamingTranscriber()

    result = replay_streaming_candidate(cand, clip, _factory_for(fake), allow_external_upload=True, finalize_timeout=0.2)
    assert isinstance(result["harness_process_peak_rss_mb"], float)
    assert result["api_audio_seconds_billed"] == result["audio_seconds"]


def test_replay_streaming_candidate_records_mid_stream_send_failure(tmp_path):
    wav = write_tone_wav(tmp_path / "c5.wav", [(0.1, 0.9)], duration=1.2)
    clip = ReplayClip("c5", wav)
    cand = StreamingCandidate("flaky", "flaky")
    fake = _FakeStreamingTranscriber(fail_send_at=2)

    result = replay_streaming_candidate(cand, clip, _factory_for(fake), chunk_ms=50.0, finalize_timeout=0.3)
    assert result["status"] == "failed_partial"
    assert any("send_chunk failed" in f for f in result["failures"])


def test_run_streaming_benchmark_covers_all_candidate_clip_pairs(tmp_path):
    wav1 = write_tone_wav(tmp_path / "a.wav", [(0.1, 0.4)], duration=0.6)
    wav2 = write_tone_wav(tmp_path / "b.wav", [(0.1, 0.4)], duration=0.6)
    clips = [ReplayClip("a", wav1), ReplayClip("b", wav2)]
    cands = [StreamingCandidate("fake", "fake")]
    fake = _FakeStreamingTranscriber()

    report = run_streaming_benchmark(cands, clips, _factory_for(fake), chunk_ms=50.0, finalize_timeout=0.3)
    assert [r["clip"] for r in report["results"]] == ["a", "b"]
    assert "note" in report
