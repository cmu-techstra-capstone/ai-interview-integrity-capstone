"""Capture input -> transcript events -> persistence -> panel/dashboard retrieval,
through the streaming live path (``live_transcription_mode="stream"``).

Uses a scripted in-process StreamingTranscriber, so these tests establish that the
WIRING is correct. They do NOT exercise real faster-whisper weights or any hosted
provider: no model weights are installed and no external upload is authorized.
"""

from __future__ import annotations

import base64
import struct
import time
from pathlib import Path

import pytest

pytest.importorskip("fastapi")
pytest.importorskip("httpx")
from fastapi.testclient import TestClient  # noqa: E402

from interview_integrity.api.app import create_app  # noqa: E402
from interview_integrity.api.config import ApiSettings  # noqa: E402
from interview_integrity.live.session import UNKNOWN_SPEAKER  # noqa: E402
from interview_integrity.live.stream_manager import LiveStreamManager  # noqa: E402
from interview_integrity.transcription.streaming import (  # noqa: E402
    StreamEvent,
    StreamingTranscriber,
    StreamingTranscriptionError,
    StreamWord,
)

START = {"consent_confirmed": True, "meet_tab_confirmed": True, "stt": "fake-live"}


def _tone(frames: int = 16000) -> str:
    raw = b"".join(struct.pack("<h", 2000 if (i // 80) % 2 == 0 else -2000) for i in range(frames))
    return base64.b64encode(raw).decode("ascii")


def _settings(tmp_path: Path, **kw) -> ApiSettings:
    base = dict(
        host="127.0.0.1", port=8765,
        recordings_dir=tmp_path / "authorized", interim_dir=tmp_path / "interim",
        out_dir=tmp_path / "out",
        allowed_origins=("chrome-extension://test-extension-id",),
        relax_host_check=True, live_default_stt="fake-live",
        live_db_path=tmp_path / "live" / "live.sqlite3",
        live_transcription_mode="stream",
    )
    base.update(kw)
    return ApiSettings(**base)


class Scripted(StreamingTranscriber):
    """One partial then one final per chunk; distinct text per utterance."""

    name = "scripted-stream"

    def __init__(self) -> None:
        self.chunks = 0
        self.closed = False
        self._on_event = None

    def open(self, *, sample_rate, on_event):
        self._on_event = on_event
        on_event(StreamEvent(kind="ready"))

    def send_chunk(self, pcm_s16le):
        self.chunks += 1
        n = self.chunks
        start, end = float(n - 1), float(n)
        self._on_event(StreamEvent(kind="partial", text=f"answer part {n}", start=start, end=end))
        self._on_event(StreamEvent(
            kind="final", text=f"answer segment {n}", start=start, end=end,
            words=(StreamWord("answer", start, start + 0.4),
                   StreamWord("segment", start + 0.4, start + 0.7),
                   StreamWord(str(n), start + 0.7, end)),
        ))

    def close(self, *, timeout=5.0):
        self.closed = True


def client_with(tmp_path, transcriber_factory=None, **kw):
    """App in streaming mode with an injected in-process transcriber."""
    app = create_app(_settings(tmp_path, **kw))
    made = []

    def factory(_name):
        t = (transcriber_factory or Scripted)()
        made.append(t)
        return t

    app.state.live_streams = LiveStreamManager(
        streaming_name="scripted-stream",
        factory=factory,
        queue_seconds=kw.get("live_stream_queue_seconds", 20.0),
        on_segment_for=app.state.live_streams._on_segment_for,
    )
    # app.py closed over the original manager, so point the endpoints at ours.
    import interview_integrity.api.app as app_module  # noqa: F401
    return app, made


def _post_chunks(client, sid, count, frames=16000):
    for seq in range(1, count + 1):
        res = client.post(f"/v1/live/sessions/{sid}/chunks", json={
            "sequence": seq, "pcm_base64": _tone(frames), "sample_rate": 16000,
            "channels": 1, "duration_ms": frames / 16.0,
            "client_rel_start_ms": (seq - 1) * (frames / 16.0),
        })
        assert res.status_code == 200, res.text
    return res


def _settle(client, sid, *, want=1, timeout=5.0, final=True):
    """Poll until ``want`` segments exist (and are final, unless final=False)."""
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        body = client.get(f"/v1/live/sessions/{sid}").json()
        segments = body["live"].get("transcript_segments") or []
        if len(segments) >= want and (not final or all(s["is_final"] for s in segments)):
            return body
        time.sleep(0.02)
    return client.get(f"/v1/live/sessions/{sid}").json()


# ------------------------------------------------------- mode selection / default

def test_window_mode_is_still_the_default(tmp_path):
    settings = _settings(tmp_path)
    assert settings.live_transcription_mode == "stream"
    assert ApiSettings(relax_host_check=True).live_transcription_mode == "window", (
        "existing demo/offline behaviour must not change by default"
    )


def test_streaming_mode_builds_a_manager_and_window_mode_does_not(tmp_path):
    assert create_app(_settings(tmp_path)).state.live_streams is not None
    assert create_app(_settings(tmp_path, live_transcription_mode="window")).state.live_streams is None


def test_initial_streaming_target_is_the_local_faster_whisper_option(tmp_path):
    """Hosted providers must not be the default: they need a key and upload approval."""
    name = _settings(tmp_path).live_streaming_stt
    assert "faster-whisper" in name
    assert "deepgram" not in name.lower() and "assemblyai" not in name.lower()


# ------------------------------------------------------- end to end through the API

def test_capture_to_transcript_to_persistence_to_retrieval(tmp_path):
    app, made = client_with(tmp_path)
    with TestClient(app) as client:
        sid = client.post("/v1/live/sessions", json=START).json()["live"]["session_id"]
        _post_chunks(client, sid, 4)
        body = _settle(client, sid, want=4)

        segments = body["live"]["transcript_segments"]
        assert len(segments) == 4, [s["text"] for s in segments]
        assert [s["text"] for s in segments] == [f"answer segment {i}" for i in range(1, 5)]
        # finals replaced their partials in place
        assert all(s["is_final"] for s in segments)
        assert all(s["speaker"] == UNKNOWN_SPEAKER for s in segments)
        # session-timeline timestamps, in order
        starts = [s["start_seconds"] for s in segments]
        assert starts == sorted(starts) == [0.0, 1.0, 2.0, 3.0]
        assert all(s["words"] for s in segments)

        stop = client.post(f"/v1/live/sessions/{sid}/stop").json()
        assert stop["ok"] is True
        assert made[0].closed is True, "stop must flush and close the stream"

        # survives the session leaving memory: dashboard/panel read the same rows
        after = client.get(f"/v1/live/sessions/{sid}").json()
        assert [s["text"] for s in after["live"]["transcript_segments"]] == \
               [f"answer segment {i}" for i in range(1, 5)]
        timeline = client.get(f"/v1/live/sessions/{sid}/timeline").json()
        assert timeline["ok"] is True


def test_partial_is_visible_then_replaced_by_its_final(tmp_path):
    """Partial/final revision handling must be preserved end to end."""
    seen = []

    class SlowFinal(Scripted):
        def send_chunk(self, pcm_s16le):
            self.chunks += 1
            n = self.chunks
            self._on_event(StreamEvent(kind="partial", text=f"partial {n}",
                                       start=float(n - 1), end=float(n)))
            seen.append("partial")
            time.sleep(0.05)
            self._on_event(StreamEvent(kind="final", text=f"final {n}",
                                       start=float(n - 1), end=float(n)))
            seen.append("final")

    app, _made = client_with(tmp_path, transcriber_factory=SlowFinal)
    with TestClient(app) as client:
        sid = client.post("/v1/live/sessions", json=START).json()["live"]["session_id"]
        _post_chunks(client, sid, 1)
        body = _settle(client, sid, want=1)
        segments = body["live"]["transcript_segments"]

        assert len(segments) == 1, "a revision must not create a second row"
        assert segments[0]["text"] == "final 1"
        assert segments[0]["is_final"] is True
        assert "partial" in seen and "final" in seen
        client.post(f"/v1/live/sessions/{sid}/stop")


def test_chunk_endpoint_returns_promptly_while_stt_is_slow(tmp_path):
    class Slow(Scripted):
        def send_chunk(self, pcm_s16le):
            time.sleep(0.3)
            super().send_chunk(pcm_s16le)

    app, _made = client_with(tmp_path, transcriber_factory=Slow)
    with TestClient(app) as client:
        sid = client.post("/v1/live/sessions", json=START).json()["live"]["session_id"]
        started = time.monotonic()
        _post_chunks(client, sid, 5)
        elapsed = time.monotonic() - started
        assert elapsed < 1.0, (
            f"5 chunks against 1.5s of STT work took {elapsed:.2f}s — "
            "inference is back on the capture request path"
        )
        client.post(f"/v1/live/sessions/{sid}/stop")


def test_unavailable_streaming_stt_is_explicit_not_an_empty_interview(tmp_path):
    def wont_build(_name):
        raise StreamingTranscriptionError("DEEPGRAM_API_KEY is not set")

    app = create_app(_settings(tmp_path))
    app.state.live_streams = LiveStreamManager(
        streaming_name="scripted-stream", factory=wont_build,
        on_segment_for=app.state.live_streams._on_segment_for,
    )
    with TestClient(app) as client:
        sid = client.post("/v1/live/sessions", json=START).json()["live"]["session_id"]
        _post_chunks(client, sid, 2)
        live = client.get(f"/v1/live/sessions/{sid}").json()["live"]

        assert live["stt_status"] in ("unavailable", "failed")
        assert live["stt_message"] and "unavailable" in live["stt_message"].lower()
        assert not (live.get("transcript_segments") or [])
        # and the research outputs must still not claim a clean result
        for key in ("audio_research", "transcript_research"):
            result = live.get(key)
            if result:
                assert result["status"] != "available"
                assert result["raw_score"] is None
                assert result["is_cheating_probability"] is False
        client.post(f"/v1/live/sessions/{sid}/stop")


def test_saved_session_history_still_lists_the_streamed_session(tmp_path):
    app, _made = client_with(tmp_path)
    with TestClient(app) as client:
        sid = client.post("/v1/live/sessions", json=START).json()["live"]["session_id"]
        _post_chunks(client, sid, 2)
        _settle(client, sid, want=2)
        client.post(f"/v1/live/sessions/{sid}/stop")

        listing = client.get("/v1/live/sessions").json()
        assert listing["ok"] is True
        assert any(row["session_id"] == sid for row in listing["sessions"])
