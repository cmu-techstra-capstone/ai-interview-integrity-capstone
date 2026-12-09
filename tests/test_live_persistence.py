"""Live session persistence + product integration (fake STT, no model downloads)."""

from __future__ import annotations

import base64
import struct
import threading
import time
from pathlib import Path

import pytest

pytest.importorskip("fastapi")
pytest.importorskip("httpx")
from fastapi.testclient import TestClient  # noqa: E402

from interview_integrity.api.app import create_app  # noqa: E402
from interview_integrity.api.config import ApiSettings  # noqa: E402
from interview_integrity.live.analysis import AnalysisScheduler, AudioTarget, TextTarget  # noqa: E402
from interview_integrity.live.fake_stt import FakeLiveTranscriber  # noqa: E402
from interview_integrity.live.processor import LiveProcessor  # noqa: E402
from interview_integrity.live.repository import SessionRepository  # noqa: E402
from interview_integrity.live.research import ResearchModelResult  # noqa: E402

START = {"consent_confirmed": True, "meet_tab_confirmed": True, "stt": "fake-live"}
MANY_WORDS = tuple(f"word{i}" for i in range(30))


def _tone(frames: int = 16000) -> str:
    raw = b"".join(struct.pack("<h", 2000 if (i // 80) % 2 == 0 else -2000) for i in range(frames))
    return base64.b64encode(raw).decode("ascii")


def _settings(tmp_path: Path, **kw) -> ApiSettings:
    base = dict(
        host="127.0.0.1",
        port=8765,
        recordings_dir=tmp_path / "authorized",
        interim_dir=tmp_path / "interim",
        out_dir=tmp_path / "out",
        allowed_origins=("chrome-extension://test-extension-id",),
        relax_host_check=True,
        live_default_stt="fake-live",
        live_max_sessions=2,
        live_max_session_bytes=2 * 1024 * 1024,
        live_db_path=tmp_path / "live" / "live.sqlite3",
    )
    base.update(kw)
    return ApiSettings(**base)


class _ProgressingStt(FakeLiveTranscriber):
    """Fake STT whose words differ on every window (so overlap-dedupe keeps each one)."""

    def __init__(self) -> None:
        super().__init__()
        self.calls = 0

    def transcribe(self, audio_path):
        self.calls += 1
        self._words = tuple(f"w{self.calls}x{i}" for i in range(30))
        return super().transcribe(audio_path)


def _client(settings: ApiSettings, words=("hello", "from", "live", "stt"), progressing=False) -> TestClient:
    app = create_app(settings)
    stt = _ProgressingStt() if progressing else FakeLiveTranscriber(words)
    app.state.live_processor = LiveProcessor(transcriber_factory=lambda _n: stt)
    return TestClient(app)


@pytest.fixture
def settings(tmp_path) -> ApiSettings:
    return _settings(tmp_path)


@pytest.fixture
def client(settings) -> TestClient:
    return _client(settings)


def _start(c: TestClient) -> str:
    res = c.post("/v1/live/sessions", json=START)
    assert res.status_code == 200, res.text
    return res.json()["live"]["session_id"]


def _chunk(c: TestClient, sid: str, seq: int):
    return c.post(
        f"/v1/live/sessions/{sid}/chunks",
        json={
            "sequence": seq, "sample_rate": 16000, "channels": 1, "encoding": "pcm_s16le",
            "pcm_base64": _tone(), "duration_ms": 1000,
        },
    )


def _feed(c: TestClient, sid: str, seconds: int = 5, first_seq: int = 1) -> None:
    for seq in range(first_seq, first_seq + seconds):
        assert _chunk(c, sid, seq).status_code == 200


def _wait_idle(c: TestClient) -> None:
    assert c.app.state.live_service.scheduler.wait_idle(5.0)


VIDEO_ANALYSIS = {
    "schema": "followup_pattern.v1",
    "recording_id": "rec-1",
    "ai_assistance_probability": None,
    "answers": [
        {
            "question_id": "q1", "question_text": "Tell me about X", "answer_start": 2.0, "answer_end": 9.0,
            "followup_pattern": {
                "status": "suggest_followup", "conditions": [{"name": "delayed_start", "status": "met"}],
                "reviewer_brief_status": "not_requested",
            },
            "evidence_signals": [],
        }
    ],
    "visual": {"events": [{"type": "relative_gaze_change", "start_s": 3.0, "end_s": 4.5}]},
}


# 1. one stable session id ----------------------------------------------------


def test_one_stable_session_id_across_lifecycle(client):
    sid = _start(client)
    _feed(client, sid)
    assert client.get(f"/v1/live/sessions/{sid}").json()["live"]["session_id"] == sid
    stopped = client.post(f"/v1/live/sessions/{sid}/stop").json()["live"]
    assert stopped["session_id"] == sid and stopped["status"] == "stopped"
    listed = client.get("/v1/live/sessions").json()["sessions"]
    assert [s["session_id"] for s in listed] == [sid]
    # Stop is idempotent and still returns the same stored session.
    again = client.post(f"/v1/live/sessions/{sid}/stop")
    assert again.status_code == 200 and again.json()["live"]["session_id"] == sid


# 2. partial/final without duplicates ----------------------------------------


def test_segment_upsert_partial_final_no_duplicates():
    repo = SessionRepository()
    repo.create_session(session_id="s", stt_name=None, sample_rate=16000)
    seg = dict(segment_id="a", start_seconds=0.0, end_seconds=2.0)
    assert repo.upsert_segment("s", text="hel", is_final=False, **seg)
    assert repo.upsert_segment("s", text="hello wor", is_final=False, **seg)  # partial grows
    assert repo.session_row("s")["text_revision"] == 0  # partials never invalidate analysis
    assert repo.upsert_segment("s", text="hello world", is_final=True, **seg)
    assert repo.session_row("s")["text_revision"] == 1
    # Late partial, exact redelivery, and the same final under a new id are all no-ops.
    assert not repo.upsert_segment("s", text="hello", is_final=False, **seg)
    assert not repo.upsert_segment("s", text="hello world", is_final=True, **seg)
    assert not repo.upsert_segment("s", text="hello world", is_final=True, segment_id="b",
                                   start_seconds=0.0, end_seconds=2.0)
    segs = repo.list_segments("s")
    assert [(s["id"], s["text"], s["is_final"]) for s in segs] == [("a", "hello world", True)]
    assert repo.session_row("s")["text_revision"] == 1


def test_repeated_polling_does_not_duplicate_transcript(client):
    sid = _start(client)
    _feed(client, sid, 6)
    first = client.get(f"/v1/live/sessions/{sid}").json()["live"]["transcript_segments"]
    for _ in range(3):
        client.get(f"/v1/live/sessions/{sid}")
    after = client.get(f"/v1/live/sessions/{sid}").json()["live"]["transcript_segments"]
    assert first and after == first
    assert len({s["id"] for s in after}) == len(after)


# 3 + 4. separate targets, honest missing/insufficient --------------------------


def test_results_listed_per_target_and_missing_input_is_not_a_score(client):
    sid = _start(client)
    live = client.get(f"/v1/live/sessions/{sid}").json()["live"]
    by_mod = {r["modality"]: r for r in live["results"]}
    assert set(by_mod) == {"audio", "text"}
    for r in by_mod.values():
        assert r["status"] == "no_result"
        assert r["raw_score"] is None and r["label"] is None
        assert r["model_id"] is None and r["stale"] is False
    # Silence: audio evidence exists but there is not enough speech -> insufficient, never 0.
    silent = base64.b64encode(b"\x00\x00" * 16000).decode()
    for seq in range(1, 6):
        client.post(
            f"/v1/live/sessions/{sid}/chunks",
            json={"sequence": seq, "sample_rate": 16000, "channels": 1, "encoding": "pcm_s16le",
                  "pcm_base64": silent, "duration_ms": 1000},
        )
    _wait_idle(client)
    live = client.get(f"/v1/live/sessions/{sid}").json()["live"]
    for r in live["results"]:
        assert r["status"] in {"no_result", "insufficient_evidence", "model_unavailable"}
        assert r["raw_score"] is None
        assert r["label"] is None


def test_result_fields_target_status_evidence_model_window(tmp_path):
    c = _client(_settings(tmp_path, live_fixture_models=True), words=MANY_WORDS)
    sid = _start(c)
    _feed(c, sid, 6)
    c.post(f"/v1/live/sessions/{sid}/stop")
    live = c.get(f"/v1/live/sessions/{sid}").json()["live"]
    by_mod = {r["modality"]: r for r in live["results"]}
    for r in by_mod.values():
        assert r["target"] and r["status"] and r["evidence"]
        assert r["model_id"].startswith("fixture-") and r["model_version"] == "fixture-0"
        assert r["is_fixture"] is True and "FIXTURE" in r["evidence"]
        assert r["raw_score"] is None  # no invented score
        assert r["window_start_seconds"] is not None and r["window_end_seconds"] >= r["window_start_seconds"]
    assert by_mod["audio"]["target"] != by_mod["text"]["target"]
    assert by_mod["text"]["status"] == "available"


def test_unavailable_models_never_default_to_score(client):
    sid = _start(client)
    _feed(client, sid, 6)
    client.post(f"/v1/live/sessions/{sid}/stop")
    for r in client.get(f"/v1/live/sessions/{sid}").json()["live"]["results"]:
        assert r["is_fixture"] is False
        assert r["raw_score"] is None


def test_repository_never_stores_score_for_non_available():
    repo = SessionRepository()
    repo.create_session(session_id="s", stt_name=None, sample_rate=16000)
    repo.add_result("s", dict(modality="audio", target="t", status="insufficient_evidence", model_id="m",
                              input_revision=1, evidence="e", raw_score=0.0))
    assert repo.latest_results("s")[0]["raw_score"] is None


# 5. stale vs current ------------------------------------------------------------


def test_stale_result_is_flagged_until_reanalysed(tmp_path):
    c = _client(_settings(tmp_path, live_fixture_models=True), progressing=True)
    sid = _start(c)
    _feed(c, sid, 5)
    _wait_idle(c)
    svc = c.app.state.live_service
    # Freeze analysis so newer input cannot be analysed yet.
    gate = threading.Event()
    real = svc.scheduler.submit
    svc.scheduler.submit = lambda _sid: None
    try:
        _feed(c, sid, 5, first_seq=6)
        live = c.get(f"/v1/live/sessions/{sid}").json()["live"]
        text = next(r for r in live["results"] if r["modality"] == "text")
        assert text["status"] == "available" and text["stale"] is True
    finally:
        svc.scheduler.submit = real
        gate.set()
    real(sid)
    _wait_idle(c)
    live = c.get(f"/v1/live/sessions/{sid}").json()["live"]
    assert all(r["stale"] is False for r in live["results"] if r["status"] != "no_result")


# 6. analysis does not block capture ---------------------------------------------


class _SlowAdapter:
    model_id = "slow"
    research_target = "slow_target"

    def __init__(self, gate: threading.Event):
        self.gate = gate
        self.started = threading.Event()

    def infer(self, **_):
        self.started.set()
        self.gate.wait(10)
        return ResearchModelResult(self.model_id, self.research_target, "model_unavailable", None, "slow")


def test_slow_analysis_does_not_block_chunks_or_transcript(client):
    svc = client.app.state.live_service
    gate = threading.Event()
    slow = _SlowAdapter(gate)
    svc.scheduler = AnalysisScheduler(svc.repo, [TextTarget(_TextWrap(slow))])
    svc.targets = svc.scheduler.targets
    sid = _start(client)
    t0 = time.monotonic()
    _feed(client, sid, 6)
    elapsed = time.monotonic() - t0
    assert slow.started.wait(5), "analysis should have started in the background"
    assert elapsed < 5, "capture requests must not wait for analysis"
    live = client.get(f"/v1/live/sessions/{sid}").json()["live"]
    assert live["transcript_segments"], "transcript persists while analysis is still running"
    assert live["analysis"]["refreshing"] is False or live["results"][0]["status"] == "no_result"
    _feed(client, sid, 2, first_seq=7)  # capture keeps working during analysis
    gate.set()
    assert svc.scheduler.wait_idle(5)


class _TextWrap:
    """Adapter exposing infer(transcript_text=...) over a blocking adapter."""

    def __init__(self, inner):
        self.inner = inner
        self.model_id = inner.model_id
        self.research_target = inner.research_target

    def infer(self, *, transcript_text: str):
        return self.inner.infer()


def test_analysis_failure_is_isolated(client):
    class Boom:
        model_id = "boom"
        research_target = "boom_target"

        def infer(self, **_):
            raise RuntimeError("model crashed")

    svc = client.app.state.live_service
    svc.scheduler = AnalysisScheduler(svc.repo, [AudioTarget(_AudioBoom(Boom()))], synchronous=True)
    svc.targets = svc.scheduler.targets
    sid = _start(client)
    _feed(client, sid, 6)  # capture still succeeds
    live = client.get(f"/v1/live/sessions/{sid}").json()["live"]
    assert live["transcript_segments"]
    r = live["results"][0]
    assert r["status"] == "failed" and r["raw_score"] is None and r["label"] is None


class _AudioBoom:
    def __init__(self, inner):
        self.inner = inner
        self.model_id = inner.model_id
        self.research_target = inner.research_target

    def infer(self, *, speech_seconds, feature_summary=None):
        return self.inner.infer()


# 7 + 8. incremental persistence; stop/restart preserve ----------------------------


def test_transcript_and_evidence_persist_incrementally_before_stop(settings):
    c = _client(settings)
    sid = _start(c)
    _feed(c, sid, 5)
    # Read straight from disk with a fresh connection while the session is still active.
    peek = SessionRepository(settings.live_db_path)
    assert peek.session_row(sid)["status"] == "active"
    assert peek.list_segments(sid)
    assert peek.list_evidence(sid)
    peek.close()


def test_stop_reload_and_backend_restart_preserve_reviewable_results(settings):
    c = _client(settings, words=MANY_WORDS)
    sid = _start(c)
    _feed(c, sid, 6)
    stopped = c.post(f"/v1/live/sessions/{sid}/stop").json()["live"]
    assert stopped["transcript_segments"]

    # "Backend restart": brand-new app + store on the same database file.
    c2 = _client(settings)
    after = c2.get(f"/v1/live/sessions/{sid}")
    assert after.status_code == 200
    live = after.json()["live"]
    assert live["status"] == "stopped"
    assert live["transcript_segments"] == stopped["transcript_segments"]
    assert [r["status"] for r in live["results"]] == [r["status"] for r in stopped["results"]]
    assert live["evidence_history"]
    assert [s["session_id"] for s in c2.get("/v1/live/sessions").json()["sessions"]] == [sid]


def test_interrupted_session_is_reviewable_and_never_resumed(settings):
    c = _client(settings)
    sid = _start(c)
    _feed(c, sid, 5)
    before = c.get(f"/v1/live/sessions/{sid}").json()["live"]["transcript_segments"]
    assert before

    c2 = _client(settings)  # backend died without a stop call
    live = c2.get(f"/v1/live/sessions/{sid}").json()["live"]
    assert live["status"] == "interrupted"
    assert live["interrupted_reason"] == "backend_restarted"
    assert live["capture_resumable"] is False
    assert live["transcript_segments"] == before  # saved results survive

    res = _chunk(c2, sid, 6)
    assert res.status_code == 409
    assert res.json()["error"]["code"] == "session_interrupted"
    assert c2.get(f"/v1/live/sessions/{sid}").json()["live"]["transcript_segments"] == before
    # A new capture needs an explicit new session with a different id.
    assert _start(c2) != sid


def test_idle_expiry_marks_interrupted_instead_of_losing_data(tmp_path):
    c = _client(_settings(tmp_path, live_idle_ttl_seconds=0.05))
    sid = _start(c)
    _feed(c, sid, 1)
    time.sleep(0.12)
    live = c.get(f"/v1/live/sessions/{sid}").json()["live"]
    assert live["status"] == "interrupted" and live["interrupted_reason"] == "capture_idle_timeout"


def test_client_can_report_lost_capture(client):
    sid = _start(client)
    _feed(client, sid, 1)
    res = client.post(f"/v1/live/sessions/{sid}/interrupt", json={"reason": "service_worker_restarted"})
    assert res.status_code == 200
    assert res.json()["live"]["status"] == "interrupted"
    assert res.json()["live"]["interrupted_reason"] == "service_worker_restarted"
    assert _chunk(client, sid, 2).status_code == 409


# 9/10. dashboard + panel read the same stored data ---------------------------------


def test_panel_and_dashboard_endpoints_return_same_results(tmp_path):
    c = _client(_settings(tmp_path, live_fixture_models=True), words=MANY_WORDS)
    sid = _start(c)
    _feed(c, sid, 6)
    c.post(f"/v1/live/sessions/{sid}/stop")
    panel = c.get(f"/v1/live/sessions/{sid}").json()["live"]
    dashboard = c.get(f"/v1/live/sessions/{sid}/timeline").json()["timeline"]
    assert dashboard["session_id"] == panel["session_id"] == sid
    assert dashboard["current_results"] == panel["results"]
    assert any(i["kind"] == "transcript" for i in dashboard["items"])


# retention + deletion + separation --------------------------------------------------


def test_retention_visible_and_audio_never_stored(settings, tmp_path):
    c = _client(settings)
    sid = _start(c)
    _feed(c, sid, 5)
    c.post(f"/v1/live/sessions/{sid}/stop")
    live = c.get(f"/v1/live/sessions/{sid}").json()["live"]
    assert live["retention"]["audio"] == "transient"
    assert live["retention"]["transcripts_and_results"] == "kept_until_deleted"
    assert c.get("/v1/live/retention").json()["retention"]["audio"] == "transient"
    assert c.get("/v1/live/sessions").json()["retention"]["audio"] == "transient"
    stored = [p for p in tmp_path.rglob("*") if p.is_file()]
    assert not [p for p in stored if p.suffix in {".wav", ".pcm", ".raw"}]
    assert max(p.stat().st_size for p in stored) < 1_000_000  # no raw PCM blobs in the db


def test_auto_retention_purges_old_closed_sessions_only(tmp_path):
    c = _client(_settings(tmp_path, live_retention_days=1.0))
    sid = _start(c)
    live = c.get(f"/v1/live/sessions/{sid}").json()["live"]
    assert live["retention"]["transcripts_and_results"] == "auto_delete"
    assert live["retention"]["expires_at"] is not None
    repo = c.app.state.live_service.repo
    assert repo.purge_older_than(1.0, now=time.time() + 5 * 86400) == []  # open sessions are kept
    c.post(f"/v1/live/sessions/{sid}/stop")
    assert repo.purge_older_than(1.0, now=time.time() + 5 * 86400) == [sid]
    assert c.get(f"/v1/live/sessions/{sid}").status_code == 404


def test_session_deletion(client):
    sid = _start(client)
    _feed(client, sid, 5)
    blocked = client.delete(f"/v1/live/sessions/{sid}")
    assert blocked.status_code == 409 and blocked.json()["error"]["code"] == "session_active"
    client.post(f"/v1/live/sessions/{sid}/stop")
    assert client.delete(f"/v1/live/sessions/{sid}").status_code == 200
    assert client.get(f"/v1/live/sessions/{sid}").status_code == 404
    assert client.get("/v1/live/sessions").json()["sessions"] == []
    repo = client.app.state.live_service.repo
    assert repo.list_segments(sid) == [] and repo.list_evidence(sid) == [] and repo.result_history(sid) == []
    assert client.delete(f"/v1/live/sessions/{sid}").status_code == 404


def test_sample_records_never_appear_in_real_listing(client):
    repo = client.app.state.live_service.repo
    repo.create_session(session_id="demo-1", stt_name=None, sample_rate=16000, origin="sample")
    sid = _start(client)
    ids = [s["session_id"] for s in client.get("/v1/live/sessions").json()["sessions"]]
    assert ids == [sid]
    assert [s["session_id"] for s in repo.list_sessions(origin="sample")] == ["demo-1"]


# video import ----------------------------------------------------------------------


def _stopped_session(tmp_path):
    c = _client(_settings(tmp_path, live_fixture_models=True), words=MANY_WORDS)
    sid = _start(c)
    _feed(c, sid, 6)
    c.post(f"/v1/live/sessions/{sid}/stop")
    return c, sid


def test_video_findings_join_timeline_without_overwriting_live_results(tmp_path):
    c, sid = _stopped_session(tmp_path)
    repo = c.app.state.live_service.repo
    live_before = c.get(f"/v1/live/sessions/{sid}").json()["live"]["results"]
    history_before = repo.result_history(sid)

    res = c.post(f"/v1/live/sessions/{sid}/video-findings", json={"analysis": VIDEO_ANALYSIS})
    assert res.status_code == 200, res.text
    assert res.json()["import"] == {"imported": 2, "recording_id": "rec-1", "aligned": False}

    assert c.get(f"/v1/live/sessions/{sid}").json()["live"]["results"] == live_before
    assert repo.result_history(sid) == history_before
    items = c.get(f"/v1/live/sessions/{sid}/timeline").json()["timeline"]["items"]
    sources = {i["source"] for i in items}
    assert sources == {"live", "video_import"}
    video = [i for i in items if i["source"] == "video_import"]
    assert {i["kind"] for i in video} == {"video_followup", "video_event"}
    assert all(i["aligned"] is False for i in video)  # recording time was not mapped to session time

    # Re-import replaces only that recording's video findings, never live data.
    c.post(f"/v1/live/sessions/{sid}/video-findings", json={"analysis": VIDEO_ANALYSIS, "offset_seconds": 1.5})
    items = c.get(f"/v1/live/sessions/{sid}/timeline").json()["timeline"]["items"]
    video = [i for i in items if i["source"] == "video_import"]
    assert len(video) == 2 and all(i["aligned"] for i in video)
    assert sorted(i["start_seconds"] for i in video) == [4.5, 3.5]  or sorted(i["start_seconds"] for i in video) == [3.5, 4.5]
    assert repo.result_history(sid) == history_before


def test_video_import_rejects_probability_bad_schema_and_active_session(tmp_path):
    c, sid = _stopped_session(tmp_path)
    bad = dict(VIDEO_ANALYSIS, ai_assistance_probability=0.9)
    assert c.post(f"/v1/live/sessions/{sid}/video-findings", json={"analysis": bad}).status_code == 400
    wrong = dict(VIDEO_ANALYSIS, schema="other.v1")
    assert c.post(f"/v1/live/sessions/{sid}/video-findings", json={"analysis": wrong}).json()["error"]["code"] == "invalid_schema"
    live_sid = _start(c)
    res = c.post(f"/v1/live/sessions/{live_sid}/video-findings", json={"analysis": VIDEO_ANALYSIS})
    assert res.status_code == 409
    assert c.post("/v1/live/sessions/nope/video-findings", json={"analysis": VIDEO_ANALYSIS}).status_code == 404
    assert c.app.state.live_service.repo.list_findings(sid) == []


# dashboard (separate origin) reads/deletes through the same API ---------------------


def test_dashboard_origin_can_read_and_delete_when_allowlisted(tmp_path):
    dash = "http://127.0.0.1:5173"
    c = _client(_settings(tmp_path, allowed_origins=("chrome-extension://test-extension-id", dash)))
    sid = _start(c)
    _feed(c, sid, 2)
    c.post(f"/v1/live/sessions/{sid}/stop")
    pre = c.options(
        f"/v1/live/sessions/{sid}",
        headers={"Origin": dash, "Access-Control-Request-Method": "DELETE"},
    )
    assert pre.status_code == 200 and "DELETE" in pre.headers["access-control-allow-methods"]
    got = c.get(f"/v1/live/sessions/{sid}/timeline", headers={"Origin": dash})
    assert got.status_code == 200 and got.headers["access-control-allow-origin"] == dash
    assert c.delete(f"/v1/live/sessions/{sid}", headers={"Origin": dash}).status_code == 200


def test_unlisted_origin_cannot_delete(client):
    sid = _start(client)
    client.post(f"/v1/live/sessions/{sid}/stop")
    res = client.delete(f"/v1/live/sessions/{sid}", headers={"Origin": "http://127.0.0.1:5173"})
    assert res.status_code == 403
    assert client.get(f"/v1/live/sessions/{sid}").status_code == 200


def test_payload_exposes_answers_with_measurements(settings):
    c = _client(settings, words=MANY_WORDS)
    sid = _start(c)
    _feed(c, sid, 6)
    live = c.get(f"/v1/live/sessions/{sid}").json()["live"]
    assert isinstance(live["answers"], list)
    stopped = c.post(f"/v1/live/sessions/{sid}/stop").json()["live"]
    assert stopped["answers"], "a stopped session with speech has at least one answer"
    a = stopped["answers"][0]
    assert a["complete"] is True  # stopped: candidate cannot still be speaking
    m = a["measurements"]
    assert m["word_count"] == a["word_count"] and "words_per_minute" in m
    assert m["self_comparison"]["status"] == "insufficient_baseline"
    # Survives a backend restart: computed from stored segments, not memory.
    again = _client(settings).get(f"/v1/live/sessions/{sid}").json()["live"]
    assert again["answers"] == stopped["answers"]


def test_payload_exposes_uncalibrated_signal_score(client):
    sid = _start(client)
    _feed(client, sid, 3)
    sig = client.get(f"/v1/live/sessions/{sid}").json()["live"]["signal_score"]
    assert sig["calibrated"] is False and sig["status"] == "waiting" and sig["current"] is None


def test_baseline_start_anchors_session_audio_time(client):
    sid = _start(client)
    _feed(client, sid, 3)
    before = client.get(f"/v1/live/sessions/{sid}").json()["live"]
    assert before["baseline"]["mode"] == "auto"
    assert before["baseline_started_seconds"] is None
    res = client.post(f"/v1/live/sessions/{sid}/baseline/start")
    assert res.status_code == 200
    live = res.json()["live"]
    assert live["baseline"]["mode"] == "anchored"
    assert live["baseline_started_seconds"] == live["session_audio_seconds"]
    # Survives stop + reload from SQLite.
    client.post(f"/v1/live/sessions/{sid}/stop")
    again = client.get(f"/v1/live/sessions/{sid}").json()["live"]
    assert again["baseline_started_seconds"] == live["baseline_started_seconds"]
    assert again["baseline"]["mode"] == "anchored"


def test_session_list_carries_signal_summary(settings):
    c = _client(settings, words=MANY_WORDS)
    sid = _start(c)
    _feed(c, sid, 6)
    c.post(f"/v1/live/sessions/{sid}/stop")
    row = c.get("/v1/live/sessions").json()["sessions"][0]
    assert set(row["signal"]) == {"answers", "scored", "flagged", "max_score", "scores"}
    assert row["signal"]["answers"] >= 1
