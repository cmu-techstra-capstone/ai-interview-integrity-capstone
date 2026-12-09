"""FastAPI application factory for localhost offline + live audio analysis."""

from __future__ import annotations

import logging
import tempfile
from pathlib import Path
from typing import Any

from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from ..live.analysis import AnalysisScheduler, default_targets
from ..live.pcm import PcmError, decode_pcm_s16le_base64
from ..live.processor import LiveProcessor, LiveProcessorConfig
from ..live.repository import SessionRepository
from ..live.stream_manager import LiveStreamManager
from ..live.service import LiveService, ServiceError, retention_policy
from ..live.session import LiveSession, LiveSessionError
from ..live.store import LiveSessionStore, LiveStoreConfig
from ..pipeline import PipelineConfig
from ..services import analyze_offline_recording
from .config import ApiSettings
from .paths import PathValidationError, resolve_authorized_file
from .schemas import (
    AnalyzeOfflineRequest,
    HealthResponse,
    LiveChunkRequest,
    LiveInterruptRequest,
    LiveSessionStartRequest,
    VideoFindingsRequest,
)
from .security import LoopbackHostMiddleware, OriginGuardMiddleware, client_error

log = logging.getLogger(__name__)


def create_app(settings: ApiSettings | None = None) -> FastAPI:
    settings = settings or ApiSettings.from_env()

    live_store = LiveSessionStore(
        LiveStoreConfig(
            max_sessions=settings.live_max_sessions,
            session_ttl_seconds=settings.live_session_ttl_seconds,
            idle_ttl_seconds=settings.live_idle_ttl_seconds,
            max_chunk_bytes=settings.live_max_chunk_bytes,
            max_session_bytes=settings.live_max_session_bytes,
            max_session_seconds=settings.live_max_session_seconds,
            target_sample_rate=16000,
        )
    )
    live_processor = LiveProcessor(
        config=LiveProcessorConfig(default_stt_name=settings.live_default_stt)
    )
    live_repo = SessionRepository(settings.live_db_path)
    live_scheduler = AnalysisScheduler(
        live_repo, default_targets(use_fixtures=settings.live_fixture_models)
    )
    live_streams: LiveStreamManager | None = None
    if settings.live_transcription_mode == "stream":
        live_streams = LiveStreamManager(
            streaming_name=settings.live_streaming_stt,
            queue_seconds=settings.live_stream_queue_seconds,
            on_segment_for=lambda session: _segment_sink(live_repo, session),
        )

    live_service = LiveService(
        live_repo, live_scheduler, retention_days=settings.live_retention_days
    )
    # Sessions left open by a crash/restart become reviewable "interrupted" sessions;
    # capture is never silently resumed.
    live_service.recover_after_restart()
    live_store.on_expire = live_service.on_expired

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        yield
        store: LiveSessionStore = app.state.live_store
        store.clear_all()  # marks any still-open session interrupted (backend_shutdown)
        streams: LiveStreamManager | None = app.state.live_streams
        if streams is not None:
            streams.shutdown()
        live_scheduler.shutdown()

    app = FastAPI(
        title="Interview Integrity Local API",
        version="0.2.0",
        description=(
            "Localhost-only development API for offline interview analysis and "
            "bounded live Meet tab-audio chunks. Not a public service."
        ),
        docs_url="/docs",
        openapi_url="/openapi.json",
        redoc_url=None,
        lifespan=lifespan,
    )
    app.state.api_settings = settings
    app.state.live_store = live_store
    app.state.live_processor = live_processor
    app.state.live_service = live_service
    app.state.live_streams = live_streams

    if settings.allowed_origins:
        app.add_middleware(
            CORSMiddleware,
            allow_origins=list(settings.allowed_origins),
            allow_credentials=False,
            allow_methods=["GET", "POST", "DELETE", "OPTIONS"],
            allow_headers=["Content-Type", "Accept"],
            max_age=600,
        )

    app.add_middleware(OriginGuardMiddleware, settings=settings)
    app.add_middleware(LoopbackHostMiddleware, settings=settings)

    @app.get("/health", response_model=HealthResponse)
    def health() -> HealthResponse:
        root = Path(settings.recordings_dir)
        store: LiveSessionStore = app.state.live_store
        return HealthResponse(
            recordings_dir_configured=root.is_dir(),
            allowed_origins_configured=bool(settings.allowed_origins),
            live_sessions_active=store.active_count(),
            live_audio_enabled=True,
        )

    @app.post("/v1/analyze-offline")
    def analyze_offline(body: AnalyzeOfflineRequest, request: Request) -> JSONResponse:
        del request
        log.info(
            "analyze-offline request recording=%s metadata=%s transcript=%s stt=%s",
            body.recording_relpath,
            body.metadata_relpath,
            "set" if body.transcript_relpath else "none",
            body.stt or "none",
        )
        try:
            video = resolve_authorized_file(
                settings,
                body.recording_relpath,
                field="recording_relpath",
                allowed_suffixes=settings.allowed_video_suffixes,
            )
            metadata = resolve_authorized_file(
                settings,
                body.metadata_relpath,
                field="metadata_relpath",
                allowed_suffixes=(".json",),
            )
            transcript: Path | None = None
            if body.transcript_relpath:
                transcript = resolve_authorized_file(
                    settings,
                    body.transcript_relpath,
                    field="transcript_relpath",
                    allowed_suffixes=(".json", ".txt"),
                )
        except PathValidationError as exc:
            status = 404 if exc.code == "file_not_found" else 400
            return client_error(exc.code, exc.message, status_code=status)

        with tempfile.TemporaryDirectory(prefix="iic-api-") as tmp:
            tmp_path = Path(tmp)
            interim = tmp_path / "interim"
            out = tmp_path / "out"
            interim.mkdir()
            out.mkdir()
            try:
                result = analyze_offline_recording(
                    video,
                    metadata,
                    transcript=transcript,
                    stt=body.stt,
                    out_dir=out,
                    config=PipelineConfig(interim_dir=interim),
                    write_outputs=False,
                )
            except Exception:  # noqa: BLE001 — never leak internals to clients
                log.exception("analyze-offline unexpected failure")
                return client_error(
                    "internal_error",
                    "Analysis failed due to an internal server error",
                    status_code=500,
                )

        if result.analysis_document is None:
            return client_error("analysis_unavailable", "Analysis document was not produced", status_code=500)

        document: dict[str, Any] = result.to_analysis_dict()
        document = _sanitize_document_for_client(document)

        if result.processing_error:
            return JSONResponse(
                status_code=422,
                content={
                    "ok": False,
                    "error": {"code": "processing_failed", "message": "Offline processing failed"},
                    "analysis": document,
                },
            )

        return JSONResponse(status_code=200, content={"ok": True, "analysis": document})

    def _service() -> LiveService:
        return app.state.live_service

    def _service_error(exc: ServiceError) -> JSONResponse:
        return client_error(exc.code, exc.message, status_code=exc.status)

    def _closed_session_error(session_id: str) -> JSONResponse | None:
        """Persisted-but-not-capturing sessions reject audio instead of silently resuming."""
        row = _service().repo.session_row(session_id)
        if row is None:
            return None
        code = "session_interrupted" if row["status"] == "interrupted" else "session_not_active"
        return client_error(
            code,
            "This live session is closed and cannot accept audio. Start a new session to capture again.",
            status_code=409,
        )

    @app.get("/v1/live/retention")
    def live_retention() -> JSONResponse:
        return JSONResponse(
            status_code=200,
            content={"ok": True, "retention": retention_policy(settings.live_retention_days)},
        )

    @app.get("/v1/live/sessions")
    def live_list() -> JSONResponse:
        return JSONResponse(
            status_code=200,
            content={
                "ok": True,
                "sessions": _service().list_sessions(),
                "retention": retention_policy(settings.live_retention_days),
            },
        )

    @app.post("/v1/live/sessions")
    def live_start(body: LiveSessionStartRequest) -> JSONResponse:
        store: LiveSessionStore = app.state.live_store
        if not body.consent_confirmed:
            return client_error("consent_required", "Consent must be confirmed before live audio", status_code=400)
        if not body.meet_tab_confirmed:
            return client_error(
                "meet_tab_required",
                "Live sessions require an authorized Google Meet tab affirmation",
                status_code=400,
            )
        try:
            session = LiveSession.create(
                consent_confirmed=True,
                stt_name=body.stt or settings.live_default_stt,
                target_sample_rate=store.config.target_sample_rate,
            )
            store.create(session)
        except LiveSessionError as exc:
            return client_error(exc.code, exc.message, status_code=409 if exc.code == "too_many_sessions" else 400)
        _service().on_started(session)

        log.info("live session started id=%s stt=%s", session.session_id, session.stt_name)
        payload = _service().payload(session.session_id, live=session)
        return JSONResponse(status_code=200, content={"ok": True, "live": payload})

    @app.post("/v1/live/sessions/{session_id}/chunks")
    def live_chunk(session_id: str, body: LiveChunkRequest) -> JSONResponse:
        store: LiveSessionStore = app.state.live_store
        processor: LiveProcessor = app.state.live_processor
        try:
            try:
                session = store.get(session_id)
            except LiveSessionError as exc:
                closed = _closed_session_error(session_id) if exc.code == "session_not_found" else None
                if closed is not None:
                    return closed
                raise
            chunk = decode_pcm_s16le_base64(
                body.pcm_base64,
                sample_rate=body.sample_rate,
                channels=body.channels,
                max_bytes=store.config.max_chunk_bytes,
            )
            if body.duration_ms is not None and abs(body.duration_ms - chunk.duration_ms) > 750:
                # Informational mismatch — reject only extreme lies about duration.
                return client_error(
                    "duration_mismatch",
                    "Declared duration_ms does not match PCM length",
                    status_code=400,
                )
            session.accept_chunk(
                sequence=body.sequence,
                chunk=chunk,
                max_session_bytes=store.config.max_session_bytes,
                client_rel_start_ms=body.client_rel_start_ms,
                max_session_seconds=store.config.max_session_seconds,
            )
            streams: LiveStreamManager | None = app.state.live_streams
            if streams is not None:
                # Streaming mode: hand the PCM to the session's worker and return.
                # Transcription and its persistence happen off this request.
                streams.submit(session, chunk.samples)
                # The worker owns the transcript, so drop the audio we just copied
                # instead of accumulating a second buffer for windowed inference.
                session.trim_buffer_tail(0, bytes_per_second=session.target_sample_rate * 2)
            else:
                # Window mode (default): batch inference inline, research analysis
                # is still queued in the background.
                processor.process_after_chunk(session, force=False, build=False)
            _service().sync(session)
            live = _service().payload(session_id, live=session)
        except LiveSessionError as exc:
            status = 404 if exc.code == "session_not_found" else 409 if "sequence" in exc.code or exc.code == "duplicate_sequence" else 400
            if exc.code == "unexpected_sequence":
                status = 409
            return client_error(exc.code, exc.message, status_code=status)
        except PcmError as exc:
            return client_error("invalid_audio", str(exc), status_code=400)
        except Exception:  # noqa: BLE001
            log.exception("live chunk processing failed")
            return client_error("internal_error", "Live chunk processing failed", status_code=500)

        # Never log PCM or transcript text.
        log.info(
            "live chunk accepted session=%s seq=%s bytes=%s",
            session_id,
            body.sequence,
            len(chunk.samples),
        )
        return JSONResponse(status_code=200, content={"ok": True, "live": live})

    @app.get("/v1/live/sessions/{session_id}")
    def live_get(session_id: str) -> JSONResponse:
        store: LiveSessionStore = app.state.live_store
        try:
            session: LiveSession | None = store.get(session_id)
        except LiveSessionError:
            session = None
        live = _service().payload(session_id, live=session)
        if live is None:
            return client_error("session_not_found", "Unknown live session", status_code=404)
        return JSONResponse(status_code=200, content={"ok": True, "live": live})

    @app.post("/v1/live/sessions/{session_id}/baseline/start")
    def live_baseline_start(session_id: str) -> JSONResponse:
        """Anchor baseline learning at the current session-audio time (interviewer control)."""
        store: LiveSessionStore = app.state.live_store
        try:
            session = store.get(session_id)
        except LiveSessionError as exc:
            return client_error(exc.code, exc.message, status_code=404 if exc.code == "session_not_found" else 400)
        try:
            live = _service().start_baseline(session_id, live=session)
        except ServiceError as exc:
            return _service_error(exc)
        log.info(
            "live baseline started id=%s at=%.3fs",
            session_id,
            float(live.get("baseline_started_seconds") or 0.0),
        )
        return JSONResponse(status_code=200, content={"ok": True, "live": live})

    @app.get("/v1/live/sessions/{session_id}/timeline")
    def live_timeline(session_id: str) -> JSONResponse:
        timeline = _service().timeline(session_id)
        if timeline is None:
            return client_error("session_not_found", "Unknown live session", status_code=404)
        return JSONResponse(status_code=200, content={"ok": True, "timeline": timeline})

    @app.post("/v1/live/sessions/{session_id}/stop")
    def live_stop(session_id: str) -> JSONResponse:
        store: LiveSessionStore = app.state.live_store
        processor: LiveProcessor = app.state.live_processor
        try:
            try:
                session = store.get(session_id)
            except LiveSessionError as exc:
                # Stopping an already-closed session is idempotent and returns what was saved.
                existing = _service().payload(session_id)
                if exc.code == "session_not_found" and existing is not None:
                    return JSONResponse(status_code=200, content={"ok": True, "live": existing})
                raise
            # Final flush before buffers are cleared.
            streams: LiveStreamManager | None = app.state.live_streams
            if streams is not None:
                streams.finish(session_id)
            else:
                processor.process_after_chunk(session, force=True, build=False)
            _service().finish(session)
            store.stop(session_id)
            live = _service().payload(session_id)
        except LiveSessionError as exc:
            return client_error(exc.code, exc.message, status_code=404 if exc.code == "session_not_found" else 400)
        log.info("live session stopped id=%s", session_id)
        return JSONResponse(status_code=200, content={"ok": True, "live": live})

    @app.post("/v1/live/sessions/{session_id}/interrupt")
    def live_interrupt(session_id: str, body: LiveInterruptRequest) -> JSONResponse:
        """Client reports lost capture (SW restart, tab closed). Keeps results; never resumes."""
        store: LiveSessionStore = app.state.live_store
        try:
            store.stop(session_id)
        except LiveSessionError:
            pass
        streams: LiveStreamManager | None = app.state.live_streams
        if streams is not None:
            streams.finish(session_id, timeout=2.0)
        _service().interrupt(session_id, body.reason)
        live = _service().payload(session_id)
        if live is None:
            return client_error("session_not_found", "Unknown live session", status_code=404)
        return JSONResponse(status_code=200, content={"ok": True, "live": live})

    @app.delete("/v1/live/sessions/{session_id}")
    def live_delete(session_id: str) -> JSONResponse:
        try:
            _service().delete(session_id)
        except ServiceError as exc:
            return _service_error(exc)
        log.info("live session deleted id=%s", session_id)
        return JSONResponse(status_code=200, content={"ok": True, "deleted": session_id})

    @app.post("/v1/live/sessions/{session_id}/video-findings")
    def live_video_findings(session_id: str, body: VideoFindingsRequest) -> JSONResponse:
        try:
            summary = _service().import_video_findings(
                session_id, body.analysis, offset_seconds=body.offset_seconds
            )
        except ServiceError as exc:
            return _service_error(exc)
        return JSONResponse(status_code=200, content={"ok": True, "import": summary})

    return app


def _segment_sink(repo: SessionRepository, session):
    """Persist streamed segments, reusing one id per utterance so revisions update."""
    from ..live.session import TranscriptUpdate

    def on_segment(segment_id, text, start, end, is_final, words):
        repo.upsert_segment(
            session.session_id, segment_id=segment_id, text=text,
            start_seconds=start, end_seconds=end, is_final=is_final, words=words,
        )
        for index, existing in enumerate(session.transcript_segments):
            if existing.id == segment_id:
                session.transcript_segments[index] = TranscriptUpdate(
                    id=segment_id, text=text, start_seconds=start, end_seconds=end,
                    is_final=is_final, words=list(words),
                )
                break
        else:
            session.transcript_segments.append(
                TranscriptUpdate(id=segment_id, text=text, start_seconds=start,
                                 end_seconds=end, is_final=is_final, words=list(words))
            )
        if is_final:
            session.finalized_text = (session.finalized_text + " " + text).strip()

    return on_segment


def _sanitize_document_for_client(document: dict[str, Any]) -> dict[str, Any]:
    """Remove absolute paths from client-facing analysis JSON."""
    out = dict(document)
    prov = dict(out.get("provenance") or {})
    for key in ("video_path", "metadata_ref", "transcript_path"):
        if key in prov and prov[key]:
            prov[key] = Path(str(prov[key])).name
    out["provenance"] = prov

    answers = []
    for answer in out.get("answers") or []:
        row = dict(answer)
        sample = dict(row.get("sample_row") or {})
        for key in ("video_reference", "audio_reference", "transcript_path"):
            if key in sample and sample[key]:
                sample[key] = Path(str(sample[key])).name
        row["sample_row"] = sample
        answers.append(row)
    out["answers"] = answers
    return out
