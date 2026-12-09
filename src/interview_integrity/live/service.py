"""Product-level live session persistence: the one place both UIs read from.

The floating Meet panel and the review dashboard both call ``LiveService.payload``
/ ``timeline`` through the same HTTP endpoints, so they always show the same stored
results. Capture state (in-memory ``LiveSession``) only supplies *live* fields
(STT status) for an open session; everything reviewable comes from SQLite.

Interrupted sessions
--------------------
If the backend restarts, the idle/TTL expiry fires, or a client reports a lost
capture, the session is marked ``interrupted`` (with a reason) and keeps all
transcript/evidence/results saved so far. Capture is **never** resumed: further
chunks are rejected with ``session_interrupted`` and the user must start a new
session explicitly (which gets a new session ID).
"""

from __future__ import annotations

import json
import time
from typing import Any

from .analysis import AnalysisScheduler, AnalysisTarget, build_results_view
from .answer_features import answers_view, baseline_summary
from .signal_score import session_signal, session_summary
from .repository import SessionRepository
from .session import LiveSession

VIDEO_SCHEMA = "followup_pattern.v1"
MAX_IMPORT_BYTES = 2_000_000

CLOSED_STATUSES = ("stopped", "interrupted")


class ServiceError(Exception):
    def __init__(self, code: str, message: str, status: int = 400) -> None:
        super().__init__(message)
        self.code = code
        self.message = message
        self.status = status


def retention_policy(retention_days: float | None) -> dict[str, Any]:
    return {
        "audio": "transient",
        "audio_note": "Raw audio is held in memory only while a window is transcribed; it is never written to disk.",
        "transcripts_and_results": "kept_until_deleted" if not retention_days else "auto_delete",
        "retention_days": retention_days,
        "note": (
            "Transcripts, evidence and results are stored on this machine until you delete the session."
            if not retention_days
            else f"Transcripts, evidence and results are deleted automatically {retention_days:g} days after a session starts, or earlier if you delete it."
        ),
    }


class LiveService:
    def __init__(
        self,
        repo: SessionRepository,
        scheduler: AnalysisScheduler,
        *,
        retention_days: float | None = None,
    ) -> None:
        self.repo = repo
        self.scheduler = scheduler
        self.targets: list[AnalysisTarget] = scheduler.targets
        self.retention_days = retention_days
        self._synced_final: dict[str, set[str]] = {}

    # ------------------------------------------------------------ lifecycle

    def recover_after_restart(self) -> list[str]:
        """Called once at startup: sessions left open by a crash/restart become interrupted."""
        ids = self.repo.mark_open_sessions_interrupted("backend_restarted")
        self.purge_expired()
        return ids

    def purge_expired(self) -> list[str]:
        if not self.retention_days:
            return []
        return self.repo.purge_older_than(self.retention_days)

    def on_started(self, session: LiveSession) -> None:
        self.repo.create_session(
            session_id=session.session_id, stt_name=session.stt_name, sample_rate=session.target_sample_rate
        )

    def start_baseline(self, session_id: str, live: LiveSession | None = None) -> dict[str, Any]:
        """Mark the current session-audio time as the start of baseline learning.

        Answers that began before this mark are excluded from the self-baseline pool
        (greetings / mic checks may still be filtered even without an anchor).
        """
        row = self.repo.session_row(session_id)
        if row is None:
            raise ServiceError("session_not_found", "Unknown session", 404)
        if row["status"] != "active":
            raise ServiceError(
                "session_not_active",
                "Baseline can only be started while the live session is active",
                409,
            )
        if live is None:
            raise ServiceError(
                "session_not_live",
                "Baseline start needs the in-memory live session (helper must still be capturing)",
                409,
            )
        if live.session_id != session_id:
            raise ServiceError("session_mismatch", "Live session id mismatch", 400)
        mark = round(float(live.session_audio_seconds), 3)
        live.baseline_started_seconds = mark
        self.repo.update_session(session_id, baseline_started_seconds=mark)
        return self.payload(session_id, live=live) or {}

    def sync(self, session: LiveSession) -> None:
        """Persist everything new since the last sync, then queue analysis (non-blocking)."""
        sid = session.session_id
        if self.repo.session_row(sid) is None:
            return
        self.repo.update_session(
            sid,
            stt_status=session.stt_status,
            stt_message=session.stt_message,
            audio_seconds=round(session.session_audio_seconds, 3),
            quality_warnings=list(session.quality_warnings),
            error_code=session.error_code,
            error_message=session.error_message,
        )
        done = self._synced_final.setdefault(sid, set())
        for seg in list(session.transcript_segments):
            if seg.id in done:
                continue
            self.repo.upsert_segment(
                sid,
                segment_id=seg.id,
                text=seg.text,
                start_seconds=seg.start_seconds,
                end_seconds=seg.end_seconds,
                is_final=seg.is_final,
                words=seg.words,
            )
            if seg.is_final:
                done.add(seg.id)
        summary = session.audio_feature_summary
        if summary and "window_start_seconds" in summary and "window_duration_seconds" in summary:
            start = float(summary["window_start_seconds"])
            self.repo.add_evidence(
                sid,
                kind="audio_window",
                window_start=start,
                window_end=round(start + float(summary["window_duration_seconds"]), 3),
                payload=dict(summary),
            )
        self.scheduler.submit(sid)

    def finish(self, session: LiveSession, *, wait_seconds: float = 5.0) -> None:
        """Mark a normally stopped session and let analysis catch up (capture already ended)."""
        sid = session.session_id
        self.sync(session)
        self.repo.update_session(sid, status="stopped", stopped_at=time.time())
        self._synced_final.pop(sid, None)
        self.scheduler.wait_idle(timeout=wait_seconds)

    def interrupt(self, session_id: str, reason: str) -> bool:
        row = self.repo.session_row(session_id)
        if row is None or row["status"] in CLOSED_STATUSES:
            return False
        self.repo.update_session(
            session_id, status="interrupted", interrupted_reason=reason, stopped_at=time.time()
        )
        self._synced_final.pop(session_id, None)
        return True

    def on_expired(self, session: LiveSession, reason: str) -> None:
        self.interrupt(session.session_id, reason)

    def delete(self, session_id: str) -> None:
        row = self.repo.session_row(session_id)
        if row is None:
            raise ServiceError("session_not_found", "Unknown session", 404)
        if row["status"] in ("active", "stopping"):
            raise ServiceError("session_active", "Stop the live session before deleting it", 409)
        self.repo.delete_session(session_id)
        self._synced_final.pop(session_id, None)

    # ------------------------------------------------------------ read models

    def _retention_for(self, row: dict[str, Any]) -> dict[str, Any]:
        policy = retention_policy(self.retention_days)
        policy["expires_at"] = (
            row["created_at"] + self.retention_days * 86400.0 if self.retention_days else None
        )
        return policy

    def payload(self, session_id: str, live: LiveSession | None = None) -> dict[str, Any] | None:
        """Stored view of a session (same shape for the panel and the dashboard)."""
        row = self.repo.session_row(session_id)
        if row is None:
            return None
        results = build_results_view(
            self.repo, self.targets, session_id, refreshing=self.scheduler.is_busy(session_id)
        )
        segments = self.repo.list_segments(session_id)
        evidence = self.repo.list_evidence(session_id)
        audio_windows = [e for e in evidence if e["kind"] == "audio_window"]
        open_ = live is not None and row["status"] == "active"
        baseline_started = (
            live.baseline_started_seconds
            if open_ and live is not None
            else row.get("baseline_started_seconds")
        )
        answers = answers_view(
            segments,
            now_seconds=live.session_audio_seconds if open_ else None,
            session_open=open_,
            baseline_started_seconds=baseline_started,
        )
        return {
            "session_id": session_id,
            "origin": row["origin"],
            "status": row["status"],
            "created_at": row["created_at"],
            "stopped_at": row["stopped_at"],
            "interrupted_reason": row["interrupted_reason"],
            # An interrupted session is reviewable only: capture is never resumed.
            "capture_resumable": False,
            "stt_name": row["stt_name"],
            "stt_status": live.stt_status if open_ else row["stt_status"],
            "stt_message": live.stt_message if open_ else row["stt_message"],
            "sample_rate": row["sample_rate"],
            "session_audio_seconds": round(live.session_audio_seconds, 3) if open_ else row["audio_seconds"],
            "next_expected_sequence": live.next_expected_sequence if open_ else None,
            "baseline_started_seconds": baseline_started,
            "baseline": baseline_summary(answers, baseline_started_seconds=baseline_started),
            "transcript_segments": segments,
            # Answers split by silence + within-answer delivery measurements, compared
            # with the candidate's own other answers. Measurements only, not a score.
            "answers": answers,
            # Uncalibrated 0-9 delivery signal for the panel gauge. Not a probability of AI use.
            "signal_score": session_signal(answers),
            "audio_feature_summary": audio_windows[-1]["payload"] if audio_windows else {},
            "evidence_history": evidence,
            "quality_warnings": (list(live.quality_warnings) if open_ else row["quality_warnings"]),
            "results": results,
            "analysis": {"refreshing": any(r.get("refreshing") for r in results)},
            "audio_research": _legacy(results, "audio"),
            "transcript_research": _legacy(results, "text"),
            "detection": {
                "status": "model_unavailable",
                "message": "Final detector is not integrated for live mode yet.",
                "confidence_status": "unavailable_not_calibrated",
            },
            "findings_count": len(self.repo.list_findings(session_id)),
            "retention": self._retention_for(row),
            "error_code": row["error_code"],
            "error_message": row["error_message"],
            "backend": {"connected": True},
        }

    def list_sessions(self) -> list[dict[str, Any]]:
        self.purge_expired()
        out = []
        for r in self.repo.list_sessions(origin="live"):
            out.append(
                {
                    "session_id": r["session_id"],
                    "origin": r["origin"],
                    "status": r["status"],
                    "created_at": r["created_at"],
                    "stopped_at": r["stopped_at"],
                    "interrupted_reason": r["interrupted_reason"],
                    "audio_seconds": r["audio_seconds"],
                    "final_segments": r["final_segments"],
                    "findings_count": r["finding_count"],
                    "retention": self._retention_for(r),
                    # Per-session score summary for the dashboard list (stopped sessions are
                    # scored with every answer complete).
                    "signal": session_summary(
                        session_signal(
                            answers_view(
                                self.repo.list_segments(r["session_id"]),
                                now_seconds=None,
                                session_open=False,
                                baseline_started_seconds=r.get("baseline_started_seconds"),
                            )
                        )
                    ),
                }
            )
        return out

    def timeline(self, session_id: str) -> dict[str, Any] | None:
        """Live transcript/evidence/results and imported video findings on one time axis.

        Items keep their ``source`` ("live" | "video_import") so video findings are
        visibly separate from, and never overwrite, the original live results.
        """
        base = self.payload(session_id)
        if base is None:
            return None
        items: list[dict[str, Any]] = []
        for s in base["transcript_segments"]:
            items.append(
                {"source": "live", "kind": "transcript", "start_seconds": s["start_seconds"],
                 "end_seconds": s["end_seconds"], "aligned": True, "data": s}
            )
        for e in base["evidence_history"]:
            items.append(
                {"source": "live", "kind": e["kind"], "start_seconds": e["window_start_seconds"],
                 "end_seconds": e["window_end_seconds"], "aligned": True, "data": e["payload"]}
            )
        for r in self.repo.result_history(session_id):
            items.append(
                {"source": "live", "kind": "result", "start_seconds": r["window_start_seconds"],
                 "end_seconds": r["window_end_seconds"], "aligned": True, "data": r}
            )
        for f in self.repo.list_findings(session_id):
            offset = f["offset_seconds"]
            ws, we = f["window_start_seconds"], f["window_end_seconds"]
            items.append(
                {
                    "source": f["source"],
                    "kind": f["kind"],
                    "start_seconds": None if ws is None else ws + (offset or 0.0),
                    "end_seconds": None if we is None else we + (offset or 0.0),
                    # False: recording time was not mapped onto session time by the importer.
                    "aligned": offset is not None,
                    "data": f,
                }
            )
        items.sort(key=lambda i: (i["start_seconds"] is None, i["start_seconds"] or 0.0, i["source"]))
        return {
            "session_id": session_id,
            "status": base["status"],
            "current_results": base["results"],
            "items": items,
            "retention": base["retention"],
        }

    # ------------------------------------------------------------ video import

    def import_video_findings(
        self, session_id: str, analysis: dict[str, Any], *, offset_seconds: float | None = None
    ) -> dict[str, Any]:
        row = self.repo.session_row(session_id)
        if row is None:
            raise ServiceError("session_not_found", "Unknown session", 404)
        if row["status"] in ("active", "stopping"):
            raise ServiceError("session_active", "Import video findings after the live session has ended", 409)
        if len(json.dumps(analysis)) > MAX_IMPORT_BYTES:
            raise ServiceError("payload_too_large", "Video analysis file is too large", 413)
        if not isinstance(analysis, dict) or analysis.get("schema") != VIDEO_SCHEMA:
            raise ServiceError("invalid_schema", f'Expected schema "{VIDEO_SCHEMA}"')
        if analysis.get("ai_assistance_probability") is not None:
            raise ServiceError("invalid_analysis", "Analysis must not contain an AI-assistance probability")
        recording = str(analysis.get("recording_id") or "").strip()
        if not recording:
            raise ServiceError("invalid_analysis", "recording_id is missing")
        answers = analysis.get("answers")
        if not isinstance(answers, list) or not answers:
            raise ServiceError("invalid_analysis", "Analysis has no answers")

        findings: list[dict[str, Any]] = []
        for i, ans in enumerate(answers):
            fp = ans.get("followup_pattern") if isinstance(ans, dict) else None
            if not isinstance(fp, dict) or fp.get("status") not in (
                "suggest_followup", "no_pattern", "insufficient_evidence",
            ):
                raise ServiceError("invalid_analysis", f"Answer {i + 1} has no valid followup_pattern")
            if fp.get("ai_assistance_probability") is not None:
                raise ServiceError("invalid_analysis", "Analysis must not contain an AI-assistance probability")
            brief_ok = fp.get("reviewer_brief_status") == "accepted"
            findings.append(
                {
                    "kind": "video_followup",
                    "question_id": str(ans.get("question_id") or f"q{i + 1}"),
                    "status": fp["status"],
                    "window_start_seconds": _num(ans.get("answer_start")),
                    "window_end_seconds": _num(ans.get("answer_end")),
                    "time_base": "recording",
                    "offset_seconds": offset_seconds,
                    "payload": {
                        "question_text": ans.get("question_text"),
                        "conditions": fp.get("conditions") or [],
                        "evidence_signals": ans.get("evidence_signals") or [],
                        "reviewer_brief": fp.get("reviewer_brief") if brief_ok else None,
                        "reviewer_brief_status": fp.get("reviewer_brief_status", "not_requested"),
                        "recording_id": recording,
                    },
                }
            )
        visual = analysis.get("visual") if isinstance(analysis.get("visual"), dict) else {}
        for ev in visual.get("events") or []:
            if isinstance(ev, dict) and _num(ev.get("end_s")) is not None and _num(ev.get("start_s")) is not None:
                findings.append(
                    {
                        "kind": "video_event",
                        "status": str(ev.get("type") or "event"),
                        "window_start_seconds": _num(ev.get("start_s")),
                        "window_end_seconds": _num(ev.get("end_s")),
                        "time_base": "recording",
                        "offset_seconds": offset_seconds,
                        "payload": {"type": ev.get("type"), "recording_id": recording},
                    }
                )
        # Re-importing the same recording replaces only that recording's findings.
        count = self.repo.replace_findings(session_id, f"video:{recording}", findings)
        return {"imported": count, "recording_id": recording, "aligned": offset_seconds is not None}


def _num(v: Any) -> float | None:
    return float(v) if isinstance(v, (int, float)) and not isinstance(v, bool) else None


def _legacy(results: list[dict[str, Any]], modality: str) -> dict[str, Any] | None:
    """Back-compat shape for older clients; same data as ``results``."""
    r = next((x for x in results if x["modality"] == modality), None)
    if r is None:
        return None
    return {
        "model_id": r["model_id"],
        "research_target": r["target"],
        "status": r["status"],
        "label": r["label"],
        "evidence": r["evidence"],
        "raw_score": r["raw_score"],
        "is_cheating_probability": False,
        "stale": r["stale"],
    }
