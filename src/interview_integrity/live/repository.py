"""Durable live-session storage (stdlib SQLite; no extra dependency).

What is persisted: session metadata, transcript segments, audio-window evidence,
analysis results (append-only history) and imported video findings.
What is **never** persisted: raw audio / PCM. Audio stays in the in-memory
``LiveSession`` buffer and is dropped as soon as a window has been transcribed.

Writes are incremental (one small transaction per update) so a crash, reload or
backend restart loses at most the in-flight window.
"""

from __future__ import annotations

import json
import sqlite3
import threading
import time
from pathlib import Path
from typing import Any, Iterable

from ..datasets.schema import UNKNOWN_SPEAKER

SCHEMA_VERSION = 1

# Real interviews are origin="live"; "sample" exists only so demo/sample records
# can be stored without ever mixing into the default (real) listing.
ORIGINS = ("live", "sample")
OPEN_STATUSES = ("active", "stopping")

_DDL = """
CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS sessions (
    session_id TEXT PRIMARY KEY,
    origin TEXT NOT NULL DEFAULT 'live' CHECK (origin IN ('live','sample')),
    status TEXT NOT NULL,
    created_at REAL NOT NULL,
    updated_at REAL NOT NULL,
    stopped_at REAL,
    interrupted_reason TEXT,
    stt_name TEXT,
    stt_status TEXT,
    stt_message TEXT,
    sample_rate INTEGER,
    audio_seconds REAL NOT NULL DEFAULT 0,
    audio_revision INTEGER NOT NULL DEFAULT 0,
    text_revision INTEGER NOT NULL DEFAULT 0,
    quality_warnings TEXT NOT NULL DEFAULT '[]',
    error_code TEXT,
    error_message TEXT,
    baseline_started_seconds REAL
);
CREATE TABLE IF NOT EXISTS segments (
    session_id TEXT NOT NULL REFERENCES sessions(session_id) ON DELETE CASCADE,
    segment_id TEXT NOT NULL,
    -- Monotonic per-session insertion order. Transcript order MUST come from this and
    -- never from start_s: inferred timestamps can tie (or be wrong), and segment_id is
    -- a random uuid, so ordering by those scrambled the served transcript.
    ordinal INTEGER NOT NULL DEFAULT 0,
    text TEXT NOT NULL,
    start_s REAL NOT NULL,
    end_s REAL NOT NULL,
    is_final INTEGER NOT NULL,
    speaker TEXT,
    words TEXT NOT NULL DEFAULT '[]',
    updated_at REAL NOT NULL,
    PRIMARY KEY (session_id, segment_id)
);
CREATE TABLE IF NOT EXISTS evidence (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id TEXT NOT NULL REFERENCES sessions(session_id) ON DELETE CASCADE,
    kind TEXT NOT NULL,
    window_start REAL NOT NULL,
    window_end REAL NOT NULL,
    payload TEXT NOT NULL,
    created_at REAL NOT NULL,
    UNIQUE (session_id, kind, window_start, window_end)
);
CREATE TABLE IF NOT EXISTS results (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id TEXT NOT NULL REFERENCES sessions(session_id) ON DELETE CASCADE,
    modality TEXT NOT NULL,
    target TEXT NOT NULL,
    status TEXT NOT NULL,
    label TEXT,
    evidence TEXT NOT NULL,
    model_id TEXT NOT NULL,
    model_version TEXT,
    window_start REAL,
    window_end REAL,
    input_revision INTEGER NOT NULL,
    is_fixture INTEGER NOT NULL DEFAULT 0,
    -- 1 only when the score came from a real trained artifact on disk. Persisting this
    -- is what stops a fixture result being shown later as a model prediction.
    used_real_artifact INTEGER NOT NULL DEFAULT 0,
    score_type TEXT,
    raw_score REAL,
    created_at REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_results_session ON results(session_id, modality, id);
CREATE TABLE IF NOT EXISTS findings (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id TEXT NOT NULL REFERENCES sessions(session_id) ON DELETE CASCADE,
    import_key TEXT NOT NULL,
    source TEXT NOT NULL,
    kind TEXT NOT NULL,
    question_id TEXT,
    status TEXT NOT NULL,
    window_start REAL,
    window_end REAL,
    time_base TEXT NOT NULL,
    offset_seconds REAL,
    payload TEXT NOT NULL,
    created_at REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_findings_session ON findings(session_id, import_key);
"""


class RepositoryError(Exception):
    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code
        self.message = message


def _migrate(db: sqlite3.Connection) -> None:
    """Additive migrations for dev databases created by an earlier build."""
    rcols = {r["name"] for r in db.execute("PRAGMA table_info(results)")}
    if rcols and "used_real_artifact" not in rcols:
        db.execute("ALTER TABLE results ADD COLUMN used_real_artifact INTEGER NOT NULL DEFAULT 0")
    if rcols and "score_type" not in rcols:
        db.execute("ALTER TABLE results ADD COLUMN score_type TEXT")

    scols = {r["name"] for r in db.execute("PRAGMA table_info(sessions)")}
    if scols and "baseline_started_seconds" not in scols:
        db.execute("ALTER TABLE sessions ADD COLUMN baseline_started_seconds REAL")

    cols = {r["name"] for r in db.execute("PRAGMA table_info(segments)")}
    if cols and "ordinal" not in cols:
        db.execute("ALTER TABLE segments ADD COLUMN ordinal INTEGER NOT NULL DEFAULT 0")
        # Backfill a deterministic order for rows that predate the column.
        db.execute(
            "UPDATE segments SET ordinal = (SELECT COUNT(*) FROM segments s2 "
            "WHERE s2.session_id = segments.session_id AND "
            "(s2.updated_at < segments.updated_at OR "
            "(s2.updated_at = segments.updated_at AND s2.segment_id <= segments.segment_id)))"
        )


def _j(value: Any) -> str:
    return json.dumps(value, separators=(",", ":"), sort_keys=True)


class SessionRepository:
    """Thread-safe SQLite repository. ``path=None`` keeps an in-memory database."""

    def __init__(self, path: Path | str | None = None) -> None:
        self.path = Path(path) if path else None
        if self.path is not None:
            self.path.parent.mkdir(parents=True, exist_ok=True)
        target = str(self.path) if self.path is not None else ":memory:"
        self._db = sqlite3.connect(target, check_same_thread=False, isolation_level=None)
        self._db.row_factory = sqlite3.Row
        self._lock = threading.RLock()
        with self._lock:
            self._db.execute("PRAGMA foreign_keys = ON")
            if self.path is not None:
                self._db.execute("PRAGMA journal_mode = WAL")
                self._db.execute("PRAGMA synchronous = NORMAL")
            self._db.executescript(_DDL)
            _migrate(self._db)
            self._db.execute(
                "INSERT OR IGNORE INTO meta(key, value) VALUES('schema_version', ?)",
                (str(SCHEMA_VERSION),),
            )

    def close(self) -> None:
        with self._lock:
            self._db.close()

    # ------------------------------------------------------------------ sessions

    def create_session(
        self,
        *,
        session_id: str,
        stt_name: str | None,
        sample_rate: int,
        origin: str = "live",
        now: float | None = None,
    ) -> None:
        if origin not in ORIGINS:
            raise RepositoryError("invalid_origin", f"origin must be one of {ORIGINS}")
        ts = time.time() if now is None else now
        with self._lock:
            self._db.execute(
                "INSERT INTO sessions(session_id, origin, status, created_at, updated_at, stt_name, "
                "stt_status, sample_rate) VALUES(?,?,?,?,?,?,?,?)",
                (session_id, origin, "active", ts, ts, stt_name, "idle", sample_rate),
            )

    def session_row(self, session_id: str) -> dict[str, Any] | None:
        with self._lock:
            row = self._db.execute("SELECT * FROM sessions WHERE session_id=?", (session_id,)).fetchone()
        if row is None:
            return None
        out = dict(row)
        out["quality_warnings"] = json.loads(out["quality_warnings"] or "[]")
        return out

    def update_session(self, session_id: str, **fields: Any) -> None:
        allowed = {
            "status", "stopped_at", "interrupted_reason", "stt_status", "stt_message",
            "audio_seconds", "quality_warnings", "error_code", "error_message",
            "baseline_started_seconds",
        }
        bad = set(fields) - allowed
        if bad:
            raise RepositoryError("invalid_field", f"cannot update {sorted(bad)}")
        if "quality_warnings" in fields:
            fields["quality_warnings"] = _j(fields["quality_warnings"])
        fields["updated_at"] = time.time()
        cols = ", ".join(f"{k}=?" for k in fields)
        with self._lock:
            self._db.execute(f"UPDATE sessions SET {cols} WHERE session_id=?", (*fields.values(), session_id))

    def list_sessions(self, *, origin: str = "live") -> list[dict[str, Any]]:
        with self._lock:
            rows = self._db.execute(
                "SELECT s.*, "
                "(SELECT COUNT(*) FROM segments g WHERE g.session_id=s.session_id AND g.is_final=1) AS final_segments, "
                "(SELECT COUNT(*) FROM findings f WHERE f.session_id=s.session_id) AS finding_count "
                "FROM sessions s WHERE s.origin=? ORDER BY s.created_at DESC",
                (origin,),
            ).fetchall()
        out = []
        for row in rows:
            d = dict(row)
            d["quality_warnings"] = json.loads(d["quality_warnings"] or "[]")
            out.append(d)
        return out

    def mark_open_sessions_interrupted(self, reason: str) -> list[str]:
        """Close sessions left open by a crash/restart. Capture is never resumed."""
        now = time.time()
        with self._lock:
            ids = [
                r["session_id"]
                for r in self._db.execute(
                    "SELECT session_id FROM sessions WHERE status IN ('active','stopping')"
                )
            ]
            self._db.execute(
                "UPDATE sessions SET status='interrupted', interrupted_reason=?, stopped_at=?, updated_at=? "
                "WHERE status IN ('active','stopping')",
                (reason, now, now),
            )
        return ids

    def delete_session(self, session_id: str) -> bool:
        with self._lock:
            cur = self._db.execute("DELETE FROM sessions WHERE session_id=?", (session_id,))
            return cur.rowcount > 0

    def purge_older_than(self, days: float, *, now: float | None = None) -> list[str]:
        """Delete closed sessions older than ``days``. Open sessions are never purged."""
        cutoff = (time.time() if now is None else now) - days * 86400.0
        with self._lock:
            ids = [
                r["session_id"]
                for r in self._db.execute(
                    "SELECT session_id FROM sessions WHERE created_at < ? AND status NOT IN ('active','stopping')",
                    (cutoff,),
                )
            ]
            for sid in ids:
                self._db.execute("DELETE FROM sessions WHERE session_id=?", (sid,))
        return ids

    # ------------------------------------------------------------------ transcript

    def upsert_segment(
        self,
        session_id: str,
        *,
        segment_id: str,
        text: str,
        start_seconds: float,
        end_seconds: float,
        is_final: bool,
        speaker: str | None = UNKNOWN_SPEAKER,
        words: Iterable[dict[str, Any]] = (),
    ) -> bool:
        """Insert/update one segment idempotently. Returns True if stored content changed.

        * Same ``segment_id`` replaces a partial with newer partial/final text.
        * A final is never downgraded by a late/duplicate partial.
        * A final re-delivered under a new id with identical window+text is dropped.
        * Only a change to *final* text bumps ``text_revision`` (partials never
          invalidate text analysis).
        """
        text = (text or "").strip()
        if not text:
            return False
        now = time.time()
        with self._lock:
            existing = self._db.execute(
                "SELECT text, is_final, start_s, end_s, ordinal FROM segments WHERE session_id=? AND segment_id=?",
                (session_id, segment_id),
            ).fetchone()
            if existing is not None:
                if existing["is_final"] and not is_final:
                    return False
                if (
                    existing["text"] == text
                    and bool(existing["is_final"]) == is_final
                    and existing["start_s"] == start_seconds
                    and existing["end_s"] == end_seconds
                ):
                    return False
            elif is_final:
                dup = self._db.execute(
                    "SELECT 1 FROM segments WHERE session_id=? AND is_final=1 AND start_s=? AND end_s=? AND text=?",
                    (session_id, start_seconds, end_seconds, text),
                ).fetchone()
                if dup is not None:
                    return False
            # A revision keeps its original ordinal, so updating a segment never moves it
            # and never creates a second row for the same segment_id.
            if existing is not None:
                ordinal = int(existing["ordinal"])
            else:
                row = self._db.execute(
                    "SELECT COALESCE(MAX(ordinal), 0) + 1 AS nxt FROM segments WHERE session_id=?",
                    (session_id,),
                ).fetchone()
                ordinal = int(row["nxt"])
            self._db.execute(
                "INSERT INTO segments(session_id, segment_id, ordinal, text, start_s, end_s, is_final, speaker, words, updated_at) "
                "VALUES(?,?,?,?,?,?,?,?,?,?) "
                "ON CONFLICT(session_id, segment_id) DO UPDATE SET text=excluded.text, start_s=excluded.start_s, "
                "end_s=excluded.end_s, is_final=excluded.is_final, speaker=excluded.speaker, "
                "words=excluded.words, updated_at=excluded.updated_at",
                (session_id, segment_id, ordinal, text, start_seconds, end_seconds, int(is_final), speaker, _j(list(words)), now),
            )
            if is_final:
                self._db.execute(
                    "UPDATE sessions SET text_revision = text_revision + 1, updated_at=? WHERE session_id=?",
                    (now, session_id),
                )
        return True

    def list_segments(self, session_id: str) -> list[dict[str, Any]]:
        with self._lock:
            rows = self._db.execute(
                "SELECT * FROM segments WHERE session_id=? ORDER BY ordinal, segment_id",
                (session_id,),
            ).fetchall()
        return [
            {
                "id": r["segment_id"],
                "text": r["text"],
                "start_seconds": r["start_s"],
                "end_seconds": r["end_s"],
                "is_final": bool(r["is_final"]),
                "speaker": r["speaker"],
                "words": json.loads(r["words"]),
            }
            for r in rows
        ]

    # ------------------------------------------------------------------ evidence

    def add_evidence(
        self,
        session_id: str,
        *,
        kind: str,
        window_start: float,
        window_end: float,
        payload: dict[str, Any],
    ) -> bool:
        """Append evidence for a covered window (idempotent per kind+window)."""
        now = time.time()
        with self._lock:
            cur = self._db.execute(
                "INSERT OR IGNORE INTO evidence(session_id, kind, window_start, window_end, payload, created_at) "
                "VALUES(?,?,?,?,?,?)",
                (session_id, kind, window_start, window_end, _j(payload), now),
            )
            added = cur.rowcount > 0
            if added and kind == "audio_window":
                self._db.execute(
                    "UPDATE sessions SET audio_revision = audio_revision + 1, updated_at=? WHERE session_id=?",
                    (now, session_id),
                )
        return added

    def list_evidence(self, session_id: str) -> list[dict[str, Any]]:
        with self._lock:
            rows = self._db.execute(
                "SELECT * FROM evidence WHERE session_id=? ORDER BY window_start, id", (session_id,)
            ).fetchall()
        return [
            {
                "id": r["id"],
                "kind": r["kind"],
                "window_start_seconds": r["window_start"],
                "window_end_seconds": r["window_end"],
                "payload": json.loads(r["payload"]),
                "created_at": r["created_at"],
            }
            for r in rows
        ]

    # ------------------------------------------------------------------ results

    def add_result(self, session_id: str, result: dict[str, Any]) -> int:
        """Append an analysis result. ``raw_score`` is kept only for ``available`` results."""
        score = result.get("raw_score") if result.get("status") == "available" else None
        with self._lock:
            cur = self._db.execute(
                "INSERT INTO results(session_id, modality, target, status, label, evidence, model_id, "
                "model_version, window_start, window_end, input_revision, is_fixture, "
                "used_real_artifact, score_type, raw_score, created_at) "
                "VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                (
                    session_id,
                    result["modality"],
                    result["target"],
                    result["status"],
                    result.get("label"),
                    result.get("evidence") or "",
                    result["model_id"],
                    result.get("model_version"),
                    result.get("window_start_seconds"),
                    result.get("window_end_seconds"),
                    int(result["input_revision"]),
                    int(bool(result.get("is_fixture"))),
                    int(bool(result.get("used_real_artifact")) and result.get("status") == "available"),
                    result.get("score_type"),
                    score,
                    time.time(),
                ),
            )
            return int(cur.lastrowid)

    @staticmethod
    def _result_dict(r: sqlite3.Row) -> dict[str, Any]:
        return {
            "id": r["id"],
            "modality": r["modality"],
            "target": r["target"],
            "status": r["status"],
            "label": r["label"],
            "evidence": r["evidence"],
            "model_id": r["model_id"],
            "model_version": r["model_version"],
            "window_start_seconds": r["window_start"],
            "window_end_seconds": r["window_end"],
            "input_revision": r["input_revision"],
            "is_fixture": bool(r["is_fixture"]),
            "used_real_artifact": bool(r["used_real_artifact"]),
            "score_type": r["score_type"],
            "raw_score": r["raw_score"],
            "created_at": r["created_at"],
            # Restated on every row: these are authorship/delivery research signals and
            # must never be rendered as a probability that anyone cheated.
            "is_cheating_probability": False,
        }

    def latest_results(self, session_id: str) -> list[dict[str, Any]]:
        """Newest result per (modality, target)."""
        with self._lock:
            rows = self._db.execute(
                "SELECT r.* FROM results r WHERE r.session_id=? AND r.id = ("
                " SELECT MAX(id) FROM results x WHERE x.session_id=r.session_id "
                " AND x.modality=r.modality AND x.target=r.target) ORDER BY r.modality, r.target",
                (session_id,),
            ).fetchall()
        return [self._result_dict(r) for r in rows]

    def result_history(self, session_id: str) -> list[dict[str, Any]]:
        with self._lock:
            rows = self._db.execute(
                "SELECT * FROM results WHERE session_id=? ORDER BY id", (session_id,)
            ).fetchall()
        return [self._result_dict(r) for r in rows]

    # ------------------------------------------------------------------ findings

    def replace_findings(self, session_id: str, import_key: str, findings: list[dict[str, Any]]) -> int:
        """Store video-import findings. Only rows with the same ``import_key`` are replaced;
        live results are in a different table and are never touched."""
        now = time.time()
        with self._lock:
            self._db.execute("BEGIN")
            try:
                self._db.execute(
                    "DELETE FROM findings WHERE session_id=? AND import_key=?", (session_id, import_key)
                )
                for f in findings:
                    self._db.execute(
                        "INSERT INTO findings(session_id, import_key, source, kind, question_id, status, "
                        "window_start, window_end, time_base, offset_seconds, payload, created_at) "
                        "VALUES(?,?,?,?,?,?,?,?,?,?,?,?)",
                        (
                            session_id, import_key, f.get("source", "video_import"), f["kind"],
                            f.get("question_id"), f["status"], f.get("window_start_seconds"),
                            f.get("window_end_seconds"), f["time_base"], f.get("offset_seconds"),
                            _j(f.get("payload") or {}), now,
                        ),
                    )
                self._db.execute("COMMIT")
            except Exception:
                self._db.execute("ROLLBACK")
                raise
        return len(findings)

    def list_findings(self, session_id: str) -> list[dict[str, Any]]:
        with self._lock:
            rows = self._db.execute(
                "SELECT * FROM findings WHERE session_id=? ORDER BY COALESCE(window_start, 0), id", (session_id,)
            ).fetchall()
        return [
            {
                "id": r["id"],
                "import_key": r["import_key"],
                "source": r["source"],
                "kind": r["kind"],
                "question_id": r["question_id"],
                "status": r["status"],
                "window_start_seconds": r["window_start"],
                "window_end_seconds": r["window_end"],
                "time_base": r["time_base"],
                "offset_seconds": r["offset_seconds"],
                "payload": json.loads(r["payload"]),
                "created_at": r["created_at"],
            }
            for r in rows
        ]
