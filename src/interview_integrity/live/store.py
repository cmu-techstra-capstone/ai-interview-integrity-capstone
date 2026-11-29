"""Bounded in-memory live session store."""

from __future__ import annotations

import threading
import time
from dataclasses import dataclass
from typing import Callable

from .session import LiveSession, LiveSessionError


@dataclass(frozen=True)
class LiveStoreConfig:
    max_sessions: int = 2
    session_ttl_seconds: float = 30 * 60
    idle_ttl_seconds: float = 5 * 60
    max_chunk_bytes: int = 256 * 1024
    # Resident buffer ceiling (NOT a session-length limit): ~4 minutes of 16 kHz
    # mono s16 of un-transcribed backlog. Reaching it means STT fell behind.
    max_session_bytes: int = 8 * 1024 * 1024
    # Hard cap on total captured audio per session; None disables it.
    max_session_seconds: float | None = 90 * 60
    target_sample_rate: int = 16000


class LiveSessionStore:
    def __init__(self, config: LiveStoreConfig | None = None) -> None:
        self.config = config or LiveStoreConfig()
        self._sessions: dict[str, LiveSession] = {}
        self._lock = threading.RLock()
        # Called as on_expire(session, reason) so persisted state can be marked interrupted.
        self.on_expire: Callable[[LiveSession, str], None] | None = None

    def _expire_locked(self) -> None:
        now = time.monotonic()
        expired: list[tuple[str, str]] = []
        for sid, sess in self._sessions.items():
            if (now - sess.created_at) > self.config.session_ttl_seconds:
                expired.append((sid, "session_ttl_exceeded"))
            elif (now - sess.last_activity_at) > self.config.idle_ttl_seconds:
                expired.append((sid, "capture_idle_timeout"))
        for sid, reason in expired:
            sess = self._sessions.pop(sid, None)
            if sess is not None:
                sess.status = "stopped"
                sess.clear_buffers()
                if self.on_expire is not None:
                    self.on_expire(sess, reason)

    def create(self, session: LiveSession) -> LiveSession:
        with self._lock:
            self._expire_locked()
            if len(self._sessions) >= self.config.max_sessions:
                raise LiveSessionError(
                    "too_many_sessions",
                    f"Maximum concurrent live sessions is {self.config.max_sessions}",
                )
            self._sessions[session.session_id] = session
            return session

    def get(self, session_id: str) -> LiveSession:
        with self._lock:
            self._expire_locked()
            sess = self._sessions.get(session_id)
            if sess is None:
                raise LiveSessionError("session_not_found", "Unknown or expired live session")
            return sess

    def stop(self, session_id: str) -> LiveSession:
        with self._lock:
            sess = self.get(session_id)
            sess.status = "stopped"
            sess.clear_buffers()
            self._sessions.pop(session_id, None)
            return sess

    def clear_all(self, reason: str = "backend_shutdown") -> None:
        with self._lock:
            for sess in self._sessions.values():
                sess.status = "stopped"
                sess.clear_buffers()
                if self.on_expire is not None:
                    self.on_expire(sess, reason)
            self._sessions.clear()

    def active_count(self) -> int:
        with self._lock:
            self._expire_locked()
            return len(self._sessions)
