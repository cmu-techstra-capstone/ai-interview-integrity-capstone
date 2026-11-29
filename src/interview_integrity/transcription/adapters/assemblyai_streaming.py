"""AssemblyAI STT-3.7-Realtime streaming adapter (hosted; sends live audio to AssemblyAI).

Protocol (verified against assemblyai.com/docs/streaming, v3 API):
``wss://streaming.assemblyai.com/v3/ws`` with ``speech_model=assemblyai-stt-3-7-realtime``,
auth header ``Authorization: <key>`` (no scheme prefix), raw binary PCM frames; JSON
``Turn`` messages carry ``transcript``/``end_of_turn``/per-word timestamps (ms), a
``SpeechStarted`` message marks VAD speech onset, and a JSON ``Terminate`` message ends
the session gracefully. Sending audio to a third party requires explicit project
approval (see docs/stt-decision.md) *and* an API key; this adapter refuses to run
without both.

Optional dependency: ``pip install -e ".[stt-streaming]"`` (``websockets``).
"""

from __future__ import annotations

import json
import os
import threading
import time
from typing import Any

from ..streaming import OnEvent, StreamEvent, StreamingTranscriber, StreamingTranscriptionError, StreamWord
from .base import ExternalUploadNotApproved, import_optional

DEFAULT_ENDPOINT = "wss://streaming.assemblyai.com/v3/ws"
DEFAULT_MODEL = "assemblyai-stt-3-7-realtime"


def _ms_to_s(value: Any) -> float | None:
    return None if value is None else float(value) / 1000.0


class AssemblyAIStreamingTranscriber(StreamingTranscriber):
    name = "assemblyai-stt-3.7-realtime"

    def __init__(
        self,
        *,
        api_key: str | None = None,
        speech_model: str = DEFAULT_MODEL,
        format_turns: bool = True,
        approved_for_external_upload: bool = False,
        endpoint: str = DEFAULT_ENDPOINT,
    ) -> None:
        if not approved_for_external_upload:
            raise ExternalUploadNotApproved(
                "AssemblyAI streaming would send audio to a third party. This has not been "
                "approved; see docs/stt-decision.md."
            )
        self.api_key = api_key or os.environ.get("ASSEMBLYAI_API_KEY")
        if not self.api_key:
            raise StreamingTranscriptionError(
                "ASSEMBLYAI_API_KEY is not set (env var or api_key= option); no key, no connection."
            )
        self.speech_model = speech_model
        self.format_turns = format_turns
        self.endpoint = endpoint
        self._ws: Any = None
        self._thread: threading.Thread | None = None
        self._on_event: OnEvent | None = None
        self._stopping = threading.Event()

    def open(self, *, sample_rate: int, on_event: OnEvent) -> None:
        ws_mod = import_optional("websockets.sync.client", "stt-streaming")
        self._on_event = on_event
        params = {
            "sample_rate": str(sample_rate),
            "encoding": "pcm_s16le",
            "speech_model": self.speech_model,
            "format_turns": str(self.format_turns).lower(),
        }
        url = f"{self.endpoint}?{'&'.join(f'{k}={v}' for k, v in params.items())}"
        try:
            self._ws = ws_mod.connect(url, additional_headers={"Authorization": self.api_key})
        except Exception as exc:  # noqa: BLE001
            raise StreamingTranscriptionError(f"AssemblyAI connect failed: {exc}") from exc
        self._thread = threading.Thread(target=self._reader_loop, daemon=True, name="assemblyai-stt-reader")
        self._thread.start()

    def _reader_loop(self) -> None:
        try:
            for raw in self._ws:
                self._dispatch(raw)
        except Exception as exc:  # noqa: BLE001
            if not self._stopping.is_set():
                self._emit(StreamEvent(kind="error", monotonic_time=time.monotonic(), raw={"error": str(exc)}))

    def _dispatch(self, raw: str | bytes) -> None:
        now = time.monotonic()
        try:
            msg = json.loads(raw)
        except (TypeError, ValueError):
            return
        msg_type = msg.get("type")
        if msg_type == "Turn":
            text = (msg.get("transcript") or "").strip()
            if not text:
                return
            words = tuple(
                StreamWord(text=str(w.get("text", "")).strip(), start=_ms_to_s(w.get("start")), end=_ms_to_s(w.get("end")))
                for w in msg.get("words") or []
            )
            is_final = bool(msg.get("end_of_turn"))
            start = words[0].start if words else None
            end = words[-1].end if words else None
            self._emit(StreamEvent(
                kind="final" if is_final else "partial",
                text=text, start=start, end=end, words=words, monotonic_time=now, raw=msg,
            ))
        elif msg_type == "SpeechStarted":
            self._emit(StreamEvent(kind="speech_started", monotonic_time=now, raw=msg))
        elif msg_type == "Error":
            self._emit(StreamEvent(kind="error", monotonic_time=now, raw=msg))

    def _emit(self, event: StreamEvent) -> None:
        if self._on_event is not None:
            self._on_event(event)

    def send_chunk(self, pcm_s16le: bytes) -> None:
        if self._ws is None:
            raise StreamingTranscriptionError("send_chunk() called before open()")
        try:
            self._ws.send(pcm_s16le)
        except Exception as exc:  # noqa: BLE001
            raise StreamingTranscriptionError(f"AssemblyAI send failed: {exc}") from exc

    def close(self, *, timeout: float = 5.0) -> None:
        self._stopping.set()
        if self._ws is not None:
            try:
                self._ws.send(json.dumps({"type": "Terminate"}))
            except Exception:  # noqa: BLE001
                pass
            try:
                self._ws.close()
            except Exception:  # noqa: BLE001
                pass
        if self._thread is not None:
            self._thread.join(timeout=timeout)
