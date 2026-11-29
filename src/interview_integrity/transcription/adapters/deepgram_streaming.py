"""Deepgram Nova-3 streaming adapter (hosted; sends live audio to Deepgram).

Protocol (verified against developers.deepgram.com/reference/streaming):
``wss://api.deepgram.com/v1/listen`` with ``model=nova-3``, auth header
``Authorization: Token <key>``, raw binary PCM frames; JSON ``Results`` messages carry
``is_final``/``speech_final`` and per-word timestamps, a ``SpeechStarted`` message marks
VAD speech onset. Sending audio to a third party requires explicit project approval
(see docs/stt-decision.md) *and* an API key; this adapter refuses to run without both.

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

DEFAULT_ENDPOINT = "wss://api.deepgram.com/v1/listen"
DEFAULT_MODEL = "nova-3"


class DeepgramStreamingTranscriber(StreamingTranscriber):
    name = "deepgram-nova-3-streaming"

    def __init__(
        self,
        *,
        api_key: str | None = None,
        model: str = DEFAULT_MODEL,
        language: str = "en",
        interim_results: bool = True,
        endpointing_ms: int = 300,
        utterance_end_ms: int = 1000,
        approved_for_external_upload: bool = False,
        endpoint: str = DEFAULT_ENDPOINT,
    ) -> None:
        if not approved_for_external_upload:
            raise ExternalUploadNotApproved(
                "Deepgram streaming would send audio to a third party. This has not been "
                "approved; see docs/stt-decision.md."
            )
        self.api_key = api_key or os.environ.get("DEEPGRAM_API_KEY")
        if not self.api_key:
            raise StreamingTranscriptionError(
                "DEEPGRAM_API_KEY is not set (env var or api_key= option); no key, no connection."
            )
        self.model = model
        self.language = language
        self.interim_results = interim_results
        self.endpointing_ms = endpointing_ms
        self.utterance_end_ms = utterance_end_ms
        self.endpoint = endpoint
        self._ws: Any = None
        self._thread: threading.Thread | None = None
        self._on_event: OnEvent | None = None
        self._stopping = threading.Event()

    def open(self, *, sample_rate: int, on_event: OnEvent) -> None:
        ws_mod = import_optional("websockets.sync.client", "stt-streaming")
        self._on_event = on_event
        params = {
            "model": self.model,
            "language": self.language,
            "encoding": "linear16",
            "sample_rate": str(sample_rate),
            "channels": "1",
            "interim_results": str(self.interim_results).lower(),
            "endpointing": str(self.endpointing_ms),
            "utterance_end_ms": str(self.utterance_end_ms),
            "punctuate": "true",
            "vad_events": "true",
        }
        url = f"{self.endpoint}?{'&'.join(f'{k}={v}' for k, v in params.items())}"
        try:
            self._ws = ws_mod.connect(url, additional_headers={"Authorization": f"Token {self.api_key}"})
        except Exception as exc:  # noqa: BLE001
            raise StreamingTranscriptionError(f"Deepgram connect failed: {exc}") from exc
        self._thread = threading.Thread(target=self._reader_loop, daemon=True, name="deepgram-stt-reader")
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
        if msg_type == "Results":
            alternatives = (msg.get("channel") or {}).get("alternatives") or [{}]
            best = alternatives[0]
            text = (best.get("transcript") or "").strip()
            if not text:
                return
            words = tuple(
                StreamWord(text=str(w.get("word", "")).strip(), start=w.get("start"), end=w.get("end"))
                for w in best.get("words") or []
            )
            is_final = bool(msg.get("is_final"))
            start = msg.get("start")
            duration = msg.get("duration")
            end = (start + duration) if start is not None and duration is not None else None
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
            raise StreamingTranscriptionError(f"Deepgram send failed: {exc}") from exc

    def close(self, *, timeout: float = 5.0) -> None:
        self._stopping.set()
        if self._ws is not None:
            try:
                self._ws.send(json.dumps({"type": "CloseStream"}))
            except Exception:  # noqa: BLE001
                pass
            try:
                self._ws.close()
            except Exception:  # noqa: BLE001
                pass
        if self._thread is not None:
            self._thread.join(timeout=timeout)
