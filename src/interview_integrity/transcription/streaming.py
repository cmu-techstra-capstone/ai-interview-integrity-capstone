"""Provider-agnostic *streaming* transcriber interface.

Distinct from ``transcription.base.Transcriber`` (batch: one file in, one ``Transcript``
out). A streaming candidate receives short PCM chunks as they are produced and emits
zero or more ``StreamEvent``s (interim "partial" revisions, then a "final") through a
callback, so interim text can be shown live without duplicating finalized words.

Any candidate (hosted or local) used by ``streaming_benchmark`` implements
``StreamingTranscriber``. Local baselines without true incremental decoding (e.g. the
windowed faster-whisper adapter) may only ever emit "final" events — that is a valid,
honestly-reported shape, not an error.
"""

from __future__ import annotations

import abc
import io
import wave
from dataclasses import dataclass, field
from typing import Any, Callable


class StreamingTranscriptionError(RuntimeError):
    """A streaming candidate could not be opened or failed mid-stream."""


@dataclass(frozen=True)
class StreamWord:
    text: str
    start: float | None = None  # seconds, relative to stream start
    end: float | None = None

    @property
    def has_timestamps(self) -> bool:
        return self.start is not None and self.end is not None

    def to_dict(self) -> dict[str, Any]:
        return {"text": self.text, "start": self.start, "end": self.end}


@dataclass(frozen=True)
class StreamEvent:
    """One message from a streaming candidate.

    ``kind``: "ready" | "speech_started" | "partial" | "final" | "error".
    ``monotonic_time`` is stamped by the adapter as close to message arrival as
    possible (``time.monotonic()``); the harness uses it for latency measurement, so
    adapters must set it inside the read/callback path, not later.
    """

    kind: str
    text: str = ""
    start: float | None = None
    end: float | None = None
    words: tuple[StreamWord, ...] = ()
    monotonic_time: float = 0.0
    raw: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "kind": self.kind,
            "text": self.text,
            "start": self.start,
            "end": self.end,
            "words": [w.to_dict() for w in self.words],
            "monotonic_time": self.monotonic_time,
        }


OnEvent = Callable[[StreamEvent], None]


class StreamingTranscriber(abc.ABC):
    """Interface every streaming STT candidate implements."""

    name: str = "streaming-base"

    @abc.abstractmethod
    def open(self, *, sample_rate: int, on_event: OnEvent) -> None:
        """Start the session. ``on_event`` may be called from a background thread."""

    @abc.abstractmethod
    def send_chunk(self, pcm_s16le: bytes) -> None:
        """Send one mono 16-bit little-endian PCM chunk, in real-time order."""

    @abc.abstractmethod
    def close(self, *, timeout: float = 5.0) -> None:
        """Flush/terminate the session and release resources. Idempotent."""


def pcm_to_wav_bytes(pcm: bytes, *, sample_rate: int, channels: int = 1) -> bytes:
    """Wrap raw PCM s16le in a minimal in-memory WAV container (stdlib only)."""
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(channels)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm)
    return buf.getvalue()
