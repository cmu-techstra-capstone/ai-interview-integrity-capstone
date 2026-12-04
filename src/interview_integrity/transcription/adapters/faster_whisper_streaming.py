"""faster-whisper windowed pseudo-streaming adapter: the local baseline for the
streaming comparison harness.

Not truly incremental: faster-whisper has no mid-utterance partial output, so this
adapter accumulates PCM chunks and re-runs *batch* inference (via the existing,
approved ``FasterWhisperTranscriber``) once enough new audio has arrived, emitting a
single "final" event per window, deduplicated against previously finalized text. This
is the same windowing shape used by the live Meet-tab path (``..live.processor``),
reimplemented here standalone so the comparison harness can benchmark it against hosted
streaming candidates on equal footing. It never emits "partial" events — that is an
honest limitation to report, not a bug.
"""

from __future__ import annotations

import tempfile
import time
from pathlib import Path
from typing import Any

from ..streaming import OnEvent, StreamEvent, StreamingTranscriber, StreamWord, pcm_to_wav_bytes
from .base import ModelNotAvailable
from .faster_whisper import BASELINE_COMPUTE_TYPE, BASELINE_DEVICE, BASELINE_MODEL_SIZE


def _dedupe_token_suffix(existing: list[str], incoming: list[str]) -> list[str]:
    """Drop the prefix of ``incoming`` that duplicates a suffix of ``existing``."""
    if not incoming:
        return []
    if not existing:
        return incoming
    max_k = min(len(existing), len(incoming))
    for k in range(max_k, 0, -1):
        if [t.lower() for t in existing[-k:]] == [t.lower() for t in incoming[:k]]:
            return incoming[k:]
    return incoming


class FasterWhisperStreamingTranscriber(StreamingTranscriber):
    name = "faster-whisper-small-int8-streaming"

    def __init__(
        self,
        *,
        min_infer_seconds: float = 4.0,
        target_window_seconds: float = 8.0,
        overlap_seconds: float = 2.0,
        max_infer_seconds: float = 12.0,
        model_size: str = BASELINE_MODEL_SIZE,
        device: str = BASELINE_DEVICE,
        compute_type: str = BASELINE_COMPUTE_TYPE,
        **fw_options: Any,
    ) -> None:
        self._min_infer_seconds = min_infer_seconds
        self._target_window_seconds = target_window_seconds
        self._overlap_seconds = overlap_seconds
        self._max_infer_seconds = max_infer_seconds
        self._fw_options = {"model_size": model_size, "device": device, "compute_type": compute_type, **fw_options}
        self._model = None
        self._on_event: OnEvent | None = None
        self._sample_rate = 16000
        self._pcm_buffer = bytearray()
        self._session_audio_seconds = 0.0
        self._last_inferred_through_seconds = 0.0
        self._finalized_text = ""

    def open(self, *, sample_rate: int, on_event: OnEvent) -> None:
        from .faster_whisper import FasterWhisperTranscriber

        self._sample_rate = sample_rate
        self._on_event = on_event
        self._model = FasterWhisperTranscriber(**self._fw_options)  # may raise MissingOptionalDependency/ModelNotAvailable

    def send_chunk(self, pcm_s16le: bytes) -> None:
        bytes_per_sec = self._sample_rate * 2
        self._pcm_buffer.extend(pcm_s16le)
        self._session_audio_seconds += len(pcm_s16le) / float(bytes_per_sec)
        new_audio = self._session_audio_seconds - self._last_inferred_through_seconds
        if new_audio >= self._min_infer_seconds:
            self._run_inference(force=False)

    def close(self, *, timeout: float = 5.0) -> None:
        new_audio = self._session_audio_seconds - self._last_inferred_through_seconds
        if self._pcm_buffer and new_audio > 0:
            self._run_inference(force=True)

    def _run_inference(self, *, force: bool) -> None:
        bytes_per_sec = self._sample_rate * 2
        total_seconds = len(self._pcm_buffer) / float(bytes_per_sec)
        if total_seconds <= 0:
            return
        window_seconds = min(self._max_infer_seconds if force else self._target_window_seconds, total_seconds)
        window_bytes = int(window_seconds * bytes_per_sec)
        window_bytes -= window_bytes % 2
        if window_bytes <= 0:
            return
        pcm_window = bytes(self._pcm_buffer[-window_bytes:])
        window_start = max(0.0, total_seconds - window_seconds)

        t0 = time.monotonic()
        try:
            with tempfile.TemporaryDirectory(prefix="iic-stt-stream-") as tmp:
                wav_path = Path(tmp) / "chunk.wav"
                wav_path.write_bytes(pcm_to_wav_bytes(pcm_window, sample_rate=self._sample_rate))
                transcript = self._model.transcribe(wav_path)  # type: ignore[union-attr]
        except ModelNotAvailable:
            raise
        except Exception as exc:  # noqa: BLE001
            self._emit(StreamEvent(kind="error", monotonic_time=time.monotonic(), raw={"error": str(exc)}))
            return
        inference_seconds = time.monotonic() - t0

        self._last_inferred_through_seconds = self._session_audio_seconds
        keep_seconds = self._overlap_seconds
        keep_bytes = int(keep_seconds * bytes_per_sec)
        keep_bytes -= keep_bytes % 2
        if len(self._pcm_buffer) > keep_bytes > 0:
            tail = bytes(self._pcm_buffer[-keep_bytes:])
            self._pcm_buffer.clear()
            self._pcm_buffer.extend(tail)

        self._merge_and_emit(transcript, window_start=window_start, inference_seconds=inference_seconds)

    def _merge_and_emit(self, transcript, *, window_start: float, inference_seconds: float) -> None:
        words: list[StreamWord] = []
        for seg in transcript.segments:
            source = seg.words or ([seg] if seg.text else [])
            for w in source:
                text = (w.text or "").strip()
                if not text:
                    continue
                local_start = float(w.start if w.start is not None else 0.0)
                local_end = float(w.end if w.end is not None else local_start)
                words.append(StreamWord(text=text, start=round(window_start + local_start, 3), end=round(window_start + local_end, 3)))

        if not words:
            return

        existing = self._finalized_text.split()
        deduped = _dedupe_token_suffix(existing, [w.text for w in words])
        if not deduped:
            return

        keep_n = len(deduped)
        kept_words = tuple(words[-keep_n:]) if keep_n <= len(words) else tuple(words)
        text = " ".join(deduped)
        self._finalized_text = (self._finalized_text + " " + text).strip()
        self._emit(StreamEvent(
            kind="final",
            text=text,
            start=kept_words[0].start if kept_words else None,
            end=kept_words[-1].end if kept_words else None,
            words=kept_words,
            monotonic_time=time.monotonic(),
            raw={"inference_seconds": round(inference_seconds, 4), "window_start": round(window_start, 3)},
        ))

    def _emit(self, event: StreamEvent) -> None:
        if self._on_event is not None:
            self._on_event(event)
