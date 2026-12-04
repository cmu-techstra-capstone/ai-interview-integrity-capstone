"""Create streaming transcribers by name (parallel to ``registry.py`` for batch adapters)."""

from __future__ import annotations

from typing import Any, Callable

from .streaming import StreamingTranscriber

DEEPGRAM_NOVA3_NAME = "deepgram-nova-3-streaming"
ASSEMBLYAI_STT37_NAME = "assemblyai-stt-3.7-realtime"
FASTER_WHISPER_STREAMING_NAME = "faster-whisper-small-int8-streaming"


def _deepgram(**options: Any) -> StreamingTranscriber:
    from .adapters.deepgram_streaming import DeepgramStreamingTranscriber

    return DeepgramStreamingTranscriber(**options)


def _assemblyai(**options: Any) -> StreamingTranscriber:
    from .adapters.assemblyai_streaming import AssemblyAIStreamingTranscriber

    return AssemblyAIStreamingTranscriber(**options)


def _faster_whisper_streaming(**options: Any) -> StreamingTranscriber:
    from .adapters.faster_whisper_streaming import FasterWhisperStreamingTranscriber

    return FasterWhisperStreamingTranscriber(**options)


STREAMING_TRANSCRIBERS: dict[str, tuple[Callable[..., StreamingTranscriber], str]] = {
    DEEPGRAM_NOVA3_NAME: (
        _deepgram,
        "candidate (hosted): Deepgram Nova-3 streaming (needs DEEPGRAM_API_KEY, "
        "approved_for_external_upload=true, extra 'stt-streaming'); not approved",
    ),
    ASSEMBLYAI_STT37_NAME: (
        _assemblyai,
        "candidate (hosted): AssemblyAI STT-3.7-Realtime (needs ASSEMBLYAI_API_KEY, "
        "approved_for_external_upload=true, extra 'stt-streaming'); not approved",
    ),
    FASTER_WHISPER_STREAMING_NAME: (
        _faster_whisper_streaming,
        "baseline (local): windowed faster-whisper small/CPU/INT8, final-only (no partials); "
        "needs extra 'stt-faster-whisper'",
    ),
}


def create_streaming_transcriber(name: str, **options: Any) -> StreamingTranscriber:
    try:
        factory, _ = STREAMING_TRANSCRIBERS[name]
    except KeyError:
        raise ValueError(f"Unknown streaming transcriber {name!r}; available: {sorted(STREAMING_TRANSCRIBERS)}") from None
    return factory(**options)
