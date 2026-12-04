"""Streaming STT comparison harness.

Replays the *same* authorized audio clip at real-time speed into each streaming
candidate (hosted or local) and measures live behavior: first-partial delay,
finalization delay relative to speech ending, WER / technical-term recall against a
reference transcript when available, duplicate/missing text, timestamp quality,
failures/backlog and resource/API usage.

This is deliberately **separate** from ``transcription.benchmark`` (offline bulk-upload
WER/real-time-factor comparison): bulk-upload throughput and streaming latency are not
comparable numbers, so the two harnesses are never mixed into one report.

What is, and is not, kept distinguishable:

* Per chunk, we record the *scheduled* real-time send offset and the *actual* wall-clock
  send time; drift between them is "transport backlog" (the harness falling behind
  real-time, e.g. because a candidate's ``send_chunk`` blocked).
* For the local windowed baseline (faster-whisper), each "final" event carries its own
  ``inference_seconds`` (the batch-decode wall time for that window) in ``raw``, so
  windowing/buffering delay and model inference time are separable for that candidate.
* For hosted candidates, only round-trip "processing latency" (chunk sent -> event
  received) is directly measurable from the client; network transport time and
  server-side inference time are *not* separable without provider-side logs. Reports
  say so explicitly rather than guessing at a split.
"""

from __future__ import annotations

import logging
import resource
import sys
import threading
import time
import wave
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable, Iterable

from ..audio.vad import detect_speech_intervals
from .adapters.base import ExternalUploadNotApproved, MissingOptionalDependency
from .base import Transcript
from .evaluate import edit_counts
from .streaming import StreamEvent, StreamingTranscriber, StreamingTranscriptionError

log = logging.getLogger(__name__)


def _tokenize(text: str) -> list[str]:
    from ..features.linguistic import tokenize

    return tokenize(text)


@dataclass(frozen=True)
class StreamingCandidate:
    name: str
    transcriber: str  # streaming_registry name
    options: dict[str, Any] = field(default_factory=dict)
    sends_audio_externally: bool = False
    cost_note: str = ""
    notes: str = ""

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "StreamingCandidate":
        return cls(**{k: v for k, v in d.items() if k in cls.__dataclass_fields__})


@dataclass(frozen=True)
class ReplayClip:
    clip_id: str
    audio_path: Path
    reference: Transcript | None = None
    technical_terms: tuple[str, ...] = ()
    # Optional ground truth speech boundaries (seconds), e.g. from manual annotation.
    # When absent, only VAD-estimated boundaries (audio.vad, energy-based) are available,
    # and delay metrics inherit the VAD's own onset/offset error -- they are not a measure
    # of true first-partial/finalization latency relative to when the speaker actually
    # started/stopped talking.
    human_speech_start: float | None = None
    human_speech_end: float | None = None


def load_streaming_candidates(path: str | Path) -> list[StreamingCandidate]:
    import json

    data = json.loads(Path(path).read_text())
    return [StreamingCandidate.from_dict(c) for c in data["candidates"]]


def _read_wav_pcm(path: Path) -> tuple[bytes, int]:
    with wave.open(str(path), "rb") as wf:
        if wf.getsampwidth() != 2:
            raise ValueError(f"Expected 16-bit PCM WAV, got sample width {wf.getsampwidth()} bytes")
        rate = wf.getframerate()
        pcm = wf.readframes(wf.getnframes())
        if wf.getnchannels() != 1:
            raise ValueError("Only mono WAV is supported by the streaming replay harness")
    return pcm, rate


def _chunk_pcm(pcm: bytes, *, sample_rate: int, chunk_ms: float) -> list[tuple[bytes, float]]:
    """Split PCM s16le into ``chunk_ms`` pieces, each tagged with its scheduled offset (s)."""
    bytes_per_sec = sample_rate * 2
    chunk_bytes = int(bytes_per_sec * chunk_ms / 1000.0)
    chunk_bytes -= chunk_bytes % 2
    chunk_bytes = max(2, chunk_bytes)
    out = []
    for i in range(0, len(pcm), chunk_bytes):
        piece = pcm[i : i + chunk_bytes]
        out.append((piece, i / float(bytes_per_sec)))
    return out


def _harness_process_peak_rss_mb() -> float:
    """Peak RSS of *this* (the harness/client) process. Never reflects a hosted
    provider's server-side resource use -- that is permanently unavailable client-side,
    and this value is omitted entirely for skipped/unavailable candidates rather than
    reported as if it meant something for them."""
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return rss / 2**20 if sys.platform == "darwin" else rss / 1024


def _repeated_trigram_count(tokens: list[str], n: int = 3) -> int:
    """Count repeated n-grams anywhere in the finalized text. Ambiguous signal: natural
    speech legitimately repeats words/phrases ("very very happy", "no no no"), so this
    alone does NOT mean a candidate duplicated text. See ``cross_turn_duplicate_trigram_count``
    for the signal that actually isolates re-emission bugs."""
    if len(tokens) < 2 * n:
        return 0
    seen: dict[tuple[str, ...], int] = {}
    dupes = 0
    for i in range(len(tokens) - n + 1):
        gram = tuple(tokens[i : i + n])
        seen[gram] = seen.get(gram, 0) + 1
        if seen[gram] > 1:
            dupes += 1
    return dupes


def _cross_turn_duplicate_overlap_count(final_texts: list[str], n: int = 3) -> int:
    """Count n-grams that straddle the boundary between two consecutive *finalized*
    events and repeat -- i.e. the end of one final and the start of the next overlap.
    This is the actual-duplication signal: a provider that fails to dedupe across
    turns/windows re-emits the same words at a turn boundary, which legitimate repeated
    words in continuous speech (counted by ``_repeated_trigram_count``) would not do,
    since those occur within a single final's text, not split across two finals.
    """
    dupes = 0
    for prev_text, next_text in zip(final_texts, final_texts[1:]):
        prev_tokens, next_tokens = _tokenize(prev_text), _tokenize(next_text)
        max_k = min(len(prev_tokens), len(next_tokens), n)
        for k in range(1, max_k + 1):
            if [t.lower() for t in prev_tokens[-k:]] == [t.lower() for t in next_tokens[:k]]:
                dupes += 1
                break
    return dupes


@dataclass
class _Timeline:
    t_start: float
    chunk_drifts: list[float] = field(default_factory=list)
    events: list[tuple[StreamEvent, float]] = field(default_factory=list)  # (event, harness-observed monotonic)
    lock: threading.Lock = field(default_factory=threading.Lock)

    def record_event(self, event: StreamEvent) -> None:
        with self.lock:
            self.events.append((event, time.monotonic()))

    def audio_offset(self, monotonic_time: float) -> float:
        return monotonic_time - self.t_start


def replay_streaming_candidate(
    candidate: StreamingCandidate,
    clip: ReplayClip,
    factory: Callable[..., StreamingTranscriber],
    *,
    chunk_ms: float = 100.0,
    allow_external_upload: bool = False,
    finalize_timeout: float = 8.0,
) -> dict[str, Any]:
    """Replay ``clip`` at real-time speed into one candidate and score the result."""
    entry: dict[str, Any] = {"candidate": asdict(candidate), "clip": clip.clip_id, "status": "ok"}
    if candidate.sends_audio_externally and not allow_external_upload:
        entry.update(status="skipped", reason="sends audio to a third party; external upload not approved")
        return entry

    options = dict(candidate.options)
    if candidate.sends_audio_externally:
        options.setdefault("approved_for_external_upload", allow_external_upload)

    try:
        transcriber = factory(candidate.transcriber, **options)
    except (MissingOptionalDependency, StreamingTranscriptionError, ExternalUploadNotApproved) as exc:
        entry.update(status="unavailable", reason=f"{type(exc).__name__}: {exc}")
        return entry
    except Exception as exc:  # noqa: BLE001
        entry.update(status="unavailable", reason=f"{type(exc).__name__}: {exc}")
        return entry

    pcm, sample_rate = _read_wav_pcm(clip.audio_path)
    chunks = _chunk_pcm(pcm, sample_rate=sample_rate, chunk_ms=chunk_ms)
    audio_seconds = len(pcm) / float(sample_rate * 2)

    try:
        speech_intervals = detect_speech_intervals(clip.audio_path)
    except Exception:  # noqa: BLE001
        speech_intervals = []
    speech_start_vad = speech_intervals[0][0] if speech_intervals else None
    speech_end_vad = speech_intervals[-1][1] if speech_intervals else None
    speech_start_human = clip.human_speech_start
    speech_end_human = clip.human_speech_end

    timeline = _Timeline(t_start=0.0)

    def on_event(event: StreamEvent) -> None:
        timeline.record_event(event)

    try:
        timeline.t_start = time.monotonic()
        transcriber.open(sample_rate=sample_rate, on_event=on_event)
    except (MissingOptionalDependency, StreamingTranscriptionError, ExternalUploadNotApproved) as exc:
        entry.update(status="unavailable", reason=f"{type(exc).__name__}: {exc}")
        return entry
    except Exception as exc:  # noqa: BLE001
        entry.update(status="failed", reason=f"open() failed: {type(exc).__name__}: {exc}")
        return entry

    failures: list[str] = []
    chunks_sent = 0
    last_send_monotonic = timeline.t_start
    try:
        for pcm_piece, scheduled_offset in chunks:
            target = timeline.t_start + scheduled_offset
            now = time.monotonic()
            if target > now:
                time.sleep(target - now)
            send_at = time.monotonic()
            timeline.chunk_drifts.append(send_at - target)
            transcriber.send_chunk(pcm_piece)
            last_send_monotonic = send_at
            chunks_sent += 1
    except Exception as exc:  # noqa: BLE001
        failures.append(f"send_chunk failed after {chunks_sent}/{len(chunks)} chunks: {type(exc).__name__}: {exc}")

    # Wait for trailing finals to arrive before forcing a close/flush.
    deadline = time.monotonic() + finalize_timeout
    while time.monotonic() < deadline:
        with timeline.lock:
            had_final_after_send = any(
                e.kind == "final" and arrived >= last_send_monotonic for e, arrived in timeline.events
            )
        if had_final_after_send:
            break
        time.sleep(0.05)

    try:
        transcriber.close(timeout=finalize_timeout)
    except Exception as exc:  # noqa: BLE001
        failures.append(f"close() failed: {type(exc).__name__}: {exc}")

    with timeline.lock:
        events = list(timeline.events)

    error_events = [e for e, _ in events if e.kind == "error"]
    partials = [(e, arrived) for e, arrived in events if e.kind == "partial"]
    finals = [(e, arrived) for e, arrived in events if e.kind == "final"]

    first_partial_audio_offset = (
        timeline.audio_offset(partials[0][0].monotonic_time) if partials else None
    )
    first_final_audio_offset = timeline.audio_offset(finals[0][0].monotonic_time) if finals else None
    last_final_audio_offset = timeline.audio_offset(finals[-1][0].monotonic_time) if finals else None

    def _delay(offset: float | None, boundary: float | None) -> float | None:
        return round(offset - boundary, 3) if offset is not None and boundary is not None else None

    delays_vad = dict(
        first_partial_delay_vad_s=_delay(first_partial_audio_offset, speech_start_vad),
        first_final_delay_vad_s=_delay(first_final_audio_offset, speech_start_vad),
        finalization_delay_vad_s=_delay(last_final_audio_offset, speech_end_vad),
    )
    delays_human = dict(
        first_partial_delay_human_s=_delay(first_partial_audio_offset, speech_start_human),
        first_final_delay_human_s=_delay(first_final_audio_offset, speech_start_human),
        finalization_delay_human_s=_delay(last_final_audio_offset, speech_end_human),
    )

    hypothesis_text = " ".join(e.text for e, _ in finals).strip()
    hyp_tokens = _tokenize(hypothesis_text)

    scoring: dict[str, Any] = {}
    if clip.reference is not None:
        ref_tokens = _tokenize(clip.reference.text)
        s, d, n = edit_counts(ref_tokens, hyp_tokens)
        scoring["corpus_wer"] = round((s + d + n) / len(ref_tokens), 4) if ref_tokens else None
        scoring["substitutions"], scoring["deletions"], scoring["insertions"] = s, d, n

    if clip.technical_terms:
        hyp_set = set(hyp_tokens)
        missing_terms = [t for t in clip.technical_terms if t.lower() not in hyp_set]
        scoring["technical_term_recall"] = round(
            1 - len(missing_terms) / len(clip.technical_terms), 4
        )
        scoring["missing_technical_terms"] = missing_terms

    all_words = [w for e, _ in finals for w in e.words]
    timestamp_coverage = round(sum(w.has_timestamps for w in all_words) / len(all_words), 4) if all_words else None
    out_of_order = sum(
        1 for a, b in zip(all_words, all_words[1:])
        if a.has_timestamps and b.has_timestamps and b.start < a.start  # type: ignore[operator]
    )

    max_backlog = round(max(timeline.chunk_drifts), 4) if timeline.chunk_drifts else 0.0
    delayed_chunks = sum(1 for d in timeline.chunk_drifts if d > 0.05)
    final_texts = [e.text for e, _ in finals]

    entry.update(
        audio_seconds=round(audio_seconds, 3),
        chunk_ms=chunk_ms,
        chunks_sent=chunks_sent,
        chunks_total=len(chunks),
        # VAD-estimated boundaries: energy-based (audio.vad), subject to onset/offset
        # smoothing error. Human-annotated boundaries (speech_*_human_s) are only
        # populated when the clip carries them; delay numbers against them are the
        # ones that reflect true perceived latency, not VAD's own imprecision.
        speech_start_vad_s=speech_start_vad,
        speech_end_vad_s=speech_end_vad,
        speech_start_human_s=speech_start_human,
        speech_end_human_s=speech_end_human,
        **delays_vad,
        **delays_human,
        partial_count=len(partials),
        final_count=len(finals),
        error_count=len(error_events),
        # Ambiguous (may include legitimate repeated words in natural speech):
        repeated_trigram_count=_repeated_trigram_count(hyp_tokens, n=3),
        # Actual-duplication signal (overlap straddling two finalized events/turns):
        cross_turn_duplicate_overlap_count=_cross_turn_duplicate_overlap_count(final_texts, n=3),
        timestamp_coverage=timestamp_coverage,
        out_of_order_words=out_of_order,
        max_backlog_s=max_backlog,
        delayed_chunk_count=delayed_chunks,
        # Proxy for client-known billable audio seconds, NOT a measure of provider-side
        # compute/resource use (permanently unavailable to the client).
        api_audio_seconds_billed=round(audio_seconds, 3) if candidate.sends_audio_externally else None,
        # This process's (the harness/client's) own peak RSS -- never the provider's.
        harness_process_peak_rss_mb=round(_harness_process_peak_rss_mb(), 1),
        hypothesis_text=hypothesis_text,
        failures=failures + [f"error event: {e.raw}" for e in error_events],
        **scoring,
    )
    if failures:
        entry["status"] = "failed_partial"
    return entry


def run_streaming_benchmark(
    candidates: Iterable[StreamingCandidate],
    clips: list[ReplayClip],
    factory: Callable[..., StreamingTranscriber],
    *,
    chunk_ms: float = 100.0,
    allow_external_upload: bool = False,
    finalize_timeout: float = 8.0,
) -> dict[str, Any]:
    results = [
        replay_streaming_candidate(
            cand, clip, factory,
            chunk_ms=chunk_ms, allow_external_upload=allow_external_upload, finalize_timeout=finalize_timeout,
        )
        for cand in candidates
        for clip in clips
    ]
    return {
        "clips": [c.clip_id for c in clips],
        "note": (
            "Streaming latency only; never compare against transcription.benchmark's offline "
            "bulk-upload real_time_factor. Hosted candidates' processing_latency mixes network "
            "and inference time (not separable client-side); the local faster-whisper baseline "
            "reports per-window inference_seconds separately in each final event's raw payload."
        ),
        "results": results,
    }
