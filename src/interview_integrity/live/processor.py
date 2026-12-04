"""Live STT windowing, deduplication, and research-status assembly."""

from __future__ import annotations

import logging
import tempfile
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

from ..transcription.adapters.base import MissingOptionalDependency, ModelNotAvailable
from ..transcription.base import Transcript, Transcriber
from ..transcription.registry import FASTER_WHISPER_BASELINE_NAME, create_transcriber
from .audio_features import summarize_speech_window
from .fake_stt import FakeLiveTranscriber
from .pcm import write_wav_bytes
from .research import AudioDeliveryResearchAdapter, TranscriptAuthorshipResearchAdapter
from .session import LiveSession, LiveSessionError, TranscriptUpdate

log = logging.getLogger(__name__)


class TranscriberFactory(Protocol):
    def __call__(self, name: str | None) -> Transcriber: ...


@dataclass(frozen=True)
class LiveProcessorConfig:
    # Transport chunks are ~1–2 s; inference uses a larger accumulated window.
    min_infer_seconds: float = 4.0
    target_window_seconds: float = 8.0
    overlap_seconds: float = 2.0
    max_infer_seconds: float = 12.0
    # Hard ceiling on resident buffered audio. If STT fails or cannot keep up we
    # trim to this and record a quality warning rather than growing without bound.
    max_buffer_seconds: float = 30.0
    default_stt_name: str = FASTER_WHISPER_BASELINE_NAME


def default_transcriber_factory(name: str | None) -> Transcriber:
    if name == "fake-live" or name == "fake":
        return FakeLiveTranscriber()
    selected = name or FASTER_WHISPER_BASELINE_NAME
    if selected == FASTER_WHISPER_BASELINE_NAME:
        # Live tab audio has long silences (candidate thinking, interviewer speaking). Without
        # a voice-activity filter Whisper invents short words ("You") for them, which would
        # corrupt the pause and speaking-rate measurements. Offline defaults are unchanged.
        # min_silence_duration_ms: cut at pauses of 0.5 s or more (default 2 s). Otherwise
        # Whisper stretches the word before a pause across the silence and the pause
        # disappears from the word timestamps, which hides the signal we measure.
        return create_transcriber(
            selected, vad_filter=True, vad_parameters={"min_silence_duration_ms": 500}
        )
    return create_transcriber(selected)


class LiveProcessor:
    def __init__(
        self,
        *,
        config: LiveProcessorConfig | None = None,
        transcriber_factory: TranscriberFactory | None = None,
        audio_research: AudioDeliveryResearchAdapter | None = None,
        text_research: TranscriptAuthorshipResearchAdapter | None = None,
    ) -> None:
        self.config = config or LiveProcessorConfig()
        self._factory = transcriber_factory or default_transcriber_factory
        self._audio_research = audio_research or AudioDeliveryResearchAdapter()
        self._text_research = text_research or TranscriptAuthorshipResearchAdapter()
        self._transcribers: dict[str, Transcriber] = {}

    def _get_transcriber(self, session: LiveSession) -> Transcriber | None:
        name = session.stt_name or self.config.default_stt_name
        if name in self._transcribers:
            return self._transcribers[name]
        try:
            tr = self._factory(name)
            self._transcribers[name] = tr
            session.stt_status = "ready"
            session.stt_message = f"STT ready ({name})"
            return tr
        except MissingOptionalDependency as exc:
            session.stt_status = "unavailable"
            session.stt_message = str(exc) or "STT optional dependency is not installed"
            return None
        except ModelNotAvailable as exc:
            session.stt_status = "unavailable"
            session.stt_message = str(exc) or "STT model weights are not available locally"
            return None
        except Exception as exc:  # noqa: BLE001
            session.stt_status = "failed"
            session.stt_message = f"STT initialization failed: {type(exc).__name__}"
            log.exception("live STT init failed")
            return None

    def process_after_chunk(
        self, session: LiveSession, *, force: bool = False, build: bool = True
    ) -> dict[str, Any] | None:
        """Possibly run STT on the accumulated window.

        With ``build=True`` (default) also returns the legacy in-memory payload.
        The API passes ``build=False``: research analysis is queued in the background
        and read from the durable store, so it never delays capture/transcription.
        """
        new_audio = session.session_audio_seconds - session.last_inferred_through_seconds
        should_run = force or new_audio >= self.config.min_infer_seconds
        if should_run and session.pcm_buffer:
            self._run_inference(session, force=force)

        return self.build_response(session) if build else None

    def build_response(self, session: LiveSession) -> dict[str, Any]:
        speech_seconds = float(session.audio_feature_summary.get("speech_seconds") or 0.0)
        transcript_text = " ".join(s.text for s in session.transcript_segments if s.is_final).strip()
        if not transcript_text:
            transcript_text = " ".join(s.text for s in session.transcript_segments).strip()

        audio_research = self._audio_research.infer(
            speech_seconds=speech_seconds,
            feature_summary=session.audio_feature_summary or None,
        )
        text_research = self._text_research.infer(transcript_text=transcript_text)

        snap = session.public_snapshot()
        snap["audio_research"] = audio_research.to_dict()
        snap["transcript_research"] = text_research.to_dict()
        snap["backend"] = {"connected": True}
        return snap

    def _run_inference(self, session: LiveSession, *, force: bool) -> None:
        rate = session.target_sample_rate
        bytes_per_sec = rate * 2

        tr = self._get_transcriber(session)
        if tr is None:
            # The transcriber could not even be constructed (missing dependency,
            # missing weights, bad config). Audio keeps arriving regardless, so the
            # buffer must still be bounded here and not only on transcribe() errors.
            self._bound_buffer_after_failure(session, bytes_per_sec)
            return

        total_seconds = len(session.pcm_buffer) / float(bytes_per_sec)
        if total_seconds <= 0:
            return

        window_seconds = min(self.config.target_window_seconds, total_seconds)
        if force:
            window_seconds = min(self.config.max_infer_seconds, total_seconds)
        window_bytes = int(window_seconds * bytes_per_sec)
        # Align to sample boundary.
        window_bytes -= window_bytes % 2
        if window_bytes <= 0:
            return

        pcm_window = bytes(session.pcm_buffer[-window_bytes:])
        # Absolute session-timeline start of this window: where the buffer currently
        # begins, plus however much of the buffer we are NOT sending to STT.
        window_start = session.buffer_start_seconds + max(0.0, total_seconds - window_seconds)

        session.stt_status = "transcribing"
        try:
            with tempfile.TemporaryDirectory(prefix="iic-live-stt-") as tmp:
                wav_path = Path(tmp) / "chunk.wav"
                wav_path.write_bytes(write_wav_bytes(pcm_window, sample_rate=rate, channels=1))
                transcript = tr.transcribe(wav_path)
        except ModelNotAvailable as exc:
            session.stt_status = "unavailable"
            session.stt_message = str(exc) or "STT model unavailable"
            self._bound_buffer_after_failure(session, bytes_per_sec)
            return
        except Exception:  # noqa: BLE001
            session.stt_status = "failed"
            session.stt_message = "Transcription failed"
            log.exception("live transcription failed")
            self._bound_buffer_after_failure(session, bytes_per_sec)
            return

        summary = summarize_speech_window(
            pcm_window,
            sample_rate=rate,
            session_offset_seconds=window_start,
        )
        window_end = window_start + window_seconds
        if session.window_crosses_gap(window_start, window_end):
            # Audio is missing inside this window, so pause/timing figures measured
            # across it are not a description of what the candidate did. Mark them
            # rather than quietly reporting a shorter, quieter answer.
            summary["incomplete"] = True
            summary["incomplete_reason"] = "window spans discarded audio"
            summary["audio_gaps"] = [
                [gs, ge] for gs, ge in session.audio_gaps if gs < window_end and ge > window_start
            ]
        else:
            summary["incomplete"] = False
        session.audio_feature_summary = summary
        self._merge_transcript(session, transcript, window_start=window_start)
        session.last_inferred_through_seconds = session.session_audio_seconds
        session.stt_status = "ready"
        session.stt_message = "Transcription updated"

        # Bound RAM: keep only the overlap tail after a successful inference. Going
        # through trim_buffer_tail keeps buffer_start_seconds anchored to the session.
        session.trim_buffer_tail(
            int(self.config.overlap_seconds * bytes_per_sec), bytes_per_second=bytes_per_sec
        )

    def _bound_buffer_after_failure(self, session: LiveSession, bytes_per_sec: int) -> None:
        """Keep a failing STT from growing the buffer without bound.

        Audio is dropped only once we exceed ``max_buffer_seconds``, and the drop is
        surfaced as a quality warning: lost audio must never look like silence.
        """
        max_bytes = int(self.config.max_buffer_seconds * bytes_per_sec)
        if len(session.pcm_buffer) <= max_bytes:
            return
        gap_start = session.buffer_start_seconds
        dropped = session.trim_buffer_tail(max_bytes, bytes_per_second=bytes_per_sec)
        if dropped > 0:
            # trim_buffer_tail advanced the anchor, so later timestamps already include
            # the gap; record its extent so metrics spanning it can be invalidated.
            session.record_audio_gap(gap_start, gap_start + dropped)
        if dropped > 0 and not any(w.get("code") == "audio_dropped" for w in session.quality_warnings):
            session.quality_warnings.append(
                {
                    "id": "live-audio-dropped",
                    "code": "audio_dropped",
                    "message": (
                        "Transcription fell behind capture; some audio was discarded and is "
                        "not represented in the transcript."
                    ),
                }
            )

    def _merge_transcript(self, session: LiveSession, transcript: Transcript, *, window_start: float) -> None:
        words = []
        for seg in transcript.segments:
            if seg.words:
                for w in seg.words:
                    if not w.text:
                        continue
                    local_start = float(w.start if w.start is not None else 0.0)
                    local_end = float(w.end if w.end is not None else local_start)
                    words.append(
                        {
                            "text": w.text.strip(),
                            "start": round(window_start + local_start, 3),
                            "end": round(window_start + local_end, 3),
                        }
                    )
            elif seg.text:
                local_start = float(seg.start if seg.start is not None else 0.0)
                local_end = float(seg.end if seg.end is not None else local_start)
                words.append(
                    {
                        "text": seg.text.strip(),
                        "start": round(window_start + local_start, 3),
                        "end": round(window_start + local_end, 3),
                    }
                )

        if not words:
            if not session.quality_warnings:
                session.quality_warnings.append(
                    {"id": "live-silence", "code": "silence_or_empty", "message": "No speech recognized in the latest window."}
                )
            return

        # Drop quality silence warning once we have words.
        session.quality_warnings = [w for w in session.quality_warnings if w.get("code") != "silence_or_empty"]

        # Deduplicate the OVERLAP only. Successive windows share `overlap_seconds` of
        # audio, so the same speech is re-transcribed and must not be appended twice.
        # But text-only dedupe also deletes genuine repetition: a candidate who ends one
        # window with "yes" and starts the next by saying "yes" again loses a real word,
        # and a repeated phrase ("lets start again ... lets start again") can vanish
        # entirely. So a word is only a duplicate if its TIMESTAMP falls inside the
        # audio we have already transcribed.
        kept_words = _drop_already_transcribed(
            words, through_seconds=session.last_final_end_seconds,
            existing_tokens=session.finalized_text.split(),
        )
        if not kept_words:
            return

        text = " ".join(w["text"] for w in kept_words)
        start = float(kept_words[0]["start"])
        end = float(kept_words[-1]["end"])
        update = TranscriptUpdate(
            id=f"live-{uuid.uuid4().hex[:10]}",
            text=text,
            start_seconds=start,
            end_seconds=end,
            is_final=True,
            words=kept_words,
        )
        session.last_final_end_seconds = max(session.last_final_end_seconds, end)
        session.transcript_segments.append(update)
        # Bound segment list growth.
        if len(session.transcript_segments) > 200:
            session.transcript_segments = session.transcript_segments[-200:]
        session.finalized_text = (session.finalized_text + " " + text).strip()


def _drop_already_transcribed(
    words: list[dict[str, Any]],
    *,
    through_seconds: float,
    existing_tokens: list[str],
    boundary_seconds: float = 0.4,
) -> list[dict[str, Any]]:
    """Keep only words that lie in audio no earlier window has finalized.

    Successive windows overlap, so the shared audio is transcribed again, often with
    slightly different wording ("to fix him" / "to fix a minor bug"). Matching by text
    leaves those near-duplicates in (in a real call 23% of words were repeats), which
    corrupts word counts, speaking rate and pause measurements. So the rule is by time:

    * a word whose midpoint is at or before ``through_seconds`` is already covered and is
      dropped, whatever it says (the first transcription of that audio wins);
    * a word after ``through_seconds`` is new speech and is kept even if it repeats
      earlier wording, so genuine repetition survives;
    * Whisper timestamps drift a little between windows, so for words that begin within
      ``boundary_seconds`` of the boundary a text check also drops an exact repeat of the
      words just finalized;
    * a word without timestamps is kept: losing real speech is worse than a duplicate a
      reviewer can see.
    """
    kept: list[dict[str, Any]] = []
    for w in words:
        start, end = w.get("start"), w.get("end")
        if start is None or end is None:
            kept.append(w)
            continue
        if (float(start) + float(end)) / 2.0 <= through_seconds:
            continue
        kept.append(w)

    lead = 0
    for w in kept:
        start = w.get("start")
        if start is None or float(start) >= through_seconds + boundary_seconds:
            break
        lead += 1
    if lead:
        remaining = _dedupe_token_suffix(existing_tokens, [w["text"] for w in kept[:lead]])
        kept = kept[lead - len(remaining):]
    return kept


def _dedupe_token_suffix(existing: list[str], incoming: list[str]) -> list[str]:
    """Remove overlapping prefix of ``incoming`` that matches a suffix of ``existing``."""
    if not incoming:
        return []
    if not existing:
        return incoming
    max_k = min(len(existing), len(incoming))
    for k in range(max_k, 0, -1):
        if [_norm(t) for t in existing[-k:]] == [_norm(t) for t in incoming[:k]]:
            return incoming[k:]
    return incoming


def _norm(token: str) -> str:
    """Compare words ignoring case and punctuation ("it's..." == "it's", "Hey," == "hey")."""
    return "".join(ch for ch in token.lower() if ch.isalnum() or ch == "'").strip("'")


def ensure_active(session: LiveSession) -> None:
    if session.status != "active":
        raise LiveSessionError("session_not_active", "Live session is not active")
