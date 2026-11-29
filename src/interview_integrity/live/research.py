"""Research-model boundaries for live mode, backed by the real trained adapters.

Each adapter attempts real inference and degrades to an explicit unavailable or
insufficient status. Rules that hold on every path:

* A missing dependency, a missing artifact, an untrusted artifact path, a window
  the model was not trained for, or an exception are all reported as themselves.
  None of them becomes a score, a zero, or "no elevated signal".
* ``raw_score`` is populated only when ``status == "available"``.
* ``is_cheating_probability`` stays False. These are authorship and delivery-mode
  research signals. Neither is a probability that anyone cheated, and the field
  exists so a consumer cannot quietly reinterpret them as one.
* Bundles load from an explicitly trusted root only, and the loaded model is cached
  per adapter instance so inference does not re-read the artifact per window.

Inference runs on the AnalysisScheduler's worker thread (see ``live.analysis``), not
on the capture or transcription path.
"""

from __future__ import annotations

import logging
import os
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Any

log = logging.getLogger(__name__)

#: Where to look for locally trained bundles. Each adapter names its own subdirectory.
BUNDLE_ROOT_ENV = "INTERVIEW_INTEGRITY_MODEL_BUNDLES"

AVAILABLE = "available"
UNAVAILABLE = "model_unavailable"
INSUFFICIENT = "insufficient_evidence"
FAILED = "failed"


@dataclass(frozen=True)
class ResearchModelResult:
    model_id: str
    research_target: str
    status: str  # available | model_unavailable | insufficient_evidence | failed
    label: str | None
    evidence: str
    raw_score: float | None = None
    model_version: str | None = None
    #: True only for the clearly-labelled stand-ins in ``live.analysis``.
    is_fixture: bool = False
    #: Set when a prediction came from a real trained artifact on disk.
    used_real_artifact: bool = False
    score_type: str | None = None
    details: dict[str, Any] | None = None

    def __post_init__(self) -> None:
        if self.status != AVAILABLE and self.raw_score is not None:
            raise ValueError(
                f"{self.model_id}: raw_score must be None unless status is {AVAILABLE!r} "
                f"(got status={self.status!r})"
            )

    def to_dict(self) -> dict[str, Any]:
        return {
            "model_id": self.model_id,
            "model_version": self.model_version,
            "research_target": self.research_target,
            "status": self.status,
            "label": self.label,
            "evidence": self.evidence,
            "raw_score": self.raw_score,
            "score_type": self.score_type,
            "is_fixture": self.is_fixture,
            "used_real_artifact": self.used_real_artifact,
            "details": dict(self.details or {}),
            # Explicitly not a cheating / rejection signal.
            "is_cheating_probability": False,
        }


def configured_bundle_root() -> Path | None:
    raw = (os.environ.get(BUNDLE_ROOT_ENV) or "").strip()
    return Path(raw).expanduser() if raw else None


class _CachedAdapter:
    """Loads a bundle once per process and remembers why it could not load."""

    bundle_subdir = ""

    def __init__(self, *, bundle_dir: Path | None = None, trusted_roots=None) -> None:
        self._bundle_dir = Path(bundle_dir) if bundle_dir else None
        self._trusted_roots = trusted_roots
        self._adapter: Any | None = None
        self._unavailable_reason: str | None = None
        self._lock = threading.Lock()

    def _resolve_bundle_dir(self) -> Path | None:
        if self._bundle_dir is not None:
            return self._bundle_dir
        root = configured_bundle_root()
        return (root / self.bundle_subdir) if root else None

    def _build(self):  # pragma: no cover - overridden
        raise NotImplementedError

    def adapter(self):
        """Return the loaded adapter, or None with ``unavailable_reason`` set."""
        with self._lock:
            if self._adapter is not None or self._unavailable_reason is not None:
                return self._adapter
            bundle_dir = self._resolve_bundle_dir()
            if bundle_dir is None:
                self._unavailable_reason = (
                    f"no model bundle directory configured; set {BUNDLE_ROOT_ENV} to a "
                    "trusted directory holding locally trained bundles"
                )
                return None
            if not Path(bundle_dir).is_dir():
                self._unavailable_reason = f"bundle directory does not exist: {bundle_dir}"
                return None
            try:
                self._adapter = self._build()
            except ImportError as exc:
                self._unavailable_reason = f"optional dependency missing: {exc}"
            except Exception as exc:  # noqa: BLE001
                # Untrusted path, schema mismatch, unreadable artifact, ...
                self._unavailable_reason = f"{type(exc).__name__}: {exc}"
                log.warning("research adapter %s unavailable: %s", self.bundle_subdir, exc)
            return self._adapter

    @property
    def unavailable_reason(self) -> str | None:
        return self._unavailable_reason

    @property
    def model_version(self) -> str | None:
        return getattr(self._adapter, "model_version", None) if self._adapter else None


class AudioDeliveryResearchAdapter(_CachedAdapter):
    """Reading-like vs spontaneous delivery, via the Silero/prosody RBF SVM bundle."""

    model_id = "audio-delivery-research"
    research_target = "reading_vs_spontaneous_delivery"
    bundle_subdir = "audio_delivery_silero_prosody_svm"

    def _build(self):
        from ..modeling.adapters.audio_delivery import AudioDeliveryAdapter

        adapter = AudioDeliveryAdapter()
        adapter.load(self._resolve_bundle_dir(), trusted_roots=self._trusted_roots)
        return adapter

    def infer(
        self,
        *,
        speech_seconds: float,
        feature_summary: dict[str, Any] | None = None,
    ) -> ResearchModelResult:
        from ..modeling.adapters.audio_delivery import MIN_WINDOW_SECONDS

        def result(status, evidence, *, label=None, raw_score=None, score_type=None, details=None):
            return ResearchModelResult(
                model_id=self.model_id, research_target=self.research_target, status=status,
                label=label, evidence=evidence, raw_score=raw_score, score_type=score_type,
                model_version=self.model_version, used_real_artifact=status == AVAILABLE,
                details=details,
            )

        # Window policy before anything else: the model was trained on complete 30 s
        # windows, so a shorter one is not a weak prediction, it is no prediction.
        if speech_seconds + 1e-6 < MIN_WINDOW_SECONDS:
            return result(
                INSUFFICIENT,
                f"Needs {MIN_WINDOW_SECONDS:.0f} s of attributable speech; "
                f"have {speech_seconds:.1f} s. The delivery model was trained on complete "
                "30 s windows and is not applied to shorter ones.",
                details={"speech_seconds": round(float(speech_seconds), 2),
                         "required_seconds": MIN_WINDOW_SECONDS},
            )

        adapter = self.adapter()
        if adapter is None:
            return result(
                UNAVAILABLE,
                f"Audio delivery model is not available: {self.unavailable_reason}. "
                "No delivery score is produced.",
            )

        features = dict(feature_summary or {})
        try:
            prediction = adapter.score_window(
                features, window_seconds=float(speech_seconds), has_speech=True
            )
        except Exception as exc:  # noqa: BLE001
            log.exception("audio delivery inference failed")
            return result(FAILED, f"Audio delivery inference failed: {type(exc).__name__}")

        if prediction.status == "scored":
            return result(
                AVAILABLE,
                f"Delivery model scored a {speech_seconds:.0f} s window as {prediction.label}. "
                "This is a delivery-mode research signal, not evidence of assistance.",
                label=prediction.label, raw_score=prediction.score,
                score_type=prediction.extras.get("score_type"), details=dict(prediction.extras),
            )
        status = INSUFFICIENT if prediction.status in (
            "window_too_short", "insufficient_speech", "features_unavailable"
        ) else FAILED
        return result(
            status,
            f"Audio delivery model abstained ({prediction.status}). No score was produced.",
            details=dict(prediction.extras),
        )


class TranscriptAuthorshipResearchAdapter(_CachedAdapter):
    """AI-authored vs human-authored text patterns, via the TF-IDF/LR bundle."""

    model_id = "transcript-authorship-research"
    research_target = "ai_vs_human_written_text"
    bundle_subdir = "text_tfidf_lr_v1"
    #: Below this the TF-IDF signal is noise, so the adapter abstains.
    min_words = 20

    def _build(self):
        from ..modeling.adapters.text_tfidf import TfidfLrAdapter

        adapter = TfidfLrAdapter()
        adapter.load(self._resolve_bundle_dir(), trusted_roots=self._trusted_roots)
        return adapter

    def infer(self, *, transcript_text: str) -> ResearchModelResult:
        def result(status, evidence, *, label=None, raw_score=None, score_type=None, details=None):
            return ResearchModelResult(
                model_id=self.model_id, research_target=self.research_target, status=status,
                label=label, evidence=evidence, raw_score=raw_score, score_type=score_type,
                model_version=self.model_version, used_real_artifact=status == AVAILABLE,
                details=details,
            )

        words = [w for w in (transcript_text or "").split() if w]
        if len(words) < self.min_words:
            return result(
                INSUFFICIENT,
                f"Needs at least {self.min_words} transcript words; have {len(words)}.",
                details={"words": len(words), "required_words": self.min_words},
            )

        adapter = self.adapter()
        if adapter is None:
            return result(
                UNAVAILABLE,
                f"Text authorship model is not available: {self.unavailable_reason}. "
                "No authorship score is produced.",
            )

        try:
            (prediction,) = adapter.score_texts([" ".join(words)])
        except Exception as exc:  # noqa: BLE001
            log.exception("transcript authorship inference failed")
            return result(FAILED, f"Text authorship inference failed: {type(exc).__name__}")

        if prediction.status == "scored":
            return result(
                AVAILABLE,
                f"Authorship model scored {len(words)} words as {prediction.label}. This is a "
                "text-authorship research signal about writing style, NOT a probability "
                "that the candidate used AI during the interview.",
                label=prediction.label, raw_score=prediction.score,
                score_type="uncalibrated_probability", details=dict(prediction.extras),
            )
        status = INSUFFICIENT if prediction.status in (
            "empty_input", "too_short", "over_token_limit"
        ) else FAILED
        return result(
            status,
            f"Text authorship model abstained ({prediction.status}). No score was produced.",
            details=dict(prediction.extras),
        )
