"""Audio delivery adapter over the project's existing Silero/prosody RBF SVM bundle.

Deliberately NOT a new bundle format. The trained artifact is the one
``modeling.audio_baseline`` writes: a pickled dict with ``classifier``,
``feature_names``, ``labels`` and a fitted ``pipeline``, beside a ``metrics.json``.
Validation and inference delegate to ``modeling.audio_predict`` so the live path and
the offline evaluation path cannot drift apart.

Window policy — the reason this adapter refuses more often than it predicts:

The SVM was trained on **complete 30-second windows**, capped at the first 120
seconds (``audio_predict.WINDOW_SECONDS`` / ``MAX_WINDOWS``). The live path produces
~8-second rolling windows. Feeding those into this model would be an unevaluated
change of input distribution, so this adapter abstains with ``window_too_short``
until a full 30 seconds of attributable speech has accumulated. Changing that
threshold requires re-running the offline evaluation, not editing a constant here.

The pickle still executes arbitrary code on load, so the trusted-root gate from
``.base`` applies exactly as it does to the text bundle.
"""

from __future__ import annotations

import json
import pickle
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Sequence

from .base import (
    AdapterSchemaError,
    ArtifactMissingError,
    Prediction,
    UntrustedArtifactError,
    assert_trusted,
    pickle_sha256,
)

BUNDLE_NAME = "audio_delivery_silero_prosody_svm"
#: Minimum complete-window audio this model may be applied to, in seconds.
MIN_WINDOW_SECONDS = 30.0


@dataclass
class AudioDeliveryAdapter:
    """Loads the project's audio delivery SVM bundle and scores feature windows."""

    bundle_name: str = BUNDLE_NAME
    bundle: dict[str, Any] | None = None
    metrics: dict[str, Any] | None = None
    artifact_sha256: str | None = None
    feature_names: tuple[str, ...] = field(default_factory=tuple)

    def is_ready(self) -> bool:
        return self.bundle is not None

    # ------------------------------------------------------------------ loading

    def load(self, bundle_dir: Path, *, trusted_roots: Sequence[Path] | None = None) -> None:
        """Load ``model.pkl`` written by ``modeling.audio_baseline``.

        Raises UntrustedArtifactError unless the bundle sits under a declared
        trusted root: this unpickles a fitted sklearn pipeline.
        """
        resolved = assert_trusted(bundle_dir, trusted_roots)
        model_path = resolved / "model.pkl"
        if not model_path.is_file():
            raise ArtifactMissingError(f"model.pkl missing in {resolved}")

        with model_path.open("rb") as handle:
            bundle = pickle.load(handle)
        if not isinstance(bundle, dict):
            raise AdapterSchemaError(
                f"expected the audio_baseline dict bundle, got {type(bundle).__name__}"
            )

        # Delegate the real check: classifier kind, exact feature tuple, label map,
        # class order and input width must all match training.
        from ..audio_predict import FEATURE_NAMES, validate_bundle

        try:
            validate_bundle(bundle)
        except Exception as exc:  # noqa: BLE001
            raise AdapterSchemaError(f"bundle does not match the trained schema: {exc}") from exc

        metrics_path = resolved / "metrics.json"
        metrics = None
        if metrics_path.is_file():
            try:
                metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError) as exc:
                raise AdapterSchemaError(f"metrics.json is unreadable: {exc}") from exc

        self.bundle = bundle
        self.metrics = metrics
        self.feature_names = tuple(FEATURE_NAMES)
        self.artifact_sha256 = pickle_sha256(model_path)

    @property
    def model_version(self) -> str:
        """Identify the artifact, not the code: the digest is what changed if results do."""
        if self.artifact_sha256:
            return f"sha256:{self.artifact_sha256[:12]}"
        return "unloaded"

    # ------------------------------------------------------------------ scoring

    def required_features(self) -> tuple[str, ...]:
        return self.feature_names

    def missing_features(self, features: dict[str, Any]) -> tuple[str, ...]:
        return tuple(name for name in self.feature_names if name not in features)

    def score_window(
        self,
        features: dict[str, Any],
        *,
        window_seconds: float,
        has_speech: bool = True,
    ) -> Prediction:
        """Score one feature window, abstaining rather than extrapolating.

        Abstentions (``status != "scored"``) never carry a score. In particular a
        window shorter than the trained 30 seconds, or one missing features because
        the extractor could not run, is an abstention and not a low score.
        """
        if self.bundle is None:
            raise ArtifactMissingError(
                "audio delivery adapter has no loaded bundle; call load(bundle_dir) first"
            )
        if window_seconds + 1e-6 < MIN_WINDOW_SECONDS:
            return Prediction(
                status="window_too_short",
                score=None,
                label=None,
                extras={
                    "window_seconds": round(float(window_seconds), 3),
                    "required_seconds": MIN_WINDOW_SECONDS,
                    "detail": (
                        "model was trained on complete 30 s windows; scoring a shorter "
                        "window would be an unevaluated change of input distribution"
                    ),
                },
            )
        if not has_speech:
            return Prediction(status="insufficient_speech", score=None, label=None)

        missing = self.missing_features(features)
        if missing:
            return Prediction(
                status="features_unavailable",
                score=None,
                label=None,
                extras={"missing_features": list(missing[:8]), "missing_count": len(missing)},
            )

        from ..audio_predict import predict_features

        try:
            result = predict_features(self.bundle, features, has_speech=has_speech)
        except ValueError as exc:
            # Bad/unusable feature values are a failure to report, not a 0.
            return Prediction(status="failed", score=None, label=None,
                              extras={"detail": str(exc)})

        if result.get("status") != "predicted":
            return Prediction(status=str(result.get("status") or "failed"), score=None, label=None)
        return Prediction(
            status="scored",
            score=result.get("decision_margin"),
            label=result.get("prediction"),
            extras={
                "decision_margin": result.get("decision_margin"),
                "score_type": "uncalibrated_svm_decision_margin",
                "window_seconds": round(float(window_seconds), 3),
            },
        )

    def complete_windows_for(self, sample_count: int) -> list[tuple[int, int]]:
        """The same complete-window segmentation training used."""
        from ..audio_predict import complete_windows

        return complete_windows(sample_count)
