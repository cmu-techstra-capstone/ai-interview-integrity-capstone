"""Desklib pretrained text-detector adapter.

This is an optional *challenger*. The weights are not trained in-house. The
adapter pins the model repo and revision used in Leo's benchmark, abstains on
inputs that do not fit the common token limit, and never executes publisher
custom code.

Real inference is reported as *blocked* until the Hugging Face cache for the
pinned revision is staged locally at a coordinator-assigned path.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

from .base import ArtifactMissingError, Prediction

DESKLIB_REPO = "desklib/ai-text-detector-v1.01"
DESKLIB_REVISION = "5fdea974cd4287c61674951ec78803aa274e2fb7"
COMMON_MAX_TOKENS = 512
MIN_WORDS = 10
SCORE_TYPE = "uncalibrated_sigmoid"


@dataclass
class DesklibAdapter:
    """Loads the Desklib DeBERTa head + weights from a local cache."""

    bundle_name: str = "text_desklib_pretrained"
    cache_dir: Path | None = None
    _tokenizer: object | None = None
    _model: object | None = None

    def is_ready(self) -> bool:
        return self._tokenizer is not None and self._model is not None

    def load(self, cache_dir: Path) -> None:
        """Load tokenizer + strict-state safetensors from a local cache.

        The adapter deliberately does not download; the coordinator must stage
        the cache at `cache_dir` matching `DESKLIB_REVISION`.
        """
        cache_dir = Path(cache_dir)
        if not cache_dir.exists():
            raise ArtifactMissingError(
                f"desklib cache missing at {cache_dir}; stage files for "
                f"{DESKLIB_REPO}@{DESKLIB_REVISION} before loading"
            )
        weights = cache_dir / "model.safetensors"
        config = cache_dir / "config.json"
        if not weights.exists() or not config.exists():
            raise ArtifactMissingError(
                "desklib cache must contain config.json and model.safetensors"
            )
        try:
            import torch  # noqa: F401
            from transformers import AutoTokenizer  # noqa: F401
        except ImportError as exc:
            raise ArtifactMissingError(
                "torch and transformers must be installed to load the Desklib bundle"
            ) from exc
        # Model construction is intentionally deferred to a dedicated helper to
        # keep this stub minimal; wiring the exact DeBERTa + mean-pooling head
        # is the follow-up when a staged cache lands.
        raise ArtifactMissingError(
            "Desklib loader not wired: real inference is blocked until the "
            "pinned Hugging Face cache is staged. "
            "See reports/beemo/desklib-20261022.md for the evaluation recipe."
        )

    def score_texts(self, texts: Sequence[str]) -> list[Prediction]:
        if not self.is_ready():
            raise ArtifactMissingError(
                "Desklib adapter has no loaded weights; load(cache_dir) required"
            )
        predictions: list[Prediction] = []
        for raw in texts:  # pragma: no cover - real inference path
            words = raw.split() if isinstance(raw, str) else []
            if len(words) < MIN_WORDS:
                predictions.append(Prediction(status="too_short", score=None, label=None))
                continue
            if len(words) > COMMON_MAX_TOKENS:
                predictions.append(
                    Prediction(status="over_token_limit", score=None, label=None)
                )
                continue
            # Scoring body intentionally omitted; adds nothing until a staged
            # cache exists and the pinned revision is validated end-to-end.
            raise ArtifactMissingError(
                "Desklib scoring not wired; load path must complete first"
            )
        return predictions
