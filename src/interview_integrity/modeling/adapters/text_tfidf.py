"""TF-IDF + logistic regression text-authorship adapter.

Policy: train offline, export once, load for inference. The vectorizer and
classifier are exported together so that no vocabulary is ever fit on live
input. This adapter never calls `TfidfVectorizer.fit` at score time.

Target: HANSEN-TT style human-vs-AI authorship on written short text. This is
*not* an AI-assistance detector; see `reports/hansen/` for scope.
"""
from __future__ import annotations

import json
import pickle
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable, Sequence

from .base import (
    AdapterSchemaError,
    ArtifactMissingError,
    BundleMetadata,
    Prediction,
    pickle_sha256,
    read_metadata,
)

BUNDLE_NAME = "text_tfidf_lr_v1"
SCHEMA_VERSION = 1
MAX_TOKENS = 512
LABELS = {"HUMAN": 0, "AI": 1}


def _clip(text: str) -> str:
    return " ".join(text.split()[:MAX_TOKENS])


@dataclass
class TfidfLrAdapter:
    """Loads a frozen TF-IDF + LR bundle and scores text.

    The adapter refuses to score until `load()` has succeeded against a
    trust-gated bundle directory. Scoring never mutates the vectorizer.
    """

    bundle_name: str = BUNDLE_NAME
    metadata: BundleMetadata | None = None
    # SHA-256 of the loaded pickle: an integrity record for reports, never a trust signal.
    artifact_sha256: str | None = None
    _pipeline: object | None = None

    def is_ready(self) -> bool:
        return self._pipeline is not None and self.metadata is not None

    @property
    def model_version(self) -> str:
        """Identify the artifact, not the code: the digest is what changed if scores do."""
        if self.metadata is None:
            return "unloaded"
        schema = f"v{self.metadata.schema_version}"
        if self.artifact_sha256:
            return f"{schema}+sha256:{self.artifact_sha256[:12]}"
        return schema

    def load(self, bundle_dir: Path, *, trusted_roots: Sequence[Path] | None = None) -> None:
        """Load a bundle from an explicitly trusted root.

        ``trusted_roots=None`` falls back to the configured environment roots; an
        install with none configured can load nothing. See adapters.base trust model.
        """
        metadata = read_metadata(
            bundle_dir,
            expected_bundle_name=BUNDLE_NAME,
            expected_schema_version=SCHEMA_VERSION,
            trusted_roots=trusted_roots,
        )
        if metadata.classifier != "logistic_regression":
            raise AdapterSchemaError(
                f"text_tfidf bundle must declare classifier=logistic_regression; "
                f"found {metadata.classifier!r}"
            )
        if metadata.label_mapping != LABELS:
            raise AdapterSchemaError(
                "text_tfidf bundle label_mapping must be {'HUMAN':0,'AI':1}"
            )
        with (Path(bundle_dir) / "model.pkl").open("rb") as handle:
            pipeline = pickle.load(handle)
        if not hasattr(pipeline, "predict_proba") or not hasattr(pipeline, "named_steps"):
            raise AdapterSchemaError("pickle does not look like a sklearn Pipeline")
        if "tfidfvectorizer" not in pipeline.named_steps:
            raise AdapterSchemaError(
                "pipeline must contain a TfidfVectorizer step named 'tfidfvectorizer'"
            )
        self.metadata = metadata
        self.artifact_sha256 = pickle_sha256(Path(bundle_dir) / "model.pkl")
        self._pipeline = pipeline

    def score_texts(self, texts: Sequence[str]) -> list[Prediction]:
        if self._pipeline is None or self.metadata is None:
            raise ArtifactMissingError(
                "TF-IDF adapter has no loaded bundle; call load(bundle_dir) first"
            )
        predictions: list[Prediction] = []
        scorable_indices: list[int] = []
        clipped: list[str] = []
        for index, raw in enumerate(texts):
            if not isinstance(raw, str):
                raise AdapterSchemaError("every input must be a string")
            stripped = raw.strip()
            if not stripped:
                predictions.append(Prediction(status="empty_input", score=None, label=None))
                continue
            predictions.append(Prediction(status="pending", score=None, label=None))
            scorable_indices.append(index)
            clipped.append(_clip(stripped))
        if scorable_indices:
            # transform-then-predict: never calls fit on live input.
            probabilities = self._pipeline.predict_proba(clipped)[:, LABELS["AI"]]
            for order, index in enumerate(scorable_indices):
                probability = float(probabilities[order])
                predictions[index] = Prediction(
                    status="scored",
                    score=probability,
                    label="AI" if probability >= 0.5 else "HUMAN",
                    extras={"ai_probability": probability},
                )
        return predictions


def train_and_export(
    *,
    train_rows: Iterable[dict],
    bundle_dir: Path,
    training_dataset: str,
    notes: str = "",
) -> BundleMetadata:
    """Fit a TF-IDF + LR pipeline on `train_rows` and save it to `bundle_dir`.

    `train_rows` is an iterable of `{"label": 0|1, "text": str}` dicts. Callers
    are responsible for decontaminating training text against any test split
    that will later evaluate this bundle; see
    `reports/hansen/hansen-tfidf-training-2026-10-23.md` for the audited recipe.

    This function must NOT be called inside an interview; it is an offline step.
    """
    try:
        import numpy  # noqa: F401
        import sklearn
        from sklearn.feature_extraction.text import TfidfVectorizer
        from sklearn.linear_model import LogisticRegression
        from sklearn.pipeline import make_pipeline
    except ImportError as exc:  # pragma: no cover - env dependent
        raise ImportError("sklearn and numpy are required for offline training") from exc
    import numpy

    rows = list(train_rows)
    if not rows:
        raise ValueError("train_rows must be nonempty")
    texts: list[str] = []
    labels: list[int] = []
    for row in rows:
        label = row.get("label")
        text = row.get("text")
        if label not in (0, 1):
            raise ValueError("each training row needs label in {0,1}")
        if not isinstance(text, str) or not text.strip():
            raise ValueError("each training row needs nonempty text")
        texts.append(_clip(text))
        labels.append(int(label))
    if set(labels) != {0, 1}:
        raise ValueError("training data must contain both labels")

    pipeline = make_pipeline(
        TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_features=50_000, sublinear_tf=True),
        LogisticRegression(C=1, max_iter=200, solver="liblinear", random_state=0),
    )
    pipeline.fit(texts, labels)

    bundle_dir = Path(bundle_dir)
    if bundle_dir.exists():
        raise ValueError(
            f"bundle directory already exists: {bundle_dir} — refuse to overwrite"
        )
    bundle_dir.mkdir(parents=True)
    metadata = BundleMetadata(
        bundle_name=BUNDLE_NAME,
        schema_version=SCHEMA_VERSION,
        feature_names=("__tfidf_vocabulary__",),
        label_mapping=dict(LABELS),
        classifier="logistic_regression",
        score_type="uncalibrated_probability",
        trained_at=datetime.now(timezone.utc).isoformat(timespec="seconds"),
        sklearn_version=sklearn.__version__,
        numpy_version=numpy.__version__,
        training_dataset=training_dataset,
        training_rows=len(rows),
        notes=notes,
        extra={
            "max_tokens": MAX_TOKENS,
            "vectorizer": "word unigram/bigram TF-IDF, 50k cap, sublinear_tf, min_df=2",
            "warning": (
                "Text-authorship score. Not calibrated for interview AI-assistance. "
                "Do not use probability as a cheating confidence."
            ),
        },
    )
    (bundle_dir / "metadata.json").write_text(
        json.dumps(metadata.to_dict(), indent=2) + "\n", encoding="utf-8"
    )
    with (bundle_dir / "model.pkl").open("wb") as handle:
        pickle.dump(pipeline, handle)
    return metadata
