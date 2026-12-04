"""Real train -> export -> load -> predict round-trips for the model adapters.

These run actual numpy/scikit-learn (declared in the `research-models` extra), not
mocks, so they establish that the adapter plumbing is correct: the exported bundle
reloads, the vectorizer is never refit at score time, abstentions carry no score,
and the provenance gate refuses artifacts from untrusted paths.

They establish IMPLEMENTATION CORRECTNESS ONLY. The fixtures are tiny synthetic
strings with a deliberately trivial separation, so nothing here says anything about
detector quality, and no accuracy number from this file may be reported as a
real-world detection rate.
"""

from __future__ import annotations

import json
import pickle
from pathlib import Path

import pytest

from interview_integrity.modeling.adapters.base import (
    AdapterSchemaError,
    ArtifactMissingError,
    UntrustedArtifactError,
    assert_trusted,
    configured_trusted_roots,
    pickle_sha256,
    TRUSTED_ROOTS_ENV,
)
from interview_integrity.modeling.adapters.text_tfidf import (
    BUNDLE_NAME,
    LABELS,
    MAX_TOKENS,
    SCHEMA_VERSION,
    TfidfLrAdapter,
    train_and_export,
)

# Synthetic, trivially separable fixtures. NOT a benchmark.
HUMAN_ROWS = [
    "um so i guess i would start by like checking the logs you know",
    "yeah i mean honestly i'd probably just try restarting it first",
    "hmm let me think uh maybe i'd look at the database indexes",
    "i dunno, i'd ask a teammate before touching production stuff",
    "so basically you kinda have to read the stack trace first right",
    "i think i think i'd roll it back and then investigate after",
]
AI_ROWS = [
    "To resolve this issue, I would first examine the application logs systematically.",
    "There are three primary considerations when approaching this architecture problem.",
    "I would begin by establishing clear requirements, then evaluate each tradeoff.",
    "This approach offers several advantages, including improved maintainability.",
    "First, I would isolate the failing component. Second, I would add instrumentation.",
    "The optimal solution balances performance characteristics against complexity.",
]


def train_rows() -> list[dict]:
    return (
        [{"label": LABELS["HUMAN"], "text": t} for t in HUMAN_ROWS]
        + [{"label": LABELS["AI"], "text": t} for t in AI_ROWS]
    )


@pytest.fixture
def bundle(tmp_path) -> tuple[Path, Path]:
    """Train and export a real bundle under a trusted root. Returns (root, bundle_dir)."""
    root = tmp_path / "trusted"
    root.mkdir()
    bundle_dir = root / "text_tfidf_lr_v1"
    train_and_export(
        train_rows=train_rows(),
        bundle_dir=bundle_dir,
        training_dataset="synthetic-unit-test",
        notes="tiny synthetic fixture; not a benchmark",
    )
    return root, bundle_dir


# ------------------------------------------------------------------ round trip

def test_train_export_load_predict_round_trip(bundle):
    root, bundle_dir = bundle
    assert (bundle_dir / "metadata.json").is_file()
    assert (bundle_dir / "model.pkl").is_file()

    adapter = TfidfLrAdapter()
    assert adapter.is_ready() is False
    adapter.load(bundle_dir, trusted_roots=[root])
    assert adapter.is_ready() is True

    predictions = adapter.score_texts(
        ["um so i guess i'd like check the logs you know", AI_ROWS[0]]
    )
    assert [p.status for p in predictions] == ["scored", "scored"]
    for prediction in predictions:
        assert prediction.score is not None
        assert 0.0 <= prediction.score <= 1.0
        assert prediction.label in ("HUMAN", "AI")
        assert prediction.extras["ai_probability"] == pytest.approx(prediction.score)


def test_exported_metadata_describes_the_artifact_honestly(bundle):
    _root, bundle_dir = bundle
    meta = json.loads((bundle_dir / "metadata.json").read_text())

    assert meta["bundle_name"] == BUNDLE_NAME
    assert meta["schema_version"] == SCHEMA_VERSION
    assert meta["label_mapping"] == LABELS
    assert meta["training_rows"] == len(train_rows())
    assert meta["training_dataset"] == "synthetic-unit-test"
    # The score must not be presentable as a calibrated or cheating probability.
    assert meta["score_type"] == "uncalibrated_probability"
    assert "cheating" in meta["extra"]["warning"].lower()
    # Runtime versions must be recorded so a stale bundle is identifiable.
    assert meta["sklearn_version"] and meta["numpy_version"]


def test_reloaded_bundle_is_deterministic_across_processes(bundle, tmp_path):
    """A fresh adapter on the same bundle must produce identical scores."""
    root, bundle_dir = bundle
    texts = HUMAN_ROWS[:2] + AI_ROWS[:2]

    first = [p.score for p in _load(root, bundle_dir).score_texts(texts)]
    second = [p.score for p in _load(root, bundle_dir).score_texts(texts)]
    assert first == second


def _load(root: Path, bundle_dir: Path) -> TfidfLrAdapter:
    adapter = TfidfLrAdapter()
    adapter.load(bundle_dir, trusted_roots=[root])
    return adapter


def test_vectorizer_is_never_refit_at_score_time(bundle):
    """Scoring must not change the loaded vocabulary (no fit on live input)."""
    root, bundle_dir = bundle
    adapter = _load(root, bundle_dir)
    vectorizer = adapter._pipeline.named_steps["tfidfvectorizer"]
    before = dict(vectorizer.vocabulary_)

    adapter.score_texts(["a completely unseen sentence with novel vocabulary tokens"])
    assert dict(vectorizer.vocabulary_) == before


def test_long_input_is_clipped_not_rejected(bundle):
    root, bundle_dir = bundle
    adapter = _load(root, bundle_dir)
    long_text = " ".join(["token"] * (MAX_TOKENS * 3))
    (prediction,) = adapter.score_texts([long_text])
    assert prediction.status == "scored"


# ------------------------------------------------------------------ abstention

def test_empty_input_abstains_without_a_score(bundle):
    root, bundle_dir = bundle
    adapter = _load(root, bundle_dir)
    predictions = adapter.score_texts(["", "   ", "\n\t"])
    assert [p.status for p in predictions] == ["empty_input"] * 3
    for prediction in predictions:
        assert prediction.score is None, "an abstention must never carry a score"
        assert prediction.label is None


def test_abstention_is_not_a_low_score(bundle):
    """Missing input must not read as 'probably human' / no risk."""
    root, bundle_dir = bundle
    adapter = _load(root, bundle_dir)
    (empty,) = adapter.score_texts([""])
    assert empty.score is None, "no score at all, rather than a low score"
    assert empty.status == "empty_input"
    assert empty.label is None, "no label either: absence of input is not evidence of a human"


def test_scoring_before_load_raises_instead_of_returning_zero():
    adapter = TfidfLrAdapter()
    with pytest.raises(ArtifactMissingError):
        adapter.score_texts(["anything"])


def test_non_string_input_is_rejected(bundle):
    root, bundle_dir = bundle
    adapter = _load(root, bundle_dir)
    with pytest.raises(AdapterSchemaError):
        adapter.score_texts([123])  # type: ignore[list-item]


# ------------------------------------------------------------------ provenance

def test_untrusted_path_is_refused_even_with_valid_metadata_and_digest(bundle, tmp_path):
    """The whole point: a perfect metadata.json does not make a pickle loadable."""
    root, bundle_dir = bundle
    digest = pickle_sha256(bundle_dir / "model.pkl")
    assert len(digest) == 64

    # Copy the *valid* bundle somewhere the operator never declared trusted.
    elsewhere = tmp_path / "downloads" / "text_tfidf_lr_v1"
    elsewhere.mkdir(parents=True)
    for name in ("metadata.json", "model.pkl"):
        (elsewhere / name).write_bytes((bundle_dir / name).read_bytes())
    assert pickle_sha256(elsewhere / "model.pkl") == digest, "byte-identical copy"

    adapter = TfidfLrAdapter()
    with pytest.raises(UntrustedArtifactError):
        adapter.load(elsewhere, trusted_roots=[root])


def test_no_trusted_roots_configured_loads_nothing(bundle, monkeypatch):
    _root, bundle_dir = bundle
    monkeypatch.delenv(TRUSTED_ROOTS_ENV, raising=False)
    assert configured_trusted_roots() == ()
    adapter = TfidfLrAdapter()
    with pytest.raises(UntrustedArtifactError):
        adapter.load(bundle_dir)  # falls back to env roots -> none -> refuse


def test_trusted_roots_come_from_the_environment(bundle, monkeypatch):
    root, bundle_dir = bundle
    monkeypatch.setenv(TRUSTED_ROOTS_ENV, str(root))
    assert configured_trusted_roots() == (root.resolve(),)
    adapter = TfidfLrAdapter()
    adapter.load(bundle_dir)
    assert adapter.is_ready()


def test_symlink_cannot_escape_a_trusted_root(bundle, tmp_path):
    root, bundle_dir = bundle
    outside = tmp_path / "outside"
    outside.mkdir()
    link = root / "sneaky"
    link.symlink_to(outside, target_is_directory=True)
    with pytest.raises(UntrustedArtifactError):
        assert_trusted(link, [root])


def test_dotdot_cannot_escape_a_trusted_root(bundle, tmp_path):
    root, _bundle_dir = bundle
    with pytest.raises(UntrustedArtifactError):
        assert_trusted(root / ".." / "outside", [root])


def test_missing_metadata_refuses_to_open_the_pickle(tmp_path):
    root = tmp_path / "trusted"
    bundle_dir = root / "text_tfidf_lr_v1"
    bundle_dir.mkdir(parents=True)
    (bundle_dir / "model.pkl").write_bytes(pickle.dumps({"not": "a pipeline"}))
    adapter = TfidfLrAdapter()
    with pytest.raises(UntrustedArtifactError):
        adapter.load(bundle_dir, trusted_roots=[root])


def test_bundle_name_and_schema_mismatch_are_refused(bundle):
    root, bundle_dir = bundle
    meta = json.loads((bundle_dir / "metadata.json").read_text())

    meta_wrong_name = dict(meta, bundle_name="some_other_bundle")
    (bundle_dir / "metadata.json").write_text(json.dumps(meta_wrong_name))
    with pytest.raises(AdapterSchemaError):
        TfidfLrAdapter().load(bundle_dir, trusted_roots=[root])

    meta_wrong_schema = dict(meta, schema_version=SCHEMA_VERSION + 99)
    (bundle_dir / "metadata.json").write_text(json.dumps(meta_wrong_schema))
    with pytest.raises(AdapterSchemaError):
        TfidfLrAdapter().load(bundle_dir, trusted_roots=[root])


def test_pickle_that_is_not_a_pipeline_is_refused(bundle):
    root, bundle_dir = bundle
    (bundle_dir / "model.pkl").write_bytes(pickle.dumps({"not": "a pipeline"}))
    with pytest.raises(AdapterSchemaError):
        TfidfLrAdapter().load(bundle_dir, trusted_roots=[root])


# ------------------------------------------------------------------ export guards

def test_export_refuses_to_overwrite_an_existing_bundle(bundle):
    _root, bundle_dir = bundle
    with pytest.raises(ValueError, match="refuse to overwrite"):
        train_and_export(train_rows=train_rows(), bundle_dir=bundle_dir,
                         training_dataset="synthetic-unit-test")


def test_export_requires_both_classes(tmp_path):
    rows = [{"label": LABELS["HUMAN"], "text": t} for t in HUMAN_ROWS]
    with pytest.raises(ValueError, match="both labels"):
        train_and_export(train_rows=rows, bundle_dir=tmp_path / "b",
                         training_dataset="synthetic-unit-test")


def test_export_rejects_empty_and_malformed_rows(tmp_path):
    with pytest.raises(ValueError, match="nonempty"):
        train_and_export(train_rows=[], bundle_dir=tmp_path / "a",
                         training_dataset="x")
    with pytest.raises(ValueError, match="label"):
        train_and_export(train_rows=[{"label": 7, "text": "hi"}],
                         bundle_dir=tmp_path / "b", training_dataset="x")
    with pytest.raises(ValueError, match="text"):
        train_and_export(train_rows=[{"label": 0, "text": "  "}],
                         bundle_dir=tmp_path / "c", training_dataset="x")
