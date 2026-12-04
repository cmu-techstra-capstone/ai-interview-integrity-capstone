"""live/research.py against real trained artifacts, and against their absence.

The distinction this file exists to pin: a result carrying a score must also carry
``used_real_artifact: True`` and a model_version identifying the artifact on disk.
Everything else -- missing bundle, untrusted path, short window, missing features,
exception -- must be an explicit abstention with raw_score None.
"""

from __future__ import annotations

import pickle

import pytest

from interview_integrity.live.analysis import (
    AudioTarget,
    FixtureAudioAdapter,
    FixtureTextAdapter,
    TextTarget,
    default_targets,
)
from interview_integrity.live.research import (
    AVAILABLE,
    BUNDLE_ROOT_ENV,
    FAILED,
    INSUFFICIENT,
    UNAVAILABLE,
    AudioDeliveryResearchAdapter,
    ResearchModelResult,
    TranscriptAuthorshipResearchAdapter,
)
from interview_integrity.modeling.adapters.audio_delivery import (
    MIN_WINDOW_SECONDS,
    AudioDeliveryAdapter,
)
from interview_integrity.modeling.adapters.base import UntrustedArtifactError
from interview_integrity.modeling.adapters.text_tfidf import train_and_export
from interview_integrity.modeling.audio_predict import FEATURE_NAMES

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
LONG_TEXT = " ".join(AI_ROWS)


@pytest.fixture
def text_bundle(tmp_path):
    """A REAL trained TF-IDF bundle under a trusted root."""
    root = tmp_path / "trusted"
    root.mkdir()
    bundle_dir = root / "text_tfidf_lr_v1"
    train_and_export(
        train_rows=[{"label": 0, "text": t} for t in HUMAN_ROWS]
                   + [{"label": 1, "text": t} for t in AI_ROWS],
        bundle_dir=bundle_dir, training_dataset="synthetic-unit-test",
    )
    return root, bundle_dir


# --------------------------------------------------------- result invariants

def test_a_non_available_result_cannot_carry_a_score():
    with pytest.raises(ValueError, match="raw_score must be None"):
        ResearchModelResult(model_id="m", research_target="t", status=UNAVAILABLE,
                            label=None, evidence="e", raw_score=0.0)


def test_every_result_denies_being_a_cheating_probability():
    adapter = TranscriptAuthorshipResearchAdapter(bundle_dir=None)
    payload = adapter.infer(transcript_text="too short").to_dict()
    assert payload["is_cheating_probability"] is False
    assert payload["raw_score"] is None


# --------------------------------------------------------- real text artifact

def test_text_adapter_scores_with_a_real_artifact_and_says_so(text_bundle):
    root, bundle_dir = text_bundle
    adapter = TranscriptAuthorshipResearchAdapter(bundle_dir=bundle_dir, trusted_roots=[root])
    result = adapter.infer(transcript_text=LONG_TEXT)

    assert result.status == AVAILABLE, result.evidence
    assert result.raw_score is not None and 0.0 <= result.raw_score <= 1.0
    assert result.label in ("AI", "HUMAN")
    assert result.used_real_artifact is True
    assert result.is_fixture is False
    assert result.score_type == "uncalibrated_probability"
    assert result.model_version, "a real prediction must identify its artifact"
    # and it must still refuse to be read as a cheating probability
    assert result.to_dict()["is_cheating_probability"] is False
    assert "not a probability that the candidate used ai" in result.evidence.lower()


def test_text_adapter_caches_the_loaded_model(text_bundle):
    """Loading must happen once, not per window."""
    root, bundle_dir = text_bundle
    adapter = TranscriptAuthorshipResearchAdapter(bundle_dir=bundle_dir, trusted_roots=[root])
    first = adapter.adapter()
    assert first is not None
    for _ in range(5):
        adapter.infer(transcript_text=LONG_TEXT)
    assert adapter.adapter() is first, "the bundle was reloaded"


def test_text_adapter_abstains_below_the_word_floor(text_bundle):
    root, bundle_dir = text_bundle
    adapter = TranscriptAuthorshipResearchAdapter(bundle_dir=bundle_dir, trusted_roots=[root])
    result = adapter.infer(transcript_text="only a handful of words here")
    assert result.status == INSUFFICIENT
    assert result.raw_score is None
    assert result.used_real_artifact is False


def test_text_adapter_reports_an_untrusted_bundle_as_unavailable(text_bundle, tmp_path):
    root, bundle_dir = text_bundle
    elsewhere = tmp_path / "downloads" / "text_tfidf_lr_v1"
    elsewhere.mkdir(parents=True)
    for name in ("metadata.json", "model.pkl"):
        (elsewhere / name).write_bytes((bundle_dir / name).read_bytes())

    adapter = TranscriptAuthorshipResearchAdapter(bundle_dir=elsewhere, trusted_roots=[root])
    result = adapter.infer(transcript_text=LONG_TEXT)
    assert result.status == UNAVAILABLE
    assert result.raw_score is None
    assert "untrusted" in result.evidence.lower() or "trusted" in result.evidence.lower()


def test_no_configured_bundle_root_is_unavailable_not_a_score(monkeypatch):
    monkeypatch.delenv(BUNDLE_ROOT_ENV, raising=False)
    result = TranscriptAuthorshipResearchAdapter().infer(transcript_text=LONG_TEXT)
    assert result.status == UNAVAILABLE
    assert result.raw_score is None
    assert BUNDLE_ROOT_ENV in result.evidence


def test_inference_exception_is_failed_not_zero(text_bundle, monkeypatch):
    root, bundle_dir = text_bundle
    adapter = TranscriptAuthorshipResearchAdapter(bundle_dir=bundle_dir, trusted_roots=[root])
    loaded = adapter.adapter()
    monkeypatch.setattr(loaded, "score_texts", lambda texts: (_ for _ in ()).throw(RuntimeError("boom")))
    result = adapter.infer(transcript_text=LONG_TEXT)
    assert result.status == FAILED
    assert result.raw_score is None
    assert result.label is None


# --------------------------------------------------------- audio window policy

def test_audio_adapter_refuses_windows_shorter_than_the_trained_window():
    """The live path produces ~8 s windows; the SVM was trained on complete 30 s."""
    adapter = AudioDeliveryResearchAdapter(bundle_dir=None)
    result = adapter.infer(speech_seconds=8.0, feature_summary={"speech_seconds": 8.0})
    assert result.status == INSUFFICIENT
    assert result.raw_score is None
    assert "30" in result.evidence
    assert result.details["required_seconds"] == MIN_WINDOW_SECONDS


def test_audio_adapter_window_floor_is_checked_before_the_bundle(monkeypatch):
    """A short window must abstain for the right reason even with no model present."""
    monkeypatch.delenv(BUNDLE_ROOT_ENV, raising=False)
    result = AudioDeliveryResearchAdapter().infer(speech_seconds=5.0)
    assert result.status == INSUFFICIENT, "short window, not merely missing model"


def test_audio_adapter_long_window_without_a_bundle_is_unavailable(monkeypatch):
    monkeypatch.delenv(BUNDLE_ROOT_ENV, raising=False)
    result = AudioDeliveryResearchAdapter().infer(speech_seconds=45.0)
    assert result.status == UNAVAILABLE
    assert result.raw_score is None


def test_audio_bundle_adapter_rejects_a_foreign_pickle(tmp_path):
    root = tmp_path / "trusted"
    bundle = root / "audio_delivery_silero_prosody_svm"
    bundle.mkdir(parents=True)
    (bundle / "model.pkl").write_bytes(pickle.dumps({"classifier": "not_the_svm"}))
    adapter = AudioDeliveryAdapter()
    with pytest.raises(Exception) as exc:
        adapter.load(bundle, trusted_roots=[root])
    assert "schema" in str(exc.value).lower() or "trained" in str(exc.value).lower()


def test_audio_bundle_adapter_refuses_an_untrusted_path(tmp_path):
    bundle = tmp_path / "elsewhere"
    bundle.mkdir()
    (bundle / "model.pkl").write_bytes(pickle.dumps({"classifier": "svm_rbf"}))
    with pytest.raises(UntrustedArtifactError):
        AudioDeliveryAdapter().load(bundle, trusted_roots=[tmp_path / "trusted"])


def test_audio_adapter_uses_leos_feature_contract():
    """The adapter must require exactly the features the bundle was trained on."""
    assert len(FEATURE_NAMES) == 34
    assert any(n.startswith("silero_") for n in FEATURE_NAMES)
    assert any(n.startswith("prosody_") for n in FEATURE_NAMES)


def test_audio_adapter_reports_missing_features_rather_than_imputing_silently():
    adapter = AudioDeliveryAdapter()
    adapter.bundle = {"classifier": "svm_rbf"}  # enough for the guard path
    adapter.feature_names = FEATURE_NAMES
    prediction = adapter.score_window({"silero_speech_duration": 10.0}, window_seconds=45.0)
    assert prediction.status == "features_unavailable"
    assert prediction.score is None
    assert prediction.extras["missing_count"] == len(FEATURE_NAMES) - 1


# --------------------------------------------------------- fixtures stay labelled

def test_fixture_adapters_are_marked_and_never_claim_a_real_artifact():
    for adapter in (FixtureAudioAdapter(), FixtureTextAdapter()):
        assert adapter.model_version == "fixture-0"


def test_default_targets_use_real_adapters_unless_fixtures_are_opted_into():
    real = default_targets(use_fixtures=False)
    assert {type(t.adapter).__name__ for t in real} == {
        "AudioDeliveryResearchAdapter", "TranscriptAuthorshipResearchAdapter"
    }
    fixtures = default_targets(use_fixtures=True)
    assert {type(t.adapter).__name__ for t in fixtures} == {
        "FixtureAudioAdapter", "FixtureTextAdapter"
    }


def test_real_target_runs_through_the_analysis_target_wrapper(text_bundle):
    """The scheduler calls targets, so the wrapper must carry the real result through."""
    from interview_integrity.live.analysis import AnalysisInput

    root, bundle_dir = text_bundle
    target = TextTarget(TranscriptAuthorshipResearchAdapter(bundle_dir=bundle_dir,
                                                            trusted_roots=[root]))
    data = AnalysisInput(session_id="s1", audio_revision=0, text_revision=1,
                         audio_summary=None, transcript_text=LONG_TEXT,
                         audio_window=None, text_window=(0.0, 30.0))
    result = target.run(data)
    assert result.status == AVAILABLE
    assert result.used_real_artifact is True
