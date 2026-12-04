"""Pins live_model_result.v1 across producer, persistence and the TypeScript consumer.

This contract is shared by the integrator (producers) and the integration agent
(panel/dashboard). A field that silently stops surviving persistence is exactly how a
fixture result ends up displayed as a model prediction, so the layers are compared
field by field here rather than trusted to stay aligned.

See docs/contracts/live-model-result.v1.md.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import pytest

from interview_integrity.live.analysis import (
    RESULT_STATUSES,
    AnalysisInput,
    AudioTarget,
    FixtureAudioAdapter,
    FixtureTextAdapter,
    TextTarget,
    _failed,
    _normalise,
)
from interview_integrity.live.repository import SessionRepository
from interview_integrity.live.research import ResearchModelResult

REPO_ROOT = Path(__file__).resolve().parents[1]
CONTRACT_DOC = REPO_ROOT / "docs" / "contracts" / "live-model-result.v1.md"

#: The frozen field set. Adding or removing one is a shared schema change.
RESULT_FIELDS = {
    "id", "modality", "target", "status", "label", "evidence", "model_id",
    "model_version", "window_start_seconds", "window_end_seconds", "input_revision",
    "is_fixture", "used_real_artifact", "score_type", "raw_score", "created_at",
    "is_cheating_probability",
}
#: Fields that must survive the trip through SQLite.
PROVENANCE_FIELDS = {"model_id", "model_version", "is_fixture", "used_real_artifact", "score_type"}


def repo_with_result(result: dict) -> tuple[SessionRepository, dict]:
    repo = SessionRepository()
    repo.create_session(session_id="s1", stt_name="fake", sample_rate=16000)
    repo.add_result("s1", result)
    (row,) = repo.latest_results("s1")
    return repo, row


def normalised(adapter, raw, *, revision=3, window=(0.0, 30.0)):
    target = (AudioTarget if getattr(adapter, "modality", "audio") == "audio" else TextTarget)(adapter)
    data = AnalysisInput(session_id="s1", audio_revision=revision, text_revision=revision,
                         audio_summary={"speech_seconds": 30.0}, transcript_text="x " * 40,
                         audio_window=window, text_window=window)
    return _normalise(target, raw, data)


class _Adapter:
    modality = "audio"
    model_id = "test-model"
    research_target = "reading_vs_spontaneous_delivery"


# ------------------------------------------------------------------ field set

def test_persisted_result_has_exactly_the_contract_fields():
    repo, row = repo_with_result(dict(
        modality="audio", target="reading_vs_spontaneous_delivery", status="available",
        label="READING", evidence="scored", model_id="m", model_version="v1+sha256:abc",
        window_start_seconds=0.0, window_end_seconds=30.0, input_revision=2,
        is_fixture=False, used_real_artifact=True, score_type="uncalibrated_svm_decision_margin",
        raw_score=0.42,
    ))
    assert set(row) == RESULT_FIELDS, (
        f"contract drift: extra={set(row) - RESULT_FIELDS}, missing={RESULT_FIELDS - set(row)}"
    )
    repo.close()


def test_provenance_survives_persistence():
    """The regression this file exists for: these used to be dropped on the way in."""
    repo, row = repo_with_result(dict(
        modality="text", target="ai_vs_human_written_text", status="available",
        label="AI", evidence="scored", model_id="text_tfidf_lr_v1",
        model_version="v1+sha256:deadbeef", window_start_seconds=0.0,
        window_end_seconds=30.0, input_revision=1, is_fixture=False,
        used_real_artifact=True, score_type="uncalibrated_probability", raw_score=0.8,
    ))
    assert row["used_real_artifact"] is True
    assert row["model_version"] == "v1+sha256:deadbeef"
    assert row["score_type"] == "uncalibrated_probability"
    assert row["is_fixture"] is False
    repo.close()


def test_every_persisted_row_denies_being_a_cheating_probability():
    repo, row = repo_with_result(dict(
        modality="text", target="t", status="model_unavailable", label=None,
        evidence="no bundle", model_id="m", input_revision=0, is_fixture=False,
    ))
    assert row["is_cheating_probability"] is False
    repo.close()


# ------------------------------------------------------------------ invariants

@pytest.mark.parametrize("status", sorted(RESULT_STATUSES - {"available"}))
def test_non_available_status_cannot_persist_a_score_or_label(status):
    repo, row = repo_with_result(dict(
        modality="audio", target="t", status=status, label="READING",
        evidence="abstained", model_id="m", input_revision=0,
        is_fixture=False, used_real_artifact=True, raw_score=0.99,
    ))
    assert row["raw_score"] is None, f"{status} persisted a score"
    assert row["used_real_artifact"] is False, f"{status} claimed a real artifact"
    repo.close()


def test_producer_refuses_a_score_without_available_status():
    with pytest.raises(ValueError, match="raw_score must be None"):
        ResearchModelResult(model_id="m", research_target="t", status="failed",
                            label=None, evidence="e", raw_score=0.0)


def test_normalise_drops_label_and_score_on_abstention():
    raw = ResearchModelResult(model_id="m", research_target="t",
                              status="insufficient_evidence", label=None, evidence="short")
    row = normalised(_Adapter(), raw)
    assert row["status"] == "insufficient_evidence"
    assert row["raw_score"] is None and row["label"] is None
    assert row["used_real_artifact"] is False


def test_normalise_coerces_an_unknown_status_to_failed():
    class Weird:
        status = "totally_new_status"
        research_target = "t"
        model_id = "m"
        label = "SOMETHING"
        evidence = "e"
        raw_score = 0.5
    row = normalised(_Adapter(), Weird())
    assert row["status"] == "failed", "an unknown status must not pass through as available"
    assert row["raw_score"] is None


def test_window_and_revision_are_recorded_on_the_session_timeline():
    raw = ResearchModelResult(model_id="m", research_target="t", status="available",
                              label="READING", evidence="ok", raw_score=0.1,
                              used_real_artifact=True)
    row = normalised(_Adapter(), raw, revision=7, window=(12.0, 42.0))
    assert row["window_start_seconds"] == 12.0
    assert row["window_end_seconds"] == 42.0
    assert row["input_revision"] == 7


def test_failed_result_is_well_formed():
    target = AudioTarget(_Adapter())
    data = AnalysisInput(session_id="s1", audio_revision=1, text_revision=1,
                         audio_summary={}, transcript_text="", audio_window=(0.0, 1.0),
                         text_window=None)
    row = _failed(target, data, "boom")
    assert row["status"] == "failed"
    assert row["raw_score"] is None and row["label"] is None
    assert row["used_real_artifact"] is False
    assert row["evidence"] == "boom"


# ------------------------------------------------------------------ fixtures

def test_fixture_adapters_are_marked_and_disclaim_real_artifacts():
    for adapter in (FixtureAudioAdapter(), FixtureTextAdapter()):
        raw = adapter.infer(**({"speech_seconds": 45.0} if adapter.modality == "audio"
                               else {"transcript_text": "word " * 40})) \
            if hasattr(adapter, "modality") else None
        if raw is None:
            continue
        assert getattr(raw, "is_fixture", False) is True
        assert getattr(raw, "used_real_artifact", False) is False, (
            "a fixture must never claim a real trained artifact"
        )


def test_a_fixture_result_is_distinguishable_after_persistence():
    repo, row = repo_with_result(dict(
        modality="audio", target="t", status="available", label="READING",
        evidence="fixture", model_id="fixture-audio", model_version="fixture-0",
        window_start_seconds=0.0, window_end_seconds=30.0, input_revision=1,
        is_fixture=True, used_real_artifact=False, raw_score=0.5,
    ))
    assert row["is_fixture"] is True
    assert row["used_real_artifact"] is False
    repo.close()


# ------------------------------------------------------------------ TS consumer

def test_typescript_type_covers_the_whole_contract():
    """The panel's type must not silently omit a provenance field."""
    ts = (REPO_ROOT / "extensions" / "meet-overlay" / "src" / "types" / "liveApi.ts").read_text()
    block = re.search(r"LiveResearchResult\s*=\s*\{(.*?)\};", ts, re.S)
    assert block, "LiveResearchResult not found"
    declared = set(re.findall(r"^\s*(\w+)\??:", block.group(1), re.M))
    required = {"model_id", "model_version", "status", "label", "evidence", "raw_score",
                "score_type", "is_fixture", "used_real_artifact", "is_cheating_probability"}
    missing = required - declared
    assert not missing, f"LiveResearchResult is missing contract fields: {sorted(missing)}"


def test_contract_document_exists_and_lists_every_field():
    assert CONTRACT_DOC.is_file(), "the frozen contract document must be committed"
    text = CONTRACT_DOC.read_text()
    for field in sorted(RESULT_FIELDS):
        assert f"`{field}`" in text, f"{field} is not documented in the contract"
