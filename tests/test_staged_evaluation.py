"""Condition coverage, participant-grouped metrics, and the prediction-input boundary."""

from __future__ import annotations

import json

import pytest

from interview_integrity.datasets.schema import (
    AssistanceLabel,
    InterviewSample,
    RecordingMetadata,
    SourceDataset,
)
from interview_integrity.datasets.splits import assign_splits, find_group_leakage, leakage_groups
from interview_integrity.evaluation.conditions import (
    Prediction,
    coverage,
    evaluate,
    format_coverage,
)
from interview_integrity.evaluation.inputs import (
    EXPERIMENT_ONLY_FIELDS,
    LABEL_FIELDS,
    PredictionInputError,
    all_sample_fields,
    prediction_inputs,
    unclassified_fields,
)
from interview_integrity.staged import validate_staged

HUMAN = AssistanceLabel.HUMAN_UNASSISTED.value
VERBATIM = AssistanceLabel.AI_VERBATIM.value


def sample(pid, qid, label, *, sid="S01", follows=None, duration=40.0,
           source=SourceDataset.STAGED, augmentation=None, transcript="some answer text"):
    start = 10.0
    return InterviewSample(
        interview_id=f"STG-{pid}-{sid}", participant_id=pid, question_id=qid,
        source_dataset=source, recording_id=f"STG-{pid}-{sid}",
        assistance_label=label, follows_up_on=follows, augmentation=augmentation,
        transcript=transcript, question_text="a question",
        answer_start=start, answer_end=start + duration, answer_duration=duration,
    )


def cohort(n_participants=5, per_condition=3):
    """A cohort that clears the default thresholds."""
    rows = []
    for i in range(1, n_participants + 1):
        pid = f"P{i:03d}"
        for k in range(per_condition):
            rows.append(sample(pid, f"Q{2 * k + 1:02d}", AssistanceLabel.HUMAN_UNASSISTED))
            rows.append(sample(pid, f"Q{2 * k + 2:02d}", AssistanceLabel.AI_VERBATIM))
    return rows


# ------------------------------------------------------------ prediction inputs

def test_every_sample_field_is_explicitly_classified():
    assert unclassified_fields() == frozenset(), (
        "a new InterviewSample field must be classified in evaluation/inputs.py "
        "before it can reach or be withheld from a model"
    )
    assert len(all_sample_fields()) == 27


def test_condition_labels_and_experiment_metadata_never_reach_prediction_inputs():
    row = sample("P001", "Q01", AssistanceLabel.AI_VERBATIM)
    row.ai_model_used = "some-model"
    row.ai_prompt_used = "answer this interview question"
    row.generated_ai_answer = "the AI text the participant read aloud"

    payload = prediction_inputs(row)
    flat = json.dumps(payload)

    for forbidden in LABEL_FIELDS | EXPERIMENT_ONLY_FIELDS:
        assert forbidden not in payload, f"{forbidden} leaked into prediction inputs"
    # and the *values* must not appear either, under any key
    assert "AI_VERBATIM" not in flat
    assert "some-model" not in flat
    assert "the AI text the participant read aloud" not in flat
    assert "answer this interview question" not in flat


def test_identifiers_are_separated_from_features():
    row = sample("P001", "Q02", AssistanceLabel.HUMAN_UNASSISTED, follows="Q01")
    payload = prediction_inputs(row)
    assert payload["_ids"]["participant_id"] == "P001"
    assert payload["_ids"]["follows_up_on"] == "Q01"
    assert "participant_id" not in payload
    assert "transcript" in payload


def test_a_label_copied_into_features_is_rejected():
    row = sample("P001", "Q01", AssistanceLabel.AI_VERBATIM)
    row.features = {"timing_pause_ratio": 0.2, "assistance_label": "AI_VERBATIM"}
    with pytest.raises(PredictionInputError, match="label/experiment"):
        prediction_inputs(row)


def test_media_paths_are_opt_in_only():
    row = sample("P001", "Q01", AssistanceLabel.HUMAN_UNASSISTED)
    row.audio_reference = "/data/x.wav"
    assert "_media" not in prediction_inputs(row)
    assert prediction_inputs(row, include_media=True)["_media"]["audio_reference"] == "/data/x.wav"


# ------------------------------------------------------------ follow-up links

def meta_with(questions):
    return RecordingMetadata.from_dict({
        "interview_id": "STG-P001-S01", "participant_id": "P001",
        "source_dataset": "staged", "recording_id": "STG-P001-S01",
        "questions": questions,
    })


def q(qid, start, end, label=HUMAN, follows=None):
    row = {"question_id": qid, "question_text": "t", "question_start": start - 2,
           "question_end": start - 0.5, "answer_start": start, "answer_end": end,
           "assistance_label": label}
    if follows:
        row["follows_up_on"] = follows
    return row


def codes(issues):
    return {i.code for i in issues}


def test_valid_followup_passes():
    issues = validate_staged({
        "interview_id": "STG-P001-S01", "participant_id": "P001",
        "source_dataset": "staged", "recording_id": "STG-P001-S01",
        "questions": [q("Q01", 10, 50), q("Q02", 60, 90, follows="Q01")],
    })
    assert not [i for i in issues if i.severity == "error"], [i.message for i in issues]


def test_followup_to_unknown_question_is_an_error():
    issues = validate_staged({
        "interview_id": "STG-P001-S01", "participant_id": "P001",
        "source_dataset": "staged", "recording_id": "STG-P001-S01",
        "questions": [q("Q01", 10, 50), q("Q02", 60, 90, follows="Q99")],
    })
    assert "FOLLOWUP_UNKNOWN_PARENT" in codes(issues)


def test_followup_before_its_parent_is_an_error():
    issues = validate_staged({
        "interview_id": "STG-P001-S01", "participant_id": "P001",
        "source_dataset": "staged", "recording_id": "STG-P001-S01",
        "questions": [q("Q01", 60, 90), q("Q02", 10, 50, follows="Q01")],
    })
    assert "FOLLOWUP_BEFORE_PARENT" in codes(issues) or "FOLLOWUP_OUT_OF_ORDER" in codes(issues)


def test_followup_self_reference_and_cycle_are_errors():
    issues = validate_staged({
        "interview_id": "STG-P001-S01", "participant_id": "P001",
        "source_dataset": "staged", "recording_id": "STG-P001-S01",
        "questions": [q("Q01", 10, 50, follows="Q01")],
    })
    assert "FOLLOWUP_SELF_REFERENCE" in codes(issues)

    cyc = validate_staged({
        "interview_id": "STG-P001-S01", "participant_id": "P001",
        "source_dataset": "staged", "recording_id": "STG-P001-S01",
        "questions": [q("Q01", 10, 50, follows="Q02"), q("Q02", 60, 90, follows="Q01")],
    })
    assert "FOLLOWUP_CYCLE" in codes(cyc) or "FOLLOWUP_OUT_OF_ORDER" in codes(cyc)


def test_followup_condition_change_is_flagged_as_a_warning_only():
    issues = validate_staged({
        "interview_id": "STG-P001-S01", "participant_id": "P001",
        "source_dataset": "staged", "recording_id": "STG-P001-S01",
        "questions": [q("Q01", 10, 50, HUMAN), q("Q02", 60, 90, VERBATIM, follows="Q01")],
    })
    assert "FOLLOWUP_CONDITION_CHANGE" in codes(issues)
    assert not [i for i in issues if i.severity == "error"]


def test_followup_stays_with_its_parent_in_grouped_splits():
    rows = [sample("P001", "Q01", AssistanceLabel.HUMAN_UNASSISTED),
            sample("P001", "Q02", AssistanceLabel.HUMAN_UNASSISTED, follows="Q01")]
    rows += cohort(6, 1)
    assigned = assign_splits(rows, seed=1)
    pair = [r for r in assigned if r.participant_id == "P001" and r.question_id in ("Q01", "Q02")]
    assert len({r.split for r in pair}) == 1, "a follow-up must not be split from its parent"
    assert not find_group_leakage(assigned), "no group may straddle two splits"
    # a follow-up shares recording_id with its parent, so it is already in one group
    assert len(set(leakage_groups(pair))) == 1


# ------------------------------------------------------------ coverage

def test_coverage_counts_per_condition_and_is_usable_before_any_detector():
    rows = cohort(5, 3)
    report = coverage(rows)
    assert report["rows"] == 30
    assert report["participants"] == 5
    assert report["conditions"][HUMAN]["answers"] == 15
    assert report["conditions"][VERBATIM]["answers"] == 15
    assert report["conditions"][HUMAN]["participants"] == 5
    assert report["conditions"][HUMAN]["mean_answer_seconds"] == 40.0
    assert report["sufficient_for_headline_metric"] is True
    assert "condition" in format_coverage(report)


def test_coverage_reports_shortfalls_instead_of_a_green_light():
    report = coverage(cohort(2, 1))  # 2 participants, 2 answers per condition
    assert report["sufficient_for_headline_metric"] is False
    assert any("need 10" in s for s in report["shortfalls"])
    assert any("need 4" in s for s in report["shortfalls"])


def test_coverage_refuses_when_only_one_condition_is_present():
    rows = [sample(f"P{i:03d}", "Q01", AssistanceLabel.HUMAN_UNASSISTED) for i in range(1, 13)]
    report = coverage(rows)
    assert any("at least 2" in s for s in report["shortfalls"])


def test_coverage_counts_missing_windows_transcripts_and_followups():
    rows = cohort(5, 3)
    rows.append(sample("P001", "Q50", AssistanceLabel.HUMAN_UNASSISTED, follows="Q01", transcript=""))
    broken = sample("P002", "Q51", AssistanceLabel.AI_VERBATIM)
    broken.answer_start = None
    broken.answer_end = None
    rows.append(broken)
    report = coverage(rows)
    assert report["conditions"][HUMAN]["followups"] == 1
    assert report["conditions"][HUMAN]["missing_transcript"] == 1
    assert report["conditions"][VERBATIM]["missing_answer_window"] == 1


def test_coverage_flags_synthetic_rows():
    rows = cohort(5, 3)
    rows.append(sample("P006", "Q01", AssistanceLabel.AI_VERBATIM, augmentation="paraphrase"))
    report = coverage(rows)
    assert report["contains_synthetic"] is True
    assert report["synthetic_answers"] == 1


# ------------------------------------------------------------ evaluation gates

def preds(rows, *, correct=True, real=True, status="scored"):
    out = []
    for row in rows:
        label = row.assistance_label.value
        predicted = label if correct else (HUMAN if label != HUMAN else VERBATIM)
        out.append(Prediction(
            interview_id=row.interview_id, question_id=row.question_id, status=status,
            predicted_label=predicted if status == "scored" else None,
            model_id="text-tfidf", model_version="v1", used_real_artifact=real,
        ))
    return out


def test_headline_metric_is_produced_when_everything_checks_out():
    rows = cohort(5, 3)
    report = evaluate(rows, preds(rows))
    assert report["headline_withheld_because"] == []
    assert report["headline"]["participant_mean_accuracy"] == 1.0
    assert report["headline"]["participants_scored"] == 5
    assert report["provenance"]["all_predictions_from_real_artifacts"] is True


def test_headline_is_withheld_for_fixture_predictions():
    rows = cohort(5, 3)
    report = evaluate(rows, preds(rows, real=False))
    assert report["headline"] is None
    assert any("fixture" in r for r in report["headline_withheld_because"])
    # per-condition numbers are still reported, they just cannot be aggregated
    assert report["conditions"][HUMAN]["accuracy"] is not None


def test_headline_is_withheld_for_small_n():
    rows = cohort(2, 1)
    report = evaluate(rows, preds(rows))
    assert report["headline"] is None
    assert report["headline_withheld_because"]


def test_headline_is_withheld_when_synthetic_rows_are_scored():
    rows = cohort(5, 3)
    rows.append(sample("P006", "Q77", AssistanceLabel.AI_VERBATIM, augmentation="tts"))
    report = evaluate(rows, preds(rows))
    assert report["headline"] is None
    assert any("synthetic" in r for r in report["headline_withheld_because"])


def test_abstentions_are_counted_as_abstentions_not_as_errors():
    rows = cohort(5, 3)
    report = evaluate(rows, preds(rows, status="model_unavailable"))
    assert report["scored"] == 0
    assert report["abstained"] == 30
    assert report["conditions"][HUMAN]["correct"] == 0
    assert report["conditions"][HUMAN]["accuracy"] is None, (
        "an abstention must not be scored as wrong"
    )
    assert report["headline"] is None
    assert any("no prediction was scored" in r for r in report["headline_withheld_because"])


def test_metrics_are_grouped_by_participant_not_by_answer():
    """One participant with many answers must not dominate the headline."""
    rows = cohort(4, 3)
    loud = [sample("P999", f"Q{i:02d}", AssistanceLabel.AI_VERBATIM) for i in range(1, 31)]
    rows += loud
    rows += [sample(f"P{i:03d}", "Q90", AssistanceLabel.HUMAN_UNASSISTED) for i in range(1, 5)]

    predictions = preds([r for r in rows if r.participant_id != "P999"], correct=True)
    predictions += preds(loud, correct=False)
    report = evaluate(rows, predictions)

    per_participant = report["participants"]
    assert per_participant["P999"]["accuracy"] == 0.0
    assert per_participant["P001"]["accuracy"] == 1.0
    if report["headline"]:
        # 4 perfect participants + 1 zero participant -> 0.8, not 24/54
        assert report["headline"]["participant_mean_accuracy"] == pytest.approx(0.8, abs=0.01)


def test_followup_link_survives_the_jsonl_round_trip(tmp_path):
    """Regression: follows_up_on was parsed but dropped by to_row/from_row.

    It must be in CORE_COLUMNS, or the link silently disappears during import and
    follow-ups look like primary questions in coverage and splits.
    """
    from interview_integrity.datasets.io import load_jsonl, write_jsonl
    from interview_integrity.datasets.schema import CORE_COLUMNS

    assert "follows_up_on" in CORE_COLUMNS

    rows = [sample("P001", "Q01", AssistanceLabel.HUMAN_UNASSISTED),
            sample("P001", "Q02", AssistanceLabel.HUMAN_UNASSISTED, follows="Q01")]
    path = tmp_path / "samples.jsonl"
    write_jsonl(rows, path)

    reloaded = load_jsonl(path)
    assert [r.follows_up_on for r in reloaded] == [None, "Q01"]
    # and it must not have been swept into the free-form feature dict
    assert "follows_up_on" not in (reloaded[1].features or {})


def test_unmatched_predictions_are_reported_not_ignored():
    rows = cohort(5, 3)
    extra = Prediction(interview_id="STG-P404-S01", question_id="Q01", status="scored",
                       predicted_label=HUMAN, model_id="m", model_version="v1",
                       used_real_artifact=True)
    report = evaluate(rows, preds(rows) + [extra])
    assert report["unmatched_predictions"] == [
        {"interview_id": "STG-P404-S01", "question_id": "Q01"}
    ]
