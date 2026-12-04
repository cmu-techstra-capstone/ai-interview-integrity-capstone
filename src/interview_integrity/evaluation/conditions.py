"""Per-condition coverage and participant-grouped metrics for staged interviews.

Two jobs, deliberately separate:

* :func:`coverage` answers "do we have enough data, and of what?" and is useful
  BEFORE any detector exists. Run it the moment recordings land.
* :func:`evaluate` scores predictions that already exist. It never calls a model.

The refusals here are the point, so they live in code rather than in a README:

* A headline metric is withheld unless every condition has at least
  ``min_per_condition`` answers from at least ``min_participants`` participants.
  Small-n accuracy on staged data is the number most likely to be quoted and the
  least likely to mean anything.
* Metrics are computed over participant-grouped folds, because answers from one
  participant are not independent observations.
* A result whose rows are wholly or partly synthetic is labelled as such and its
  headline metric is withheld outright. A model tuned on synthetic examples cannot
  carry a real-world detection claim, so the structure makes that claim
  unexpressible rather than merely discouraged.
* An abstention is never counted as a correct or an incorrect prediction. It is
  counted as an abstention, and coverage reports how many there were.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field
from typing import Any, Iterable, Mapping, Sequence

from ..datasets.schema import AssistanceLabel, InterviewSample, SourceDataset

#: Thresholds below which no headline metric is reported. Deliberately modest: they
#: are a floor against meaninglessness, not a claim that meeting them is sufficient.
MIN_PER_CONDITION = 10
MIN_PARTICIPANTS = 4

#: Source datasets whose rows are not real recorded interviews.
SYNTHETIC_SOURCES = frozenset({"synthetic", "generated", "augmented"})

ABSTAIN_STATUSES = frozenset({
    "insufficient_evidence", "model_unavailable", "failed",
    "empty_input", "too_short", "over_token_limit", "unavailable",
})


def _is_synthetic(sample: InterviewSample) -> bool:
    source = sample.source_dataset
    name = source.value if isinstance(source, SourceDataset) else str(source)
    if name.lower() in SYNTHETIC_SOURCES:
        return True
    return bool(sample.augmentation)


def _label_name(sample: InterviewSample) -> str:
    label = sample.assistance_label
    return label.value if isinstance(label, AssistanceLabel) else str(label)


@dataclass
class ConditionCoverage:
    condition: str
    answers: int = 0
    participants: set[str] = field(default_factory=set)
    recordings: set[str] = field(default_factory=set)
    followups: int = 0
    synthetic_answers: int = 0
    total_answer_seconds: float = 0.0
    missing_answer_window: int = 0
    missing_transcript: int = 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "condition": self.condition,
            "answers": self.answers,
            "participants": len(self.participants),
            "participant_ids": sorted(self.participants),
            "recordings": len(self.recordings),
            "followups": self.followups,
            "synthetic_answers": self.synthetic_answers,
            "total_answer_seconds": round(self.total_answer_seconds, 2),
            "mean_answer_seconds": (
                round(self.total_answer_seconds / self.answers, 2) if self.answers else None
            ),
            "missing_answer_window": self.missing_answer_window,
            "missing_transcript": self.missing_transcript,
        }


def coverage(
    samples: Iterable[InterviewSample],
    *,
    min_per_condition: int = MIN_PER_CONDITION,
    min_participants: int = MIN_PARTICIPANTS,
) -> dict[str, Any]:
    """Describe what has actually been recorded, and what is still missing.

    Usable before any detector exists: it reads labels and timestamps only.
    """
    by_condition: dict[str, ConditionCoverage] = {}
    participants: set[str] = set()
    synthetic_total = 0
    rows = 0

    for sample in samples:
        rows += 1
        name = _label_name(sample)
        entry = by_condition.setdefault(name, ConditionCoverage(condition=name))
        entry.answers += 1
        entry.participants.add(sample.participant_id)
        entry.recordings.add(sample.recording_id or sample.interview_id)
        participants.add(sample.participant_id)
        if sample.follows_up_on:
            entry.followups += 1
        if _is_synthetic(sample):
            entry.synthetic_answers += 1
            synthetic_total += 1
        if sample.answer_start is None or sample.answer_end is None:
            entry.missing_answer_window += 1
        elif sample.answer_duration:
            entry.total_answer_seconds += float(sample.answer_duration)
        else:
            entry.total_answer_seconds += max(0.0, float(sample.answer_end) - float(sample.answer_start))
        if not (sample.transcript or "").strip():
            entry.missing_transcript += 1

    conditions = {name: entry.to_dict() for name, entry in sorted(by_condition.items())}
    labelled = {n: c for n, c in conditions.items() if n != AssistanceLabel.UNKNOWN.value}

    shortfalls: list[str] = []
    for name, entry in sorted(labelled.items()):
        if entry["answers"] < min_per_condition:
            shortfalls.append(
                f"{name}: {entry['answers']} answers, need {min_per_condition}"
            )
        if entry["participants"] < min_participants:
            shortfalls.append(
                f"{name}: {entry['participants']} participants, need {min_participants}"
            )
    if len(labelled) < 2:
        shortfalls.append(
            f"only {len(labelled)} labelled condition(s); at least 2 are needed to compare anything"
        )

    return {
        "rows": rows,
        "participants": len(participants),
        "participant_ids": sorted(participants),
        "conditions": conditions,
        "unknown_condition_answers": conditions.get(
            AssistanceLabel.UNKNOWN.value, {}
        ).get("answers", 0),
        "synthetic_answers": synthetic_total,
        "contains_synthetic": synthetic_total > 0,
        "thresholds": {
            "min_per_condition": min_per_condition,
            "min_participants": min_participants,
        },
        "sufficient_for_headline_metric": not shortfalls,
        "shortfalls": shortfalls,
    }


@dataclass(frozen=True)
class Prediction:
    """One model output to be scored. ``status`` other than "scored" is an abstention."""

    interview_id: str
    question_id: str
    status: str
    predicted_label: str | None = None
    score: float | None = None
    model_id: str = ""
    model_version: str = ""
    used_real_artifact: bool = False


def _key(interview_id: str, question_id: str) -> tuple[str, str]:
    return (interview_id, question_id)


def evaluate(
    samples: Sequence[InterviewSample],
    predictions: Iterable[Prediction],
    *,
    positive_conditions: Sequence[str] = (
        AssistanceLabel.AI_ASSISTED.value,
        AssistanceLabel.AI_VERBATIM.value,
        AssistanceLabel.AI_PERSONALIZED.value,
    ),
    min_per_condition: int = MIN_PER_CONDITION,
    min_participants: int = MIN_PARTICIPANTS,
) -> dict[str, Any]:
    """Score predictions per condition, grouped by participant.

    Returns a report whose ``headline`` is ``None`` unless the data clears the
    thresholds AND no synthetic rows were scored AND every scored prediction came
    from a real trained artifact. ``headline_withheld_because`` always says why.
    """
    by_key = {_key(s.interview_id, s.question_id): s for s in samples}
    cov = coverage(samples, min_per_condition=min_per_condition, min_participants=min_participants)

    matched: list[tuple[InterviewSample, Prediction]] = []
    unmatched: list[dict[str, str]] = []
    for prediction in predictions:
        sample = by_key.get(_key(prediction.interview_id, prediction.question_id))
        if sample is None:
            unmatched.append({
                "interview_id": prediction.interview_id,
                "question_id": prediction.question_id,
            })
            continue
        matched.append((sample, prediction))

    positives = set(positive_conditions)
    per_condition: dict[str, dict[str, Any]] = {}
    per_participant: dict[str, dict[str, int]] = defaultdict(
        lambda: {"scored": 0, "correct": 0, "abstained": 0}
    )
    models: set[str] = set()
    any_synthetic_scored = False
    all_real_artifacts = True
    scored_total = 0

    for sample, prediction in matched:
        condition = _label_name(sample)
        entry = per_condition.setdefault(condition, {
            "condition": condition, "answers": 0, "scored": 0, "abstained": 0,
            "correct": 0, "participants": set(),
        })
        entry["answers"] += 1
        entry["participants"].add(sample.participant_id)
        if prediction.model_id:
            models.add(f"{prediction.model_id}@{prediction.model_version or 'unversioned'}")

        if prediction.status != "scored":
            entry["abstained"] += 1
            per_participant[sample.participant_id]["abstained"] += 1
            continue

        scored_total += 1
        if _is_synthetic(sample):
            any_synthetic_scored = True
        if not prediction.used_real_artifact:
            all_real_artifacts = False

        entry["scored"] += 1
        per_participant[sample.participant_id]["scored"] += 1
        expected_positive = condition in positives
        predicted_positive = (prediction.predicted_label or "") in positives
        if expected_positive == predicted_positive:
            entry["correct"] += 1
            per_participant[sample.participant_id]["correct"] += 1

    conditions_out = {}
    for name, entry in sorted(per_condition.items()):
        scored = entry["scored"]
        conditions_out[name] = {
            "condition": name,
            "answers": entry["answers"],
            "scored": scored,
            "abstained": entry["abstained"],
            "correct": entry["correct"],
            "participants": len(entry["participants"]),
            # Per-condition accuracy only; never aggregated into a single number
            # unless the gate below opens.
            "accuracy": round(entry["correct"] / scored, 4) if scored else None,
        }

    participant_accuracies = [
        row["correct"] / row["scored"]
        for row in per_participant.values()
        if row["scored"] > 0
    ]

    withheld: list[str] = []
    if not cov["sufficient_for_headline_metric"]:
        withheld.extend(cov["shortfalls"])
    if any_synthetic_scored:
        withheld.append(
            "synthetic or augmented rows were scored; a synthetic result cannot carry a "
            "real-world detection claim"
        )
    if scored_total == 0:
        withheld.append("no prediction was scored (all abstained or unmatched)")
    elif not all_real_artifacts:
        withheld.append(
            "at least one prediction came from a fixture/untrained model rather than a "
            "real trained artifact"
        )

    headline = None
    if not withheld and participant_accuracies:
        headline = {
            # Mean over participants, not over answers: one talkative participant
            # must not dominate.
            "participant_mean_accuracy": round(
                sum(participant_accuracies) / len(participant_accuracies), 4
            ),
            "participants_scored": len(participant_accuracies),
            "answers_scored": scored_total,
        }

    return {
        "coverage": cov,
        "conditions": conditions_out,
        "participants": {
            pid: {**row, "accuracy": round(row["correct"] / row["scored"], 4) if row["scored"] else None}
            for pid, row in sorted(per_participant.items())
        },
        "models": sorted(models),
        "scored": scored_total,
        "abstained": sum(c["abstained"] for c in conditions_out.values()),
        "unmatched_predictions": unmatched,
        "provenance": {
            "contains_synthetic_rows": cov["contains_synthetic"],
            "synthetic_rows_scored": any_synthetic_scored,
            "all_predictions_from_real_artifacts": all_real_artifacts and scored_total > 0,
        },
        "headline": headline,
        "headline_withheld_because": withheld,
    }


def format_coverage(report: Mapping[str, Any]) -> str:
    """Human-readable coverage summary for the CLI."""
    lines = [
        f"rows={report['rows']}  participants={report['participants']}  "
        f"synthetic={report['synthetic_answers']}",
        "",
        f"{'condition':<20} {'answers':>7} {'people':>6} {'recs':>5} {'f/ups':>5} "
        f"{'mean_s':>7} {'no_window':>9} {'no_text':>7}",
    ]
    for name, entry in report["conditions"].items():
        lines.append(
            f"{name:<20} {entry['answers']:>7} {entry['participants']:>6} "
            f"{entry['recordings']:>5} {entry['followups']:>5} "
            f"{str(entry['mean_answer_seconds']):>7} "
            f"{entry['missing_answer_window']:>9} {entry['missing_transcript']:>7}"
        )
    lines.append("")
    if report["sufficient_for_headline_metric"]:
        lines.append("coverage is sufficient for a headline metric")
    else:
        lines.append("headline metric withheld:")
        lines.extend(f"  - {reason}" for reason in report["shortfalls"])
    return "\n".join(lines)
