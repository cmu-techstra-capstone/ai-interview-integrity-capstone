"""The single boundary between a labelled dataset row and a model's inputs.

Staged rows deliberately carry the answer: the condition label, the model and prompt
the participant used, and the AI text they read from. If any of that reaches a
feature extractor or a classifier, every number downstream is meaningless.

So this module uses an allowlist, not a denylist. ``prediction_inputs`` returns only
fields that are observable from the recording itself. A field added to
``InterviewSample`` later is excluded until someone adds it here on purpose, and
``test_prediction_inputs_allowlist_is_exhaustive`` fails until they do.
"""

from __future__ import annotations

from dataclasses import fields as dataclass_fields
from typing import Any

from ..datasets.schema import InterviewSample

#: Ground truth. Never an input.
LABEL_FIELDS = frozenset({"assistance_label", "deception_label"})

#: Experiment bookkeeping that exists only because we staged the session. Never an
#: input: `generated_ai_answer` in particular is the text a model is supposed to
#: detect the influence of, so feeding it in would be a direct leak of the target.
EXPERIMENT_ONLY_FIELDS = frozenset({
    "ai_model_used",
    "ai_prompt_used",
    "generated_ai_answer",
    "response_notes",
    "augmentation",
    "split",
    "source_dataset",
})

#: Identifiers: needed to join results back to rows, never to predict from.
IDENTIFIER_FIELDS = frozenset({
    "interview_id",
    "participant_id",
    "question_id",
    "recording_id",
    "follows_up_on",
})

#: Observable from the recording, so legitimate model input.
OBSERVABLE_FIELDS = frozenset({
    "question_text",
    "transcript",
    "question_start",
    "question_end",
    "answer_start",
    "answer_end",
    "response_latency",
    "answer_duration",
    "features",
})

#: Media references: paths, not content. Available to an extractor that needs to open
#: the audio, but not passed through as features.
MEDIA_FIELDS = frozenset({
    "video_reference", "video_sha256", "audio_reference", "transcript_path",
})


class PredictionInputError(ValueError):
    """Raised when a row cannot be reduced to safe prediction inputs."""


def prediction_inputs(sample: InterviewSample, *, include_media: bool = False) -> dict[str, Any]:
    """Return only what a model may legitimately see for one answer.

    Identifiers come back under a separate ``_ids`` key so they can be used to join
    predictions to rows without ever being mistaken for features.
    """
    if not isinstance(sample, InterviewSample):
        raise PredictionInputError(f"expected InterviewSample, got {type(sample).__name__}")

    payload: dict[str, Any] = {
        name: getattr(sample, name) for name in sorted(OBSERVABLE_FIELDS)
    }
    # `features` is a free-form dict, so it needs the same treatment recursively:
    # an extractor must never have written a label into it.
    features = dict(payload.get("features") or {})
    leaked = sorted((LABEL_FIELDS | EXPERIMENT_ONLY_FIELDS) & features.keys())
    if leaked:
        raise PredictionInputError(
            f"feature dict carries label/experiment fields {leaked}; "
            "an extractor must never copy ground truth into features"
        )
    payload["features"] = features
    payload["_ids"] = {name: getattr(sample, name) for name in sorted(IDENTIFIER_FIELDS)}
    if include_media:
        payload["_media"] = {name: getattr(sample, name) for name in sorted(MEDIA_FIELDS)}
    return payload


def all_sample_fields() -> frozenset[str]:
    return frozenset(f.name for f in dataclass_fields(InterviewSample))


def unclassified_fields() -> frozenset[str]:
    """Fields nobody has classified yet. Must be empty: see the module docstring."""
    classified = (
        LABEL_FIELDS | EXPERIMENT_ONLY_FIELDS | IDENTIFIER_FIELDS
        | OBSERVABLE_FIELDS | MEDIA_FIELDS
    )
    return all_sample_fields() - classified
