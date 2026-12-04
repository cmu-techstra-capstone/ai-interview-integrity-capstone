"""Offline evaluation of staged interviews: condition coverage and grouped metrics.

Nothing here runs during an interview. Everything here is label-aware, which is
exactly why ``inputs.py`` exists: it is the one place allowed to decide what a model
may see, and it excludes every label and experiment field by construction.
"""

from .inputs import (
    EXPERIMENT_ONLY_FIELDS,
    LABEL_FIELDS,
    PredictionInputError,
    prediction_inputs,
)

__all__ = [
    "EXPERIMENT_ONLY_FIELDS",
    "LABEL_FIELDS",
    "PredictionInputError",
    "prediction_inputs",
]
