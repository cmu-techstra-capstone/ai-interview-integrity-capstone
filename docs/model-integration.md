# Model integration runbook

How Techstra (or a later teammate) plugs research detectors into the live helper.
This is the production-handover path for models — **not** a claim that detectors ship ready today.

## What is already wired

| Layer | Status | Path |
|---|---|---|
| Live delivery score (0–9) | Working product signal | `src/interview_integrity/live/signal_score.py` |
| Research text adapter (HANSEN-style TF-IDF) | Loader + trainer; needs your bundle | `modeling/adapters/text_tfidf.py` |
| Research audio adapter (ALLSSTAR-style delivery SVM) | Loader + trainer; needs your bundle | `modeling/adapters/audio_delivery.py` |
| Live research scheduler | Calls adapters; degrades honestly | `live/research.py`, `live/analysis.py` |
| Aditi detector boundary | Typed stub only | `detection/boundary.py` |

Research results only show a score when `status == "available"` **and**
`used_real_artifact == true`. Missing weights → `model_unavailable`, never a fake 0.

## Can we ship a “real model” in this repo?

**Not the licensed HANSEN / ALLSSTAR production models.** Those need gated research
archives and separate licence review. Weights are intentionally **not** in git.

What *is* real and ready for handover:

1. The adapter code that loads a trained bundle from a trusted directory.
2. Offline train/export commands (see below).
3. Env gates so only explicitly trusted paths can load.

Aditi’s detector stays a clear stub until her team confirms I/O and ships a
`DetectionModel` implementation. Do not invent scores behind that boundary.

## Env vars (required to load anything)

```bash
# Root that contains one subdirectory per bundle name
export INTERVIEW_INTEGRITY_MODEL_BUNDLES="/abs/path/to/model-bundles"

# Trust gate (empty = load nothing). Use os.pathsep for multiple roots.
export INTERVIEW_INTEGRITY_TRUSTED_MODEL_ROOTS="/abs/path/to/model-bundles"
```

Expected layout:

```text
model-bundles/
  text_tfidf_lr_v1/
    metadata.json
    model.pkl
  audio_delivery_silero_prosody_svm/
    metadata.json   # or audio_baseline pickle layout — see adapter
    model.pkl
```

Restart the helper after setting env vars (`scripts/start-helper.sh …`).

## Train a text (HANSEN-style) bundle

1. Obtain HANSEN-TT (or equivalent labelled human/AI short text) under licence.
2. Install: `pip install -e ".[research-models]"`.
3. Build rows `{"text": "...", "label": 0|1}` (0=HUMAN, 1=AI).
4. Export once (refuses to overwrite):

```python
from pathlib import Path
from interview_integrity.modeling.adapters.text_tfidf import train_and_export

train_and_export(
    rows,  # iterable of {"text", "label"}
    Path("/abs/path/to/model-bundles/text_tfidf_lr_v1"),
    training_dataset="hansen-tt-licensed",
    notes="Internal Techstra bundle; not a cheating probability.",
)
```

Or follow `modeling/hansen_tfidf_baseline.py` / `reports/hansen/` for the audited offline path.

## Train an audio (ALLSSTAR-style) bundle

1. Obtain ALLSSTAR (or similar) under licence.
2. Import / feature-extract via `allsstar-import` and `audio-baseline` CLIs
   (`pyproject.toml` scripts; see `reports/allsstar/`).
3. Place the exported bundle under the trusted root with the name expected by
   `modeling/adapters/audio_delivery.py`.
4. Live scoring also needs enough speech (≥ ~30 s window) or status stays
   `insufficient_evidence`.

## Verify load path

```bash
# Helper running with the env vars above
curl -s http://127.0.0.1:8765/v1/live/sessions/<id> | jq '.live.results'
# Look for used_real_artifact: true on available rows
```

If bundles are missing or untrusted, results must stay `model_unavailable` /
`insufficient_evidence` with an explicit evidence string — that is correct.

## Aditi detector (future)

Implement `DetectionModel.infer(sample, evidence) -> DetectionInference` in
`detection/boundary.py` after schema confirmation. Wire via `run_detection(..., model=…)`.
Until then production default is `ModelUnavailableDetector`.

## Do not

- Commit licensed weights or gated datasets to this public org repo.
- Treat research `raw_score` or dashboard 0–9 as a probability of cheating.
- Bypass `INTERVIEW_INTEGRITY_TRUSTED_MODEL_ROOTS` to “make demos look green.”
