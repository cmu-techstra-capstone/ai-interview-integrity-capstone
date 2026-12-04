# Recording and importing tomorrow's mock interviews

Everything here works **before any detector exists**. Coverage, validation and
grouped splits read labels and timestamps only, so you can record, import and check
your data today and score predictions whenever a model is ready.

## Identifiers — fix these before recording

| Thing | Convention | Example |
|---|---|---|
| Participant | `P###` | `P001` |
| Session / interview | `STG-P###-S##` | `STG-P001-S01` |
| Recording | same as interview id unless one session produced several files | `STG-P001-S01` |
| Question | `Q##`, in the order asked | `Q01` |

`staged validate` warns when any of these drift. One participant across two sessions
is `STG-P001-S01` and `STG-P001-S02`, same `participant_id` — which matters, because
splits group by participant so a person never appears in both train and test.

## During the session

1. **Assign the condition per question, before recording.** `HUMAN_UNASSISTED`,
   `AI_ASSISTED` (participant used AI and paraphrased), `AI_VERBATIM` (read the AI
   output aloud), or `AI_PERSONALIZED`. Write it down as you go; do not reconstruct
   it afterwards from how the answer sounded.
2. **Record the AI metadata for every AI condition**: the model, the exact prompt, and
   the AI text the participant had on screen. `staged validate` warns when an AI label
   has no `ai_model_used` / `ai_prompt_used` / `generated_ai_answer`. This is
   evaluation metadata only — see "What a model may see" below.
3. **Ask follow-ups deliberately** and note which question each follows. A follow-up
   normally inherits its parent's condition; if it differs, that is allowed but
   `staged validate` will flag it so the change is a decision rather than a slip.
4. **Note the timestamps** of each question start/end and answer start/end, or mark
   them afterwards from the recording (see `staged import-labels`).
5. **One clean audio source.** The pipeline expects speech; a near-silent or heavily
   clipped recording produces `NO_SPEECH_DETECTED` / `NOISY_RECORDING` at import.

Consent and recording authorization must be on file before anything lands in
`data/authorized_recordings/`. An existing recording's AI-assistance status stays
`UNKNOWN` unless it was staged with a known condition: do not relabel old material.

## File layout

Per recording, two files with the same stem, in one input directory:

```
STG-P001-S01.mp4
STG-P001-S01.metadata.json
```

Start from `examples/staged_interview_with_followups.metadata.json`, which shows
primary questions, follow-up links and both label families. Or generate a skeleton:

```bash
interview-integrity staged template \
  --interview-id STG-P001-S01 --participant-id P001 \
  --question-bank config/question_bank.example.json \
  --condition Q01=HUMAN_UNASSISTED --condition Q03=AI_VERBATIM \
  --out STG-P001-S01.metadata.json
```

Timestamps can be filled from a TSV of `start<TAB>end<TAB>Q01 answer` lines:

```bash
interview-integrity staged import-labels \
  --metadata STG-P001-S01.metadata.json --labels STG-P001-S01.labels.tsv
```

## Import — the exact commands

```bash
# 0. protocol check first; exits 1 on errors, so fix those before importing
interview-integrity staged validate data/authorized_recordings/*.metadata.json

# 1. import every recording in the directory into one samples JSONL
interview-integrity process-batch \
  --dir data/authorized_recordings \
  --interim-dir data/interim \
  --out-dir data/processed

# 2. leakage-safe splits (groups by participant, recording and video checksum,
#    so a follow-up can never be separated from its parent)
interview-integrity split data/processed/samples.jsonl

# 3. what did we actually get?
interview-integrity staged coverage data/processed/samples.jsonl \
  --report data/processed/coverage.json
```

Step 1 writes `samples.jsonl`, `samples.csv` and `batch_quality_report.json`, one row
per answer, and is re-runnable: rows are upserted by
`(recording_id, question_id, augmentation)`.

## Checking coverage before you trust anything

`staged coverage` prints answers, participants, recordings, follow-ups, mean answer
length and missing windows/transcripts per condition, then either confirms the data
is sufficient or lists exactly what is short:

```
headline metric withheld:
  - AI_VERBATIM: 1 answers, need 10
  - AI_VERBATIM: 1 participants, need 4
```

Defaults are **10 answers and 4 participants per condition**, and at least two
labelled conditions. Override with `--min-per-condition` / `--min-participants` only
with a reason.

## Scoring, once a model can predict

```bash
interview-integrity staged evaluate data/processed/samples.jsonl \
  --predictions data/processed/predictions.jsonl \
  --report data/processed/evaluation.json
```

One JSON object per line:

```json
{"interview_id":"STG-P001-S01","question_id":"Q03","status":"scored",
 "predicted_label":"AI_VERBATIM","score":0.81,
 "model_id":"text_tfidf_lr_v1","model_version":"v1","used_real_artifact":true}
```

Per-condition accuracy is always reported. A single headline number is **withheld**,
with the reason printed, when any of these hold:

* a condition is below the answer or participant threshold;
* synthetic or augmented rows were scored;
* any prediction had `used_real_artifact: false`;
* nothing was scored because everything abstained.

`status` other than `"scored"` is an abstention and is counted as such — never as a
wrong answer. The headline is a **mean over participants**, not over answers, so one
talkative participant cannot dominate it.

## What a model may see

`interview_integrity.evaluation.inputs.prediction_inputs()` is the only sanctioned way
to turn a dataset row into model input. It is an allowlist: transcript, question text,
timing and extracted features, with identifiers kept under a separate `_ids` key.

Condition labels, `ai_model_used`, `ai_prompt_used`, `generated_ai_answer`,
`response_notes`, `augmentation`, `split` and `source_dataset` are excluded by
construction, and the function raises if an extractor has copied a label into the
feature dict. A new field added to `InterviewSample` is excluded until someone
classifies it deliberately, and `test_prediction_inputs_allowlist_is_exhaustive`
fails until they do.
