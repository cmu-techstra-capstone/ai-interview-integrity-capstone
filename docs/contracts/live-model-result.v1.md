# `live_model_result.v1` — frozen model-result contract

Owner: integrator. **Any change to this document or to the fields below is a shared
schema change and goes through the integrator.** Agents consuming it (panel,
dashboard) code against this spec and do not alter producers.

One live session produces zero or more *results*, one per `(modality, target)`, each
describing what a research model concluded about one window of the session.

## Fields

| Field | Type | Meaning |
|---|---|---|
| `id` | int | Row id. Monotonic; higher is newer for the same `(modality, target)`. |
| `modality` | `"audio" \| "text"` | Which signal family. Drives grouping only. |
| `target` | string | Prediction target, e.g. `reading_vs_spontaneous_delivery`, `ai_vs_human_written_text`. |
| `status` | enum | `available` \| `insufficient_evidence` \| `model_unavailable` \| `failed`. Exhaustive. |
| `label` | string \| null | Model's label. **Non-null only when `status == "available"`.** |
| `evidence` | string | Human-readable reason. Always present, including on abstention. |
| `model_id` | string | Which model. `"unknown"` if a producer failed before identifying itself. |
| `model_version` | string \| null | Identifies the *artifact*, e.g. `v1+sha256:ab12…`. Null when no artifact loaded. |
| `window_start_seconds` | float \| null | Session-timeline start of the analysed window. |
| `window_end_seconds` | float \| null | Session-timeline end. |
| `input_revision` | int | Revision of the input this result was computed from. Used for staleness. |
| `is_fixture` | bool | True for a clearly-labelled stand-in. **Never render as a prediction.** |
| `used_real_artifact` | bool | True only when a real trained artifact on disk produced the score. |
| `score_type` | string \| null | e.g. `uncalibrated_probability`, `uncalibrated_svm_decision_margin`. |
| `raw_score` | float \| null | **Non-null only when `status == "available"`.** Not a probability of cheating. |
| `created_at` | float | Unix seconds. |
| `is_cheating_probability` | `false` | Always literally false. Restated per row so it cannot be lost. |

## Invariants producers guarantee

1. `status != "available"` ⟹ `raw_score is null` **and** `label is null`. Enforced in
   `ResearchModelResult.__post_init__` and again in `repository.add_result`.
2. A missing input, missing dependency, missing/untrusted artifact, too-short window or
   exception is reported as its own `status`. **None of them becomes a score, a zero,
   or a low-risk label.**
3. `used_real_artifact` is true only when `status == "available"` **and** the score came
   from a real trained artifact. A fixture run has `is_fixture: true` and
   `used_real_artifact: false`.
4. `window_*_seconds` are on the **single session timeline** (seconds, float, `t=0` at
   the first accepted PCM chunk) — the same timeline as transcript segments.
5. Timestamps and ordering never depend on inferred values. Transcript order comes from
   `segments.ordinal`; result recency comes from `id`.

## Rules consumers must follow

1. **Never render a score when `status != "available"`.** Show the `status` and
   `evidence`.
2. **Never present a result with `is_fixture: true` or `used_real_artifact: false` as a
   model prediction.** It must be visibly marked as a stand-in.
3. **Never label any field a probability that the candidate cheated**, whatever
   `score_type` says. These are authorship and delivery-mode research signals.
4. Treat `status` as an open enum for forward compatibility: an unrecognised value is
   rendered as unavailable, never as a clean/negative result.
5. A result is **stale** when its `input_revision` is older than the session's current
   revision for that modality. Stale results are marked, not hidden and not trusted.
6. Absence of a result is not a negative result. Render "not analysed", never "no
   elevated signal".

## Staleness

The session row carries `audio_revision` and `text_revision`. A consumer compares a
result's `input_revision` against the matching session revision. Producers bump a
revision only when the *final* input changes: interim partials never invalidate a
text result.
