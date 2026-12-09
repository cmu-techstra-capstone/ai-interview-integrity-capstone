# Docs index

New here? Read the main [README](../README.md) first: it covers what the product is and how to
run it. Then use this page to find the detail you need.

## Start here

| Doc | What it covers |
|---|---|
| [handover/](handover/README.md) | Handover documents for Techstra (Word): setup, code guide, operations, data and licensing |
| [HANDOFF.md](HANDOFF.md) | Current status in one page: what works, what's verified, open decisions |
| [PROJECT_STATE.md](PROJECT_STATE.md) | Full technical state and history (long; the change log lives here) |
| [architecture.md](architecture.md) | System design and modules |
| [model-integration.md](model-integration.md) | How to train/load HANSEN/ALLSSTAR bundles; Aditi stub contract |
| [signal-score-tuning.md](signal-score-tuning.md) | How the live 0–9 score works, how it was tuned, its limits |
| [decisions.md](decisions.md) | Open and settled design decisions |

## Live product (Meet panel, local helper, dashboard)

| Doc | What it covers |
|---|---|
| [live-tab-audio-capture.md](live-tab-audio-capture.md) | How the extension captures Meet tab audio and sends it to the helper |
| [live-session-limits.md](live-session-limits.md) | Transcription modes, limits and overload behaviour |
| [live-session-persistence.md](live-session-persistence.md) | How sessions are saved and read by the panel and dashboard |
| [contracts/live-model-result.v1.md](contracts/live-model-result.v1.md) | Frozen result contract between helper and UI |
| [evidence-contract.md](evidence-contract.md) | Shape of reviewable evidence signals |
| [followup-pattern.md](followup-pattern.md) | Post-interview follow-up rule (video + timing research) |
| [video-analysis-runbook.md](video-analysis-runbook.md) | Analyse a recording and attach the findings to a stopped live session |
| [stt-decision.md](stt-decision.md) | Speech-to-text choice and why hosted providers are off |
| [docker.md](docker.md) | Container usage |

## Research (models, datasets, experiments)

| Doc | What it covers |
|---|---|
| [research-pipeline.md](research-pipeline.md) | Offline pipeline: datasets, feature extraction, processing videos |
| [data-strategy.md](data-strategy.md), [data-storage.md](data-storage.md) | Datasets and where data lives |
| [staged-interviews.md](staged-interviews.md), [staged-recording-protocol.md](staged-recording-protocol.md) | Staged-interview protocol and recording/import |
| [audio-features.md](audio-features.md), [audio-baseline.md](audio-baseline.md), [audio-delivery-experiment.md](audio-delivery-experiment.md), [allsstar-audio.md](allsstar-audio.md) | Audio features and the read-vs-spontaneous models |
| [transcript-baseline.md](transcript-baseline.md), [text-model-comparison.md](text-model-comparison.md), [beemo-benchmark.md](beemo-benchmark.md), [detector-followup.md](detector-followup.md) | AI-text detector research |
| [synthetic-positives.md](synthetic-positives.md), [verbatim-pilot.md](verbatim-pilot.md) | Synthetic AI-assisted answers and pilots |
| [audio-transcript-research-update.md](audio-transcript-research-update.md) | Research update (2026-10-08) |
| [stt-streaming-benchmark.md](stt-streaming-benchmark.md), [teammate-validation.md](teammate-validation.md) | Benchmarks and heavy validation runs |

## Historical (kept for reference, partly out of date)

| Doc | Note |
|---|---|
| [end-to-end-integration.md](end-to-end-integration.md) | Phase 4 local API; live capture and scoring have since been added |
| [LIVE_STT_TEAMMATE_TESTING.md](LIVE_STT_TEAMMATE_TESTING.md) | Phase 6 test guide for an older branch; the README's run steps replace it |
| [demo-handoff.md](demo-handoff.md) | Video + LLM follow-up demo handoff (research) |
