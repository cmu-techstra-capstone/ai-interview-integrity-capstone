# Live signal score: demo tuning (simulated data)

**Status:** tuned for a staged demo on simulated answers. Not validated on real interviews.
The API keeps `calibrated: false`; the panel labels the gauge "Demo-tuned".

## What the score measures

For each finished answer, how much more polished its delivery is than the same candidate's
other answers (median of the others, at least 3 required). Signals, weight, full-scale change:

| Signal | Weight | Full strength at |
|---|---|---|
| Faster speech than usual | 0.45 | +30% words per minute |
| Fewer long pauses (>= 1 s) than usual | 0.35 | -70% long pauses per 100 words |
| Fewer fillers than usual | 0.20 | -70% fillers per 100 words |
| Self-corrections | 0 (measured, not scored) | |

Score = 9 x weighted mean strength. Bands: 0-3 low, 4-5 worth a second look, 6-9 high.
Source: `src/interview_integrity/live/signal_score.py`.

## How it was tuned

`experiments/signal_score/simulate_and_tune.py` generates word-level timelines for
simulated candidates and runs them through the real pipeline (`answers_view` ->
`session_signal`), scoring after each answer as in a live call.

- **natural**: the person's own pace, pauses and fillers, with answer-to-answer noise.
- **ai_like** (read aloud): about 25% faster, about 85% fewer pauses, almost no fillers.
- **fluent_natural** (hard negative): a smooth but spontaneous answer.

These behaviours are **our assumptions**. The tuning shows the score separates the staged
demo condition; it cannot show it detects real AI use.

Held-out simulated results (400 calls, 3-answer baseline):

| Weights | Natural scored low | Natural false high | AI-like scored high | Fluent false high | AI-like read at normal speed, scored high |
|---|---|---|---|---|---|
| Chosen (above) | 76% | 11% | 87% | 32% | 64% |
| Search optimum (speed-heavy) | 83% | 6% | 86% | 25% | 38% |

The search optimum relied almost only on speed and failed when a reader kept a normal pace,
so the balanced weights were chosen by hand.

## Check on one real recording

Replayed the 2026-12-03 staged Meet call (4 hesitant answers, 1 read from a script) with the
fixed merge and pause measure: gauge read waiting, waiting, waiting, 2 (low), then **7 (high)**
on the read answer. One recording, one speaker; not evidence of accuracy.

## Known limits

- Smooth, prepared or expert speakers score high (32% false high in the hard-negative class).
- Someone paraphrasing AI output naturally will score low.
- Whisper drops most "um"/"uh", so fillers contribute little.
- Needs 3 earlier answers before the first score.
