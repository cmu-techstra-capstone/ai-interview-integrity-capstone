# Handoff: current status

**Branch:** `integration/live-e2e-v2` (PR #13 → `main`) · **Updated:** 2026-12-03 ·
**Safe point:** tag `working-2026-12-03`

How to set up and run everything: see the main [README](../README.md).

## What works (verified on real Google Meet calls, 2026-12-03)

- **Live capture:** the extension captures the Meet tab's audio after consent and streams it to
  the local helper. The candidate is heard once, with no echo.
- **Transcription:** local faster-whisper (small, CPU, int8) with a voice-activity filter. Silence
  produces no invented words, and overlapping windows produce no duplicate words.
- **Answers and measurements:** speech is split into answers at ≥ 2.5 s of silence. Each answer gets
  speaking speed, long pauses (including pauses hidden inside stretched words) and fillers,
  compared with the median of the same candidate's other answers.
- **Live 0–9 score + follow-ups in the panel:** scored after 3 earlier answers. Follow-up questions
  appear from a score of 3, built from a fixed question bank plus a quote of the answer (no external model).
  In the staged test, hesitant answers stayed low and a read-aloud answer scored 9.
- **Review dashboard (Techstra theme):** list of real interviews, plus per-interview analysis, score
  chart, usual delivery, answer cards with transcript, reasons, follow-ups and reviewer notes,
  full transcript, export and delete.

## Verified

| Check | Result |
|---|---|
| `pytest -q` | 759 passed |
| Meet panel `npm test` + build | 87 passed, dist verified |
| Dashboard `npm test` + build | 23 passed |
| Clean-install check | `pip install -e ".[api,stt-faster-whisper]"` alone runs the helper |
| Live Meet calls | 4 staged calls (see `docs/signal-score-tuning.md` for the scored one) |

## Honest limits

- The score is **tuned on simulated answers**, not validated on real interviews. It measures delivery
  relative to the candidate, not AI use; prepared or expert speakers can score high.
- When interviewer and candidate share a device, both voices are transcribed together.
- One laptop, one user. The hosted dashboard (Cloudflare) shows design and sample data only; real
  interviews are readable only on the laptop that recorded them.
- Research classifiers (ALLSSTAR / HANSEN) are not bundled and show as unavailable.

## Decisions needed (team / Techstra)

1. **Dataset licensing:** `processed/` and `manifests/` contain data derived from research datasets
   (e.g. Michigan deception transcripts) in a **public** repo. Confirm licences or remove them.
2. **Merge plan:** PR #13 already contains #12 (research port), #7 (frontend mock) and #14 (video
   analysis in the dashboard; files identical as of 2026-12-03). Close those three after merging #13.
3. **Cloud hosting of the helper:** would send candidate audio off the laptop; needs approval,
   consent and retention rules.
4. **Calibration data:** real interviews with known conditions are needed before the score means more
   than "unusual delivery for this person".

## Known follow-ups

- The extension uses the deprecated `ScriptProcessorNode`; move to `AudioWorkletNode` before Chrome removes it.
- The hosted dashboard's offline message suggests a helper command that the helper refuses for
  non-local origins; it should point to `http://127.0.0.1:5173` instead.

## Handover additions (baseline + models)

- Live baseline now skips greetings / mic checks and supports an optional **Start baseline
  learning** control in the Meet panel (`POST /v1/live/sessions/{id}/baseline/start`).
- Research model plug-in steps: [model-integration.md](model-integration.md). Licensed
  HANSEN/ALLSSTAR weights are **not** bundled; Aditi remains a typed stub until her adapter lands.
- CI: `.github/workflows/ci.yml` runs pytest + Meet overlay + dashboard tests.
