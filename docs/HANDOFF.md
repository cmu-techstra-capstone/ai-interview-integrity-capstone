# Integration Handoff — `integration/live-e2e-v2`

**Branch:** `integration/live-e2e-v2`  
**Last updated:** 2026-11-29  
**PR target:** `main`

This branch stacks on `leo/research-on-main` (Leo's visual research work, formerly
PRs #6/#9/#11, ported onto `main`). The integration adds live streaming transcription,
durable session storage, and the stored-session display layer for the Meet overlay panel.

---

## What is in this branch (not in main)

### Inherited from `leo/research-on-main` (not Aman's work)
Leo's research port: head-pose + gaze, baseline-relative look-away events, follow-up rule,
LLM reviewer brief, synthetic-positive pipeline, HANSEN / ALLSSTAR research. These arrive
as-is; do not rebase or squash them.

### Integration work added on this branch (Aman)
Commits from `71c0b5e` through `d504af2`:

| Commit | Summary |
|---|---|
| `71c0b5e` | Streaming STT abstraction, candidate adapters, replay benchmark |
| `2140722` | Persist live sessions; keep research analysis off the capture path |
| `744aef3` | Show saved live sessions and honest result states in the Meet panel |
| `32738ea` | Model adapters with trusted-root gate before any pickle load |
| `2baff3c` | Fix live transcript timeline, segment order, speaker, memory bounds |
| `183266a` | Connect streaming transcription to the live Meet path, off the request path |
| `1a5be50` | Bring the review dashboard onto the integration trunk |
| `4d3c7fd` | Declare the research-models extra and ignore the live session store |
| `f1200b0` | Staged-interview ingestion, condition coverage and grouped evaluation |
| `668823d` | Connect live research adapters to the real trained models |
| `3468977` | Preserve transcript history and capture-time offsets through failure and overload |
| `4aa2929` | Record Phase 7 state and verified model/STT readiness (PROJECT_STATE.md) |
| `2ec9093` | Freeze `live_model_result.v1`; carry result provenance through persistence |
| `67bfa2b` | Checkpoint before checking out main |
| `d504af2` | Wire stored-session state into live result view and overlay panel |

---

## Verification results (2026-11-29, commit `748df9f`, macOS, Python 3.13.5, Node 20.20.0)

Run by Aditi's agent in a clean worktree.

| Check | Result |
|---|---|
| `pytest -q` (`.[dev,api,research-models]`) | **628 passed, 0 failed, 96 skipped** |
| `extensions/meet-overlay`: `npm ci`, `npm test`, `npm run build` | **81 tests passed (11 files)**; build + dist verification OK |
| `frontend`: `npm ci`, `npm test`, `npm run build` | **16 tests passed**; `tsc -b` + vite build OK |

Skips in the Python run: ffmpeg/ffprobe not installed on the test machine (most of the 96:
ingestion, pipeline, staged, storage, STT baseline, transcript baseline) and optional
`torch` / text-research extras not installed. These paths are **not** covered by this run.

## What has NOT been verified

- Python tests that need **ffmpeg/ffprobe** or **torch** (skipped above).
- **No real faster-whisper inference** run.
- **No live Meet walkthrough** performed.
- **Research classifier artifacts not bundled** — ALLSSTAR / HANSEN adapters return
  `model_unavailable`. No live audio/text prediction from a real trained artifact.
- **Model baseline reproduction and improvement are pending.** Improved detection has
  not been demonstrated.

PR stays **draft** until the items above are verified.

---

## Remaining work for a friend to verify

### 1. Python test suite

```bash
git clone https://github.com/cmu-techstra-capstone/ai-interview-integrity-capstone.git
cd ai-interview-integrity-capstone
git fetch origin
git checkout integration/live-e2e-v2
git pull --ff-only origin integration/live-e2e-v2
git rev-parse HEAD   # record this hash

python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
pytest -q
# Expected: existing suite passes; new live-session persistence tests pass
```

### 2. Meet overlay build + tests

```bash
# From the repo root (requires Node ≥ 18, npm)
cd extensions/meet-overlay
npm ci
npm test          # run jest; storedSessionState + resultView tests are new
npm run build     # confirm dist is generated without error

cd ../../frontend
npm ci
npm test
npm run build
```

Record the final test counts and any failures.

### 3. STT + live Meet walkthrough (needs weights + disk)

Follow **[LIVE_STT_TEAMMATE_TESTING.md](LIVE_STT_TEAMMATE_TESTING.md)** in full.
Requires `faster-whisper` weights (~500 MB free) and a real Chrome + Meet session.

```bash
# One-time model populate (see §C of LIVE_STT_TEAMMATE_TESTING.md)
source .venv/bin/activate
pip install -e ".[api,dev,stt-faster-whisper]"
python - <<'PY'
from interview_integrity.transcription.adapters.faster_whisper import FasterWhisperTranscriber
FasterWhisperTranscriber(model_size="small", device="cpu", compute_type="int8",
                         word_timestamps=True, allow_download=True)
print("ready")
PY

# Start the API
INTERVIEW_INTEGRITY_API_ALLOWED_ORIGINS="chrome-extension://<your-ext-id>" \
  python -m interview_integrity.api.app
```

Then load the Meet extension, start a call, enable Live mode, and confirm:
- Transcript segments appear in the Live Results panel.
- Segments persist across panel close/reopen (the new storedSessionState behaviour).
- `model_unavailable` shown for research classifiers (expected).

### 4. Report results

Add a row to `docs/PROJECT_STATE.md` §5 for each verified run, then open a follow-up
commit on this branch (or a new PR) with the updated state.

---

## Branch tracking / push note

This branch currently has upstream set to `origin/leo/research-on-main`. Before
pushing, the upstream is reset to `origin/integration/live-e2e-v2` (a same-named
remote branch). **Do not push to Leo's branch.**

---

## Contacts

- Aman Prabhune (`aprabhun@andrew.cmu.edu`) — integration work, Python backend, overlay API
- Leo — visual research layer (commits before `71c0b5e` on this branch)
