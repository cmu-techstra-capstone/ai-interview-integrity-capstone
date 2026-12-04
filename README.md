# AI Interview Integrity

CMU × Techstra capstone. A tool that sits in a Google Meet interview, listens to the
candidate, and helps the interviewer notice answers that sound unusually polished for that
person, so they can ask a follow-up question.

- **During the call:** a floating panel in Meet shows a live **0–9 signal score** per answer
  and **suggested follow-up questions**.
- **After the call:** a **review dashboard** shows every interview with its transcript, a score
  per answer, the reasons behind it, and a short written analysis.

> The score compares each answer with **the same candidate's other answers** (speaking speed,
> long pauses, filler words). It is tuned on simulated data and is **not a probability of AI
> use**. Prepared or expert speakers can score high. It never makes a decision; a high score
> means "ask a follow-up", never "reject".

---

## What's in the repo

| Part | Folder | What it does |
|---|---|---|
| **Meet panel** (Chrome extension) | `extensions/meet-overlay/` | Captures the Meet tab's audio after consent and shows the score and follow-ups. |
| **Local helper** (Python API) | `src/interview_integrity/` | Runs on your laptop: speech-to-text (Whisper), splits answers, scores them, saves transcripts. |
| **Review dashboard** (web app) | `frontend/` | Lists interviews and shows the full review. Also includes the original sample-data mock. |
| Research | `experiments/`, `reports/`, `notebooks/` | Model and dataset research (video gaze, audio/text classifiers). Not needed to run the product. |
| Tests | `tests/` and `*.test.ts` | Python, extension and dashboard tests. |
| Docs | `docs/` | Design notes. Start with the files listed at the end of this page. |

## How it works

```
Google Meet tab ──audio──▶ Meet panel (extension) ──0.5 s chunks──▶ Local helper on 127.0.0.1:8765
                                ▲                                     │ Whisper speech-to-text
                                │ score + follow-ups (every 2.5 s)    │ split into answers, measure, score
                                └─────────────────────────────────────┤ save transcript + scores (local file)
                                                                      ▼
                                             Review dashboard (127.0.0.1:5173) reads the same saved data
```

Everything runs on the interviewer's laptop. Audio is never saved; only transcripts and scores
are stored locally. Nothing is sent to an external service.

---

## Setup (once)

You need **Python 3.10+**, **Node 20+** and **Google Chrome**.

```bash
# 1. Python helper
python3 -m venv .venv
.venv/bin/pip install -e ".[api,stt-faster-whisper]"

# 2. Download the speech-to-text model (~500 MB, one time)
.venv/bin/python -c "from interview_integrity.transcription.adapters.faster_whisper import FasterWhisperTranscriber as T; T(model_size='small', device='cpu', compute_type='int8', allow_download=True); print('model ready')"

# 3. Build the Meet panel
cd extensions/meet-overlay && npm ci && npm run build && cd ../..

# 4. Install the dashboard
cd frontend && npm ci && cd ..
```

**Load the extension in Chrome:** open `chrome://extensions`, turn on **Developer mode**,
click **Load unpacked**, choose `extensions/meet-overlay/dist`. Copy the **ID** shown on the card;
you need it below. Pin the extension from the puzzle-piece menu.

## Run it

Use two terminals from the repo root:

```bash
# Terminal 1: the helper (keep it running)
scripts/start-helper.sh <your-extension-id>

# Terminal 2: the dashboard → open http://127.0.0.1:5173
cd frontend && npm run dev
```

Then in a Meet call:

1. Click the extension icon, then the round **II** button to open the panel.
2. Tick **consent** and click **Start listening**.
3. The candidate's speech is transcribed. After 3 answers the panel has learned their usual
   delivery and scores each new answer. Follow-up questions appear from a score of 3.
4. Click **Stop**, then **Open in dashboard** to review the interview.

The extension only hears the **other** participants (the candidate), not your own microphone.
For testing, join the call from a second device.

## When something goes wrong

| What you see | Fix |
|---|---|
| Panel: "Backend disconnected" | The helper isn't running, or was started with a different extension ID. |
| Panel: "Extension context invalidated" | You reloaded the extension. Refresh the Meet tab. |
| Dashboard: "Helper offline" | Start the helper with `scripts/start-helper.sh`, and use port **5173**. |
| `npm run dev`: "port 5173 is in use" | The dashboard is already running in another terminal. Use that one. |
| Score stays "Waiting" | It needs 3 earlier answers first. Leave ~3 s of silence between answers. |

After changing extension code: `npm run build` in `extensions/meet-overlay`, click ↻ on the
extension card, then refresh the Meet tab. After changing helper code: restart the helper.

---

## Tests

```bash
.venv/bin/pip install -e ".[dev]"
.venv/bin/python -m pytest -q                   # Python
cd extensions/meet-overlay && npm test          # Meet panel
cd frontend && npm test                         # dashboard
```

## Hosting

The dashboard can be published as a static site to Cloudflare (`cd frontend && npm run deploy`,
needs Node 22 for the Cloudflare CLI). The hosted page does **not** include interview data. Real
interviews stay on the laptop that recorded them and are only readable from
`http://127.0.0.1:5173`, by design. Running the helper in the cloud would send candidate audio
off the laptop and needs team approval.

## Current limitations

- The score is tuned on simulated answers, not validated on real interviews.
- Whisper drops most "um"/"uh", so filler words count for little.
- If interviewer and candidate speak into the same device, their voices are mixed in the transcript.
- One laptop, one user: no accounts or shared server yet.
- Research classifiers (audio/text models) are not bundled and show as unavailable.

## Further reading

- `docs/README.md`: index of all docs, grouped by purpose
- `docs/HANDOFF.md`: one-page current status and open decisions
- `docs/signal-score-tuning.md`: how the score works and how it was tuned
- `docs/architecture.md`: system design
- `docs/PROJECT_STATE.md`: detailed project status
- `docs/decisions.md`: open and settled design decisions
- `docs/research-pipeline.md`: the offline research pipeline (datasets, feature extraction)
