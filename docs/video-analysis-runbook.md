# Video analysis runbook

How to turn one recorded interview into follow-up findings and attach them to a stopped live
session. Verified end to end on 2026-12-09 against `feature/handover-baseline-ci` (`4c998ee`) with a
7.5-minute self-recorded interview: 6/6 questions located, and 6 follow-up results plus 49 video
events attached to a stopped session through the running helper, both by `curl` and from the
dashboard (import, bad-file rejection, re-import with an offset, reload).

The output is a review aid. It never contains a score, a probability or a verdict.

## 1. Video environment (once)

Use Python 3.12 (MediaPipe 0.10.21 has no 3.13 wheels) and a separate venv from the helper's `.venv`.

```bash
python3.12 -m venv .venv-video
.venv-video/bin/pip install -r experiments/video/requirements.txt faster-whisper "av>=11,<19"
```

The `av<19` pin is required: PyAV 19 removed an argument faster-whisper passes, and transcription
fails with `TypeError: open() got an unexpected keyword argument 'metadata_errors'`.

## 2. Model files (once, not in git)

| File | Put it at | Source | Licence |
|---|---|---|---|
| `face_landmarker.task` | `data/models/video_research/` | MediaPipe model URL in `experiments/video/README.md` | Apache 2.0 |
| `mobileone_s0_gaze.onnx` | `data/models/video_research/` | Release URL in `experiments/video/README.md` | Gaze360-trained, **non-commercial research only** |
| faster-whisper weights (`base.en` or `small`) | any folder, passed with `--asr-model` | Hugging Face (`Systran/faster-whisper-base.en`) or the README download command | MIT |

```bash
mkdir -p data/models/video_research
curl -fsSL https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task \
  -o data/models/video_research/face_landmarker.task
curl -fsSL https://github.com/yakhyo/gaze-estimation/releases/download/weights/mobileone_s0_gaze.onnx \
  -o data/models/video_research/mobileone_s0_gaze.onnx
```

The gaze weights must be replaced or licensed before any commercial use.

## 3. Analyse one recording (one command)

Questions read aloud from a list (no transcript needed):

```bash
.venv-video/bin/python experiments/fusion/analyze_video.py interview.mp4 \
  --questions questions.txt --asr-model <faster-whisper-folder> \
  --include-text --recording-id <name> --out data/processed/analyze/<name>.json
```

With a speaker-labelled transcript instead, replace `--questions …` with
`--transcript transcript.json --interviewer-name "<interviewer>"`.

- `--include-text` keeps the question wording; without it every answer shows as "Question N".
- `--brief` adds an LLM reviewer note per flagged answer and needs `OPENROUTER_API_KEY` in `.env`.
  By default the note sees only the computed conditions and the question, not the answer.
- Expect roughly 45–75 s of CPU time for a 7–8 minute recording.
- Each answer ends as `suggest_followup`, `no_pattern` or `insufficient_evidence`.

## 4. Attach to a stopped live session

The helper accepts the JSON only after the session has stopped (an active session returns `409`).

**In the dashboard** (helper and `npm run dev` running): open the interview at
`http://127.0.0.1:5173/#/live/<session_id>`, scroll to **Recorded video analysis**, optionally enter an
offset, and choose the JSON with **Import video analysis**. The card then lists each answer's status,
its conditions and any accepted reviewer brief. The file is checked in the browser before it is sent.

**From the command line**, with the helper running (`scripts/start-helper.sh <extension-id>`):

```bash
H=http://127.0.0.1:8765
curl -s $H/v1/live/sessions                       # find the session_id; status must be "stopped"
python3 -c "import json,sys; print(json.dumps({'analysis': json.load(open(sys.argv[1])), 'offset_seconds': None}))" \
  data/processed/analyze/<name>.json > /tmp/video-findings.json
curl -s -X POST "$H/v1/live/sessions/<session_id>/video-findings" \
  -H 'Content-Type: application/json' --data @/tmp/video-findings.json
# → {"ok":true,"import":{"imported":55,"recording_id":"<name>","aligned":false}}
curl -s "$H/v1/live/sessions/<session_id>/timeline"   # items with "source": "video_import"
```

- `offset_seconds` maps recording time to session time (session time = recording time + offset).
  Leave it `null` when unknown: findings are stored but marked `aligned: false`.
- Re-importing the same `recording_id` replaces only that recording's findings; live results and
  their history are never changed.

## 5. Where the findings appear

- **Real interviews** (`#/live/<session_id>`): the **Recorded video analysis** card shows the stored
  findings after every reload, with counts per status and the number of video events.
- **Sample dashboard** (`#/interviews`): its **Import video analysis** button loads a JSON in the
  browser only, for a quick look without a helper. Nothing is saved.

`frontend/src/live/LivePage.tsx` holds the earlier import screen and is no longer routed; the card in
`review/ReviewApp.tsx` replaces it.

## Troubleshooting

| Symptom | Fix |
|---|---|
| `metadata_errors` TypeError during transcription | Install `av>=11,<19` in `.venv-video` |
| `questions: found 0/N` | Questions must be read aloud close to the listed wording; check the ASR model path |
| All answers `insufficient_evidence` | Face not visible, or answers fall inside the first 30 s baseline |
| `409 session_active` on import | Stop the live session first |
| `invalid_schema` / `invalid_analysis` | The file must be `followup_pattern.v1` from `analyze_video.py`, unedited |
