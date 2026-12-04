# Live session persistence + dashboard integration

One stored backend session is the source of truth for **both** the floating Meet panel and the
review dashboard. Raw audio is never stored.

## Design (smallest thing that works)

- **Storage:** one stdlib SQLite file (`data/live_sessions/live.sqlite3`, git-ignored; no new
  dependency). Env: `INTERVIEW_INTEGRITY_LIVE_DB_PATH`. Tables: sessions, segments, evidence,
  results (append-only history), findings (video imports). Written incrementally after every chunk.
- **Session ID:** backend-issued UUID at `POST /v1/live/sessions`; the same ID is used by chunks,
  stop, reload, restart, the dashboard URL and deletion.
- **Transcript:** segments are upserted by segment ID. A final is never downgraded by a late partial;
  an identical re-delivered final (same window + text) is dropped. Only final-text changes bump the
  text revision, so partials never invalidate analysis.
- **Results contract** (`live/analysis.py`): `modality`, `target`, `status`
  (`available | insufficient_evidence | model_unavailable | failed | no_result`), `label`, `evidence`,
  `model_id`, `model_version`, `window_start/end_seconds`, `input_revision`, `stale`, `is_fixture`,
  `raw_score`. `label`/`raw_score` are forced to `null` unless `status == available`; a target with no
  input is `no_result`, never 0 / low risk. No score formula exists in this code.
- **Stale vs current:** each result records the input revision it used. `stale = result revision <
  current revision` for its modality, computed on read.
- **Non-blocking:** chunk requests only decode, transcribe and persist. Analysis runs on a
  single background worker (coalesced per session); a slow or crashing model cannot delay capture and
  is stored as `failed`.
- **Fixtures:** `INTERVIEW_INTEGRITY_LIVE_FIXTURE_MODELS=1` swaps in `fixture-audio` / `fixture-text`
  (version `fixture-0`). Their results carry `is_fixture: true` and an evidence string starting
  `FIXTURE OUTPUT`; they never carry a score. Off by default.
- **Interrupted sessions:** backend restart/shutdown, idle/TTL expiry, or a client report
  (`POST .../interrupt`, sent by the extension after its service worker restarts) set
  `status = interrupted` + `interrupted_reason`. Saved data stays reviewable. Capture is **never**
  resumed: later chunks get `409 session_interrupted`; the user must press Start to get a new session.
- **Retention:** every session payload and `GET /v1/live/retention` state it: audio is transient
  (memory only); transcripts/evidence/results are kept until deleted, or auto-deleted after
  `INTERVIEW_INTEGRITY_LIVE_RETENTION_DAYS` if set (closed sessions only). `DELETE
  /v1/live/sessions/{id}` removes everything for a closed session (`409` while capturing).
- **Real vs demo:** `sessions.origin` is `live` or `sample`; list endpoints return `live` only. The
  extension's demo mode and the dashboard's sample interviews never touch this store.
- **Video findings:** `POST /v1/live/sessions/{id}/video-findings` takes Leo's `followup_pattern.v1`
  JSON (after the live session has ended). Stored in a separate table, shown on the timeline with
  `source: "video_import"`. Re-importing the same recording replaces only that recording's findings.
  Without `offset_seconds` they are marked **unaligned** (recording time ≠ session time).

## API summary

| Method | Path | Purpose |
|---|---|---|
| POST | `/v1/live/sessions` | start (consent + Meet affirmation) |
| POST | `/v1/live/sessions/{id}/chunks` | audio chunk → transcript persisted, analysis queued |
| GET | `/v1/live/sessions` | real sessions (dashboard list) |
| GET | `/v1/live/sessions/{id}` | stored session (panel + dashboard) |
| GET | `/v1/live/sessions/{id}/timeline` | live items + video findings on one axis |
| POST | `/v1/live/sessions/{id}/stop` | final flush; idempotent |
| POST | `/v1/live/sessions/{id}/interrupt` | client reports lost capture |
| DELETE | `/v1/live/sessions/{id}` | delete a closed session |
| POST | `/v1/live/sessions/{id}/video-findings` | attach post-interview video analysis |
| GET | `/v1/live/retention` | retention policy |

## Manual walkthrough

Setup (three terminals):

```bash
# 1. backend (fixtures on because no real models are bundled; fake STT needs no weights)
INTERVIEW_INTEGRITY_API_ALLOWED_ORIGINS=chrome-extension://<ext-id>,http://127.0.0.1:5173 \
INTERVIEW_INTEGRITY_LIVE_DEFAULT_STT=fake-live \
INTERVIEW_INTEGRITY_LIVE_FIXTURE_MODELS=1 \
python -m interview_integrity.api

# 2. extension
cd extensions/meet-overlay && npm install && npm run build   # load dist/ unpacked

# 3. dashboard (Leo's app + the live view; see "Dashboard branch" below)
cd frontend && npm install && npm run dev                    # http://127.0.0.1:5173
```

1. **Capture + persistence.** Join a Meet, open the panel → Live Audio → consent → Start. Within
   ~10 s the transcript appears; under "Audio results" / "Transcript text results" each target shows
   status, evidence, model `fixture-audio · fixture-0`, covered window, and a **FIXTURE** badge.
   Short/silent input shows *Insufficient evidence* (or *No result yet*) with "Not scored".
2. **Stale vs current.** While talking, a result may show a dashed card with "Stale: newer input
   exists…" until background analysis catches up, then the badge disappears.
3. **Stop / reload.** Stop → results stay. Reload the Meet tab and reopen the panel: Live Audio
   shows the same stored session (session id in "Stored session").
4. **Backend restart.** Start capture, then kill and restart the backend. Panel/dashboard show
   *interrupted — capture was not resumed*, with everything saved so far. Press Start for a new session.
5. **Dashboard deep link.** Click **Open dashboard** → opens `http://127.0.0.1:5173/#/live/<id>` for
   exactly that session; compare results with the panel (same data).
6. **Video import.** Stop the session. In the dashboard session page choose a `followup_pattern.v1`
   JSON (optionally an offset). Rows labelled **Video import** join the timeline (unaligned unless
   an offset was given); the live results above are unchanged. The existing Interviews import is untouched.
7. **Retention/deletion.** Retention text appears in the panel and dashboard. Delete from either
   (closed sessions only); the session disappears from both and `data/live_sessions` rows are gone.

## Dashboard branch

Leo's dashboard is not on `main`; it lives on `origin/leo/dashboard-video-analysis`. The live view
is an additive patch on top of it (local branch `feature/live-session-dashboard`, worktree at
`.worktrees/leo-dashboard`, **uncommitted, not pushed**):

- new: `frontend/src/live/{liveSessions.ts,LivePage.tsx,live.css,liveSessions.test.ts}`, `src/vite-env.d.ts`
- edited: `src/main.tsx` (route switch for `#/live…`), `src/App.tsx` (one sidebar link),
  `package.json` (test script also runs the new test)

## Tests

- `tests/test_live_persistence.py` (backend integration, 24 tests)
- `extensions/meet-overlay`: `src/live/resultView.test.ts`, additions to `captureSession.test.ts`, `client.test.ts`
- dashboard: `frontend/src/live/liveSessions.test.ts`

## Not done / limits

- The live processor still emits only **final** segments; the store and API handle partial→final,
  but nothing produces partials until a streaming STT does.
- The SQLite file is unencrypted and holds transcripts (participant content). Treat it like other `data/` content.
- Analysis revisions are per modality (audio/text); there is no per-answer attribution yet.
- Not exercised in a real Chrome/Meet session in this change; extension behavior is covered by unit tests, the build and `verify-dist`.
