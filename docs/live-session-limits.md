# Live session limits, transcription modes and overload behaviour

Scope: the live Google Meet tab-audio path (`src/interview_integrity/live/`, `api/app.py`).
Every value is overridable with an `INTERVIEW_INTEGRITY_`-prefixed environment variable.

## Timebase

One session timeline, in **seconds as floats**, with `t = 0.0` at the first accepted
PCM chunk. Every transcript `start_seconds`/`end_seconds`, every per-word `start`/`end`,
and every analysis window is on that one timeline. Nothing in the live payload uses
milliseconds; the client's `client_rel_start_ms` is the one exception and is a client
clock reading, not a timeline value.

`LiveSession.buffer_start_seconds` is the absolute offset of the first byte still
resident in `pcm_buffer`. It is advanced **only** by `trim_buffer_tail()`, so
`buffer_start_seconds + buffered_seconds == session_audio_seconds` always holds.
Window timestamps are derived from it. This is the invariant that was previously
missing: windows were measured from the buffer, so after the first trim every segment
claimed to start at `t = 0.0`.

## Limits

| Setting | Default | What it bounds |
|---|---|---|
| `live_max_session_seconds` | 90 min | Total captured audio per session. |
| `live_session_ttl_seconds` | 120 min | Server-side reclaim for a session nobody stopped. |
| `live_idle_ttl_seconds` | 15 min | No chunks for this long means capture died. |
| `live_max_session_bytes` | 8 MiB | **Resident** buffered audio (~4 min of backlog). |
| `live_max_chunk_bytes` | 256 KiB | One transport chunk. |
| `live_stream_queue_seconds` | 20 s | Streaming worker queue depth. |
| `live_max_sessions` | 2 | Concurrent live sessions. |

The byte limit is a **memory** bound, not a session-length bound. It is checked
against bytes currently in the buffer, never against a lifetime counter: the old
behaviour compared a monotonic total against 8 MiB and so failed any healthy session
after about 4 minutes 22 seconds. `bytes_accepted` is retained for reporting only.

## Expiry and overload — what actually happens

Nothing here silently discards results, and nothing degrades into "no risk".

* **Duration cap reached** → the chunk is rejected with `session_duration_limit` and a
  message naming the configured maximum. The session's results stay readable.
* **Idle or TTL expiry** → `LiveSessionStore._expire_locked` reports
  `capture_idle_timeout` or `session_ttl_exceeded` through `on_expire`, the stored
  session is marked **interrupted**, and its transcript and results remain reviewable.
  Capture is never silently resumed.
* **Backend shutdown** → still-open sessions are marked interrupted
  (`backend_shutdown`); on restart `recover_after_restart()` leaves them interrupted.
* **Resident buffer full** → the chunk is rejected with `buffer_memory_limit`, meaning
  transcription is not keeping up with capture.
* **Streaming queue full** → the newest chunk is dropped and an `audio_dropped`
  quality warning is raised, worded so a gap cannot be read as the candidate being
  silent. Drops are counted in the worker's stats.
* **STT fails or is unavailable** → status becomes `failed` / `unavailable` with a
  message. The buffer is trimmed to `max_buffer_seconds` (30 s) so a dead transcriber
  cannot grow memory without bound, and any discarded audio raises `audio_dropped`.
  No transcript is invented and no research result becomes available.

## Transcription modes

`live_transcription_mode` selects how audio becomes transcript:

* **`window`** (default) — batch faster-whisper over accumulated windows, run inline
  in the chunk request. Unchanged existing behaviour; demo and offline flows are
  untouched.
* **`stream`** — `LiveStreamWorker` runs a `StreamingTranscriber` on a background
  thread fed by a bounded queue. The chunk endpoint enqueues and returns, so
  transcription is off the capture request path. Partials and their final share one
  segment id, so a revision updates that row in place rather than appending a
  duplicate; ordering comes from the `segments.ordinal` column and never from
  inferred timestamps.

`live_streaming_stt` defaults to `faster-whisper-small-int8-streaming`, the **local**
option. Hosted providers (Deepgram, AssemblyAI) are configurable but additionally
require an API key and explicit external-upload authorization, neither of which this
project has granted. See `docs/stt-decision.md`.

## Speaker attribution

Meet tab audio is a single mixed stream and nothing in this path runs diarization, so
segments carry `speaker = "unknown"` and the panel renders "Unattributed speech". The
previous hardcoded `"Candidate"` asserted something no component had established, in a
tool whose output informs a judgement about that candidate. A real speaker value must
come from diarization or manual marking.
