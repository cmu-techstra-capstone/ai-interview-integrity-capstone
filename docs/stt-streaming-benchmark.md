# Streaming STT comparison harness

**Status (2026-11-28):** Harness and adapters implemented and unit-tested with fakes.
**No real streaming run has happened** — no authorized recordings and no
`DEEPGRAM_API_KEY` / `ASSEMBLYAI_API_KEY` are available in this environment. Nothing
is approved or recommended here; see "Blocker" below.

## Why this is separate from `transcription/benchmark.py`

The existing `stt-benchmark` command measures *offline bulk-upload* behavior: whole
files in, one transcript out, scored for WER/filler-recall/real-time-factor. That is
not comparable to live streaming latency, so this is a second harness
(`stt-stream-benchmark`) with its own interface, adapters and metrics. The two are
never combined into one report.

## Current capture format (reused, not changed)

Verified from `docs/live-tab-audio-capture.md` and `live/pcm.py`/`live/session.py`:

- Mono 16-bit PCM, little-endian (`pcm_s16le`), target 16 kHz (8000–48000 accepted by
  the PCM decoder).
- Transport chunks ~1–2 s (bounded HTTP POST, not WebSocket, in the live Meet path).
- The existing live pipeline (`live/processor.py`) is *windowed re-inference*, not true
  incremental streaming: it accumulates ~4–8 s windows (2 s overlap) and re-runs batch
  faster-whisper, emitting only finalized, suffix-deduplicated segments — no partials.

The streaming harness reuses this chunk shape (default `--chunk-ms 100`, configurable)
for realistic real-time replay, and reuses `Transcriber`/`Transcript`
(`transcription/base.py`), `evaluate.edit_counts` (WER), and `audio/vad.py`
(speech-interval detection for delay baselines) rather than re-implementing them.

## Streaming adapter interface (new: `transcription/streaming.py`)

The existing `Transcriber.transcribe(path) -> Transcript` is batch-only (confirmed by
reading `transcription/base.py`) and cannot express partial/final revisions, so a
parallel `StreamingTranscriber` interface was added:

```python
class StreamingTranscriber(abc.ABC):
    def open(self, *, sample_rate: int, on_event: Callable[[StreamEvent], None]) -> None: ...
    def send_chunk(self, pcm_s16le: bytes) -> None: ...
    def close(self, *, timeout: float = 5.0) -> None: ...
```

`StreamEvent.kind` is one of `ready | speech_started | partial | final | error`.
`is_final` is expressed as `kind` rather than a boolean so dedup logic and the harness
can treat "no partials at all" (the faster-whisper baseline) as a valid, honestly
reported shape rather than a special case.

### Candidates implemented (`transcription/adapters/`)

| Candidate | Registry name | Model identifier (verified 2026-11-28) | Protocol |
|---|---|---|---|
| Deepgram | `deepgram-nova-3-streaming` | `nova-3` | `wss://api.deepgram.com/v1/listen`, `Authorization: Token <key>` |
| AssemblyAI | `assemblyai-stt-3.7-realtime` | `assemblyai-stt-3-7-realtime` | `wss://streaming.assemblyai.com/v3/ws`, `Authorization: <key>` |
| faster-whisper (baseline) | `faster-whisper-small-int8-streaming` | small/CPU/INT8 (approved baseline settings) | local, windowed batch re-inference |

Model identifiers were checked against current vendor docs (`developers.deepgram.com/reference/streaming`,
`assemblyai.com/docs/streaming`) at implementation time — **re-verify before a real
run**, since hosted vendors change model names/defaults over time.

Both hosted adapters refuse to run without `approved_for_external_upload=true`
(`ExternalUploadNotApproved`, same gate as the batch `hosted` placeholder) *and* an API
key (env var or `api_key=` option) — missing either raises before any socket opens, so
"not approved" and "no credentials" are never silently skipped as success.

## Replay harness (`transcription/streaming_benchmark.py`)

`replay_streaming_candidate(candidate, clip, factory)` opens one candidate, then feeds
the clip's WAV audio in `chunk_ms` pieces paced to real time (`time.sleep` to the
chunk's scheduled offset), recording for every chunk the scheduled vs. actual send
time (transport backlog) and, for every event, the monotonic arrival time. After the
last chunk it waits (`--finalize-timeout`) for trailing finals, then closes.

Measured per candidate × clip:

- `first_partial_delay_s` / `first_final_delay_s` — from VAD-detected speech onset
  (`audio/vad.detect_speech_intervals`) to the first partial/final event.
- `finalization_delay_s` — from VAD-detected speech end to the last final event.
- `corpus_wer`, `substitutions`/`deletions`/`insertions` — when a reference transcript
  is paired by file stem (same convention as `stt-eval`).
- `technical_term_recall`, `missing_technical_terms` — when a `clip_id -> [terms]` JSON
  map is passed; scored separately from general WER on purpose.
- `duplicate_trigram_count` — repeated 3-grams across finalized text (a provider
  re-emitting overlapping words across turns instead of deduplicating).
- `timestamp_coverage`, `out_of_order_words` — word-timestamp presence and monotonicity.
- `max_backlog_s`, `delayed_chunk_count` — real-time transport backlog.
- `error_count`, `failures` — error events, `open()`/`send_chunk()`/`close()` exceptions.
- `peak_process_rss_mb`, `api_audio_seconds_billed` (hosted only, proxy for billable
  usage) — resource/API usage.

### Transport vs. inference vs. finalization delay

- **Local baseline (faster-whisper):** each `final` event's `raw["inference_seconds"]`
  is the batch-decode wall time for that window, measured directly — fully separable
  from windowing/buffering delay.
- **Hosted candidates:** only round-trip "chunk sent → event received" is measurable
  client-side. Network transport time and server-side inference time are **not**
  separable without provider-side logs; reports say this explicitly rather than
  guessing at a split. Per-chunk send timestamps are preserved in the harness's
  internal timeline (not currently exported in the summary JSON) if someone later
  correlates them against vendor-side logs.

### Running it

```bash
pip install -e ".[stt-streaming]"             # websockets, for hosted candidates
export DEEPGRAM_API_KEY=...                   # if testing Deepgram
export ASSEMBLYAI_API_KEY=...                  # if testing AssemblyAI
interview-integrity stt-stream-list
interview-integrity stt-stream-benchmark \
  --candidates config/stt_streaming_candidates.example.json \
  --audio-dir data/authorized_recordings/wav \
  --reference-dir data/authorized_recordings/reference \
  --allow-external-upload \
  --report stt_stream_report.json
```

Without `--allow-external-upload`, hosted candidates are reported `skipped`, not
silently omitted. Without credentials or the `faster-whisper` package, a candidate is
reported `unavailable` with the exact missing dependency/key — never a fabricated
result.

## Testing done here

`tests/test_stt_streaming.py` (15 tests, all passing):

- Deepgram/AssemblyAI adapters: approval + API-key gating, WebSocket message parsing
  (partial vs. final, word timestamps, ms→s conversion) against a fake
  `websockets.sync.client` module — **no socket opened**.
- faster-whisper streaming adapter: windowed inference, final-only emission, suffix
  dedup across windows, against a fake `faster_whisper` module — **no model loaded**.
- Replay harness: latency/WER/duplicate/technical-term/backlog/failure computation
  against a deterministic fake `StreamingTranscriber`, using synthetic tone WAVs
  (`tests/conftest.write_tone_wav`) — **no real audio, no network**.
- Full existing suite (`pytest -q`): 296 passed, no regressions.
- CLI smoke test: `stt-stream-list` and `stt-stream-benchmark` (against a synthetic
  clip, `faster-whisper` package absent) both run end-to-end and report the honest
  `unavailable` status rather than crashing or faking a result.

## Blocker: no comparative results yet

Per project rule (no audio upload / no paid API calls without the coordinator
confirming authorized recordings and spending scope): **this harness has not been run
against Deepgram or AssemblyAI, and has not been run against real interview audio.**
`data/authorized_recordings/` is empty (only `.gitkeep`) and no `DEEPGRAM_API_KEY` /
`ASSEMBLYAI_API_KEY` exist in this environment.

To get real numbers, the coordinator needs to provide/confirm:

1. One or more authorized recordings (consented, as mono 16 kHz WAV or extractable via
   the existing `audio.extract` pipeline), ideally with a reference transcript and a
   short technical-term list relevant to the interview domain.
2. Deepgram and/or AssemblyAI API keys, and confirmation of spending scope (both bill
   per audio minute; `--allow-external-upload` plus a key starts billing immediately).
3. Re-verification of the exact model identifiers/pricing at run time, since hosted
   vendors change these (this doc's table reflects what was current when written).

No recommendation is made — and none should be inferred from this document — until
that comparative run happens on real, authorized audio.
