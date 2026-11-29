/**
 * Responsiveness and persistence behaviour of the panel's stored-session read.
 *
 * `useStoredSession` is a thin wrapper around this reducer; the extension's vitest setup is
 * DOM-less (`environment: "node"`), so the behaviour that matters is tested here as pure
 * state transitions rather than by rendering the panel.
 */

import { describe, expect, it } from "vitest";
import type { LiveSessionPayload, LiveStoredResult } from "../types/liveApi";
import {
  initialStoredSessionState,
  storedSessionReducer,
  type StoredSessionEvent,
} from "./storedSessionState";
import { describeResult, groupResults, type LiveResultRow } from "./resultView";

const payload = (over: Partial<LiveSessionPayload> = {}): LiveSessionPayload =>
  ({
    session_id: "sess-1",
    status: "active",
    stt_status: "streaming",
    stt_message: null,
    transcript_segments: [],
    ...over,
  }) as LiveSessionPayload;

const run = (events: StoredSessionEvent[]) =>
  events.reduce(storedSessionReducer, initialStoredSessionState);

describe("stored session fetch state", () => {
  it("reports a first load without any payload to show yet", () => {
    const s = run([{ type: "fetch_started" }]);
    expect(s.loading).toBe(true);
    expect(s.stored).toBeNull();
    expect(s.error).toBeNull();
  });

  it("keeps showing the stored session while a slow refresh is in flight", () => {
    const first = payload({ session_audio_seconds: 12 });
    const s = run([
      { type: "fetch_started" },
      { type: "fetch_succeeded", live: first },
      { type: "fetch_started" }, // slow poll; nothing has come back
    ]);
    expect(s.loading).toBe(true);
    // The panel is never blanked or blocked while waiting.
    expect(s.stored).toBe(first);
    expect(s.error).toBeNull();
  });

  it("keeps the last stored payload when a refresh fails, and surfaces the error", () => {
    const first = payload();
    const s = run([
      { type: "fetch_succeeded", live: first },
      { type: "fetch_started" },
      { type: "fetch_failed", code: "backend_unavailable", message: "backend is down" },
    ]);
    expect(s.stored).toBe(first);
    expect(s.error).toBe("backend is down");
    expect(s.loading).toBe(false);
  });

  it("drops a deleted session rather than keeping stale rows on screen", () => {
    const s = run([
      { type: "fetch_succeeded", live: payload() },
      { type: "fetch_failed", code: "session_not_found", message: "gone" },
    ]);
    expect(s.stored).toBeNull();
    expect(s.error).toMatch(/no longer exists/);
  });

  it("discards a response that arrives after the session changed", () => {
    const s = run([{ type: "fetch_started" }, { type: "fetch_abandoned" }]);
    expect(s.loading).toBe(false);
    expect(s.stored).toBeNull();
  });

  it("clears everything when there is no session to read", () => {
    const s = run([{ type: "fetch_succeeded", live: payload() }, { type: "cleared" }]);
    expect(s).toEqual(initialStoredSessionState);
  });
});

describe("a saved session renders the same result state as the live one", () => {
  /** The row as the live payload carries it. */
  const liveRow: LiveResultRow = {
    modality: "audio",
    target: "reading_vs_spontaneous_delivery",
    status: "insufficient_evidence",
    label: null,
    evidence: "Only 3.2s of speech in the window.",
    model_id: "audio_delivery_svm_v1",
    model_version: "v1+sha256:ab12",
    window_start_seconds: 1.5,
    window_end_seconds: 4.7,
    input_revision: 2,
    is_fixture: false,
    used_real_artifact: false,
    score_type: null,
    raw_score: null,
    stale: false,
  };

  /** The same row after persistence, as `LiveStoredResult` describes it. */
  const savedRow: LiveStoredResult & { modality: string; target: string; stale: boolean } = {
    id: 7,
    created_at: 1_700_000_000,
    modality: liveRow.modality,
    target: liveRow.target,
    research_target: liveRow.target,
    status: liveRow.status,
    label: liveRow.label,
    evidence: liveRow.evidence,
    model_id: liveRow.model_id,
    model_version: liveRow.model_version,
    window_start_seconds: liveRow.window_start_seconds,
    window_end_seconds: liveRow.window_end_seconds,
    input_revision: liveRow.input_revision!,
    is_fixture: false,
    used_real_artifact: false,
    score_type: null,
    raw_score: null,
    is_cheating_probability: false,
    stale: false,
  };

  it("produces an identical view model, abstention included", () => {
    const fromLive = describeResult(liveRow);
    const fromSaved = describeResult(savedRow as unknown as LiveResultRow);
    expect(fromSaved).toEqual(fromLive);
    expect(fromSaved.statusLabel).toBe("Insufficient evidence");
    expect(fromSaved.rawScoreText).toBeNull();
    expect(fromSaved.label).toBeNull();
    expect(fromSaved.evidence).toBe(liveRow.evidence);
  });

  it("groups a saved session's rows the same way as a live one", () => {
    const live = groupResults([liveRow]);
    const saved = groupResults([savedRow as unknown as LiveResultRow]);
    expect(saved).toEqual(live);
  });

  it("keeps a persisted fixture marked as a stand-in after the round trip", () => {
    const vm = describeResult({
      ...(savedRow as unknown as LiveResultRow),
      status: "available",
      label: "READING",
      raw_score: 0.5,
      is_fixture: true,
      used_real_artifact: false,
    });
    expect(vm.presentable).toBe(false);
    expect(vm.standIn?.scoreText).toBe("0.5");
    expect(vm.fixtureText).toMatch(/FIXTURE/);
  });
});
