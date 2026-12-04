import assert from "node:assert/strict";
import { describe, it } from "node:test";
import {
  createLiveApi,
  describeResult,
  groupByModality,
  LiveApiError,
  sessionNotice,
  timelineRows,
  type LiveResult,
  type Timeline,
} from "./liveSessions";

const result: LiveResult = {
  modality: "audio",
  target: "reading_vs_spontaneous_delivery",
  status: "available",
  label: "fixture-label-audio",
  evidence: "FIXTURE OUTPUT",
  model_id: "fixture-audio",
  model_version: "fixture-0",
  window_start_seconds: 0,
  window_end_seconds: 8,
  is_fixture: true,
  raw_score: null,
  stale: false,
};
const res = (body: unknown, status = 200) =>
  new Response(JSON.stringify(body), { status, headers: { "Content-Type": "application/json" } });

describe("describeResult", () => {
  it("shows target, status, evidence, model version and covered window", () => {
    const v = describeResult(result);
    assert.equal(v.target, "Reading vs spontaneous delivery");
    assert.equal(v.model, "fixture-audio · fixture-0");
    assert.match(v.window, /0\.0s–8\.0s/);
    assert.match(v.fixtureText ?? "", /FIXTURE/);
  });

  it("never turns missing/insufficient/failed into a score or label", () => {
    for (const status of ["no_result", "insufficient_evidence", "model_unavailable", "failed"]) {
      const v = describeResult({ ...result, status, raw_score: 0, label: "low risk", is_fixture: false });
      assert.equal(v.rawScore, null);
      assert.equal(v.label, null);
      assert.match(v.scoreNote, /Not scored/);
    }
  });

  it("distinguishes stale from current", () => {
    assert.equal(describeResult(result).staleText, null);
    assert.match(describeResult({ ...result, stale: true }).staleText ?? "", /Stale/);
  });
});

describe("groupByModality", () => {
  it("keeps audio and text apart, audio first", () => {
    const g = groupByModality([{ ...result, modality: "text", target: "t" }, result]);
    assert.deepEqual(g.map((x) => x.modality), ["audio", "text"]);
  });
});

describe("timelineRows", () => {
  const t: Timeline = {
    session_id: "s",
    status: "stopped",
    current_results: [],
    retention: { audio: "transient", transcripts_and_results: "kept_until_deleted", retention_days: null, note: "n" },
    items: [
      { source: "live", kind: "transcript", start_seconds: 1, end_seconds: 2, aligned: true, data: { text: "hello" } },
      { source: "video_import", kind: "video_followup", start_seconds: 2, end_seconds: 9, aligned: false,
        data: { question_id: "q1", status: "suggest_followup" } },
    ],
  };
  it("labels video findings as a separate, unaligned source", () => {
    const rows = timelineRows(t);
    assert.equal(rows[0].sourceLabel, "Live");
    assert.equal(rows[0].summary, "hello");
    assert.equal(rows[1].sourceLabel, "Video import");
    assert.equal(rows[1].unaligned, true);
    assert.equal(rows[1].summary, "q1: Suggest followup");
  });
});

describe("sessionNotice", () => {
  it("explains interruptions and says capture was not resumed", () => {
    assert.match(sessionNotice({ status: "interrupted", interrupted_reason: "backend_restarted" }) ?? "", /not resumed/);
    assert.equal(sessionNotice({ status: "stopped", interrupted_reason: null }), null);
  });
});

describe("createLiveApi", () => {
  it("reads the same endpoints the Meet panel uses", async () => {
    const calls: string[] = [];
    const api = createLiveApi("http://127.0.0.1:8765/", async (url, init) => {
      calls.push(`${init?.method ?? "GET"} ${url}`);
      return res({ ok: true, live: { session_id: "abc" }, timeline: { session_id: "abc" }, sessions: [], retention: {} });
    });
    await api.get("abc");
    await api.timeline("abc");
    await api.list();
    await api.remove("abc");
    assert.deepEqual(calls, [
      "GET http://127.0.0.1:8765/v1/live/sessions/abc",
      "GET http://127.0.0.1:8765/v1/live/sessions/abc/timeline",
      "GET http://127.0.0.1:8765/v1/live/sessions",
      "DELETE http://127.0.0.1:8765/v1/live/sessions/abc",
    ]);
  });

  it("posts imported video analysis to the same session without touching other endpoints", async () => {
    let seen: { url: string; body: string } | null = null;
    const api = createLiveApi("http://127.0.0.1:8765", async (url, init) => {
      seen = { url, body: String(init?.body) };
      return res({ ok: true, import: { imported: 2, recording_id: "r", aligned: true } });
    });
    const out = await api.importVideo("abc", { schema: "followup_pattern.v1" }, 1.5);
    assert.equal(out.imported, 2);
    assert.equal(seen!.url, "http://127.0.0.1:8765/v1/live/sessions/abc/video-findings");
    assert.deepEqual(JSON.parse(seen!.body), { analysis: { schema: "followup_pattern.v1" }, offset_seconds: 1.5 });
  });

  it("surfaces backend errors and unreachable backend", async () => {
    const refused = createLiveApi("http://127.0.0.1:8765", async () =>
      res({ ok: false, error: { code: "session_active", message: "Stop the live session before deleting it" } }, 409),
    );
    await assert.rejects(refused.remove("abc"), (e: LiveApiError) => e.code === "session_active");
    const down = createLiveApi("http://127.0.0.1:8765", async () => {
      throw new Error("down");
    });
    await assert.rejects(down.get("abc"), (e: LiveApiError) => e.code === "backend_unavailable");
  });
});
