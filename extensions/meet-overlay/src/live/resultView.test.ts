import { describe, expect, it } from "vitest";
import type { LiveAnalysisResult, LiveSessionPayload } from "../types/liveApi";
import { buildDashboardSessionUrl } from "../api/config";
import { describeResult, groupResults, retentionText, sessionNotice } from "./resultView";

const base: LiveAnalysisResult = {
  modality: "audio",
  target: "reading_vs_spontaneous_delivery",
  status: "available",
  label: "fixture-label-audio",
  evidence: "FIXTURE OUTPUT",
  model_id: "fixture-audio",
  model_version: "fixture-0",
  window_start_seconds: 0,
  window_end_seconds: 8,
  input_revision: 2,
  is_fixture: true,
  raw_score: null,
  stale: false,
};

describe("describeResult", () => {
  it("shows target, status, evidence, model version and covered window", () => {
    const vm = describeResult(base);
    expect(vm.targetLabel).toBe("Reading vs spontaneous delivery");
    expect(vm.statusLabel).toBe("Result available");
    expect(vm.evidence).toBe("FIXTURE OUTPUT");
    expect(vm.modelText).toBe("fixture-audio · fixture-0");
    expect(vm.windowText).toContain("0.0s–8.0s");
    expect(vm.fixtureText).toMatch(/FIXTURE/);
  });

  it("never turns missing/insufficient input into a score or label", () => {
    for (const status of ["no_result", "insufficient_evidence", "model_unavailable", "failed"]) {
      // Even if a buggy payload carried a 0 score/label, a non-available status must not show it.
      const vm = describeResult({ ...base, status, raw_score: 0, label: "low risk", is_fixture: false });
      expect(vm.rawScoreText).toBeNull();
      expect(vm.label).toBeNull();
      expect(vm.scoreNote).toMatch(/Not scored/);
    }
  });

  it("shows a score only for available results that carry one, labelled as not a probability", () => {
    const vm = describeResult({ ...base, raw_score: 0.42, is_fixture: false });
    expect(vm.rawScoreText).toBe("0.42");
    expect(vm.scoreNote).toMatch(/Not a cheating probability/);
    expect(describeResult({ ...base, raw_score: null }).rawScoreText).toBeNull();
  });

  it("marks stale results differently from current ones", () => {
    expect(describeResult(base).staleText).toBeNull();
    const stale = describeResult({ ...base, stale: true });
    expect(stale.stale).toBe(true);
    expect(stale.staleText).toMatch(/Stale/);
    expect(describeResult({ ...base, stale: true, refreshing: true }).staleText).toMatch(/re-analysing/);
  });

  it("handles a no-result placeholder", () => {
    const vm = describeResult({
      ...base, status: "no_result", label: null, model_id: null, model_version: null,
      window_start_seconds: null, window_end_seconds: null, is_fixture: false,
    });
    expect(vm.modelText).toBe("No model has run");
    expect(vm.windowText).toContain("none yet");
  });
});

describe("groupResults", () => {
  it("keeps audio and text separate, audio first, unknown modalities after", () => {
    const groups = groupResults([
      { ...base, modality: "text", target: "t" },
      { ...base, modality: "video", target: "v" },
      base,
    ]);
    expect(groups.map((g) => g.modality)).toEqual(["audio", "text", "video"]);
    expect(groups[0].items).toHaveLength(1);
    expect(groupResults(undefined)).toEqual([]);
  });
});

describe("session notices", () => {
  const live = { session_id: "s", status: "interrupted", interrupted_reason: "backend_restarted" } as LiveSessionPayload;

  it("explains interrupted sessions without resuming capture", () => {
    const n = sessionNotice(live);
    expect(n?.text).toMatch(/interrupted/);
    expect(n?.text).toMatch(/not resumed/);
    expect(sessionNotice({ ...live, status: "active" })).toBeNull();
    expect(sessionNotice(null)).toBeNull();
  });

  it("always states audio is not retained", () => {
    expect(retentionText(null)).toMatch(/never written to disk/);
    expect(
      retentionText({
        ...live,
        retention: {
          audio: "transient",
          transcripts_and_results: "kept_until_deleted",
          retention_days: null,
          note: "Transcripts, evidence and results are stored on this machine until you delete the session.",
        },
      }),
    ).toMatch(/until you delete/);
  });
});

describe("dashboard deep link", () => {
  const cfg = { dashboardBaseUrl: "http://127.0.0.1:5173", allowedHosts: ["127.0.0.1", "localhost"] };

  it("targets exactly one session", () => {
    const id = "3f2b1c9e-8a4d-4c0e-9b1a-1234567890ab";
    expect(buildDashboardSessionUrl(cfg, id)).toBe(`http://127.0.0.1:5173/#/live/${id}`);
  });

  it("rejects odd ids and non-loopback dashboards", () => {
    expect(() => buildDashboardSessionUrl(cfg, "../x")).toThrow();
    expect(() => buildDashboardSessionUrl({ ...cfg, dashboardBaseUrl: "https://evil.example" }, "abcdefgh-1")).toThrow();
  });
});
