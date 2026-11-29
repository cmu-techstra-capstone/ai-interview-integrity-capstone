import { describe, expect, it } from "vitest";
import type { LiveSessionPayload, LiveTranscriptSegment } from "../types/liveApi";
import { buildDashboardSessionUrl } from "../api/config";
import {
  analysisPendingText,
  describeResult,
  groupResults,
  isPresentable,
  retentionText,
  sessionNotice,
  transcriptSpanFor,
  type LiveResultRow,
} from "./resultView";

const base: LiveResultRow = {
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
    // Contract rule 2: a score is presentable only when a real trained artifact produced it.
    const real = { ...base, raw_score: 0.42, is_fixture: false, used_real_artifact: true };
    const vm = describeResult(real);
    expect(vm.rawScoreText).toBe("0.42");
    expect(vm.presentable).toBe(true);
    expect(vm.scoreNote).toMatch(/Not a cheating probability/);
    expect(describeResult({ ...real, raw_score: null }).rawScoreText).toBeNull();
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

// ---------------------------------------------------------------- contract rule 2
describe("fixture / non-real-artifact results are never presentable predictions", () => {
  const scored = { ...base, raw_score: 0.73, label: "READING" };

  it("fails the presentable gate for a fixture even when it is available and scored", () => {
    const row = { ...scored, is_fixture: true, used_real_artifact: false };
    expect(isPresentable(row)).toBe(false);
    const vm = describeResult(row);
    // The ordinary prediction fields stay empty…
    expect(vm.label).toBeNull();
    expect(vm.rawScoreText).toBeNull();
    // …and the value is only reachable through a block that says it is a stand-in.
    expect(vm.standIn).not.toBeNull();
    expect(vm.standIn?.reason).toMatch(/STAND-IN/);
    expect(vm.standIn?.reason).toMatch(/not a model prediction/i);
    expect(vm.standIn?.scoreText).toBe("0.73");
    expect(vm.fixtureText).toMatch(/FIXTURE/);
    expect(vm.scoreNote).toMatch(/Not a model prediction/);
  });

  it("fails the gate when used_real_artifact is false even though is_fixture is false", () => {
    const row = { ...scored, is_fixture: false, used_real_artifact: false };
    expect(isPresentable(row)).toBe(false);
    const vm = describeResult(row);
    expect(vm.label).toBeNull();
    expect(vm.rawScoreText).toBeNull();
    expect(vm.standIn?.reason).toMatch(/used_real_artifact is false/);
  });

  it("fails the gate when the backend omits used_real_artifact entirely", () => {
    // The `no_result` placeholder and any older producer omit it; absence is never a prediction.
    const row = { ...scored, is_fixture: false };
    expect(isPresentable(row)).toBe(false);
    expect(describeResult(row).rawScoreText).toBeNull();
  });

  it("passes the gate only for an available, non-fixture, real-artifact, scored row", () => {
    const row = { ...scored, is_fixture: false, used_real_artifact: true };
    expect(isPresentable(row)).toBe(true);
    const vm = describeResult(row);
    expect(vm.label).toBe("READING");
    expect(vm.rawScoreText).toBe("0.73");
    expect(vm.standIn).toBeNull();
  });

  it("surfaces score_type without calling it a cheating probability", () => {
    const vm = describeResult({
      ...scored,
      is_fixture: false,
      used_real_artifact: true,
      score_type: "uncalibrated_svm_decision_margin",
    });
    expect(vm.scoreTypeText).toBe("Score type: uncalibrated_svm_decision_margin");
    expect(vm.scoreTypeText).not.toMatch(/cheat/i);
    expect(vm.scoreNote).toMatch(/Not a cheating probability/);
  });
});

// ---------------------------------------------------------------- contract rules 1, 4, 6
describe("abstentions and unrecognised statuses", () => {
  it("renders each abstention with its own status and evidence, and no score", () => {
    const cases: Array<[string, string]> = [
      ["insufficient_evidence", "Insufficient evidence"],
      ["model_unavailable", "Model unavailable"],
      ["failed", "Analysis failed"],
    ];
    for (const [status, label] of cases) {
      const vm = describeResult({
        ...base,
        status,
        label: null,
        raw_score: null,
        is_fixture: false,
        used_real_artifact: false,
        evidence: `why-${status}`,
      });
      expect(vm.statusLabel).toBe(label);
      expect(vm.evidence).toBe(`why-${status}`);
      expect(vm.rawScoreText).toBeNull();
      expect(vm.label).toBeNull();
      expect(vm.standIn).toBeNull(); // only `available` rows can be stand-ins
      expect(vm.presentable).toBe(false);
      expect(vm.unrecognisedStatus).toBe(false);
    }
    expect(describeResult({ ...base, status: "failed" }).tone).toBe("error");
    expect(describeResult({ ...base, status: "model_unavailable" }).tone).toBe("warn");
    expect(describeResult({ ...base, status: "insufficient_evidence" }).tone).toBe("muted");
  });

  it("renders an unrecognised status as unavailable, never as clean", () => {
    const vm = describeResult({
      ...base,
      status: "totally_new_status",
      label: "looks fine",
      raw_score: 0.1,
      used_real_artifact: true,
      is_fixture: false,
    });
    expect(vm.unrecognisedStatus).toBe(true);
    expect(vm.statusLabel).toMatch(/Unavailable \(unrecognised status/);
    expect(vm.tone).not.toBe("ok");
    expect(vm.presentable).toBe(false);
    expect(vm.label).toBeNull();
    expect(vm.rawScoreText).toBeNull();
  });

  it("reports an absent result as not analysed rather than a negative result", () => {
    const vm = describeResult({
      ...base,
      status: "no_result",
      label: null,
      raw_score: null,
      input_revision: null,
      is_fixture: false,
      evidence: "No input has been analysed for this target yet.",
    });
    expect(vm.statusLabel).toBe("No result yet");
    expect(vm.evidence).toMatch(/No input has been analysed/);
    expect(vm.rawScoreText).toBeNull();
    expect(vm.revisionText).toBe("Input revision: not reported");
  });
});

// ---------------------------------------------------------------- contract rule 5
describe("staleness marking", () => {
  it("marks a stale result and keeps it visible with its revision", () => {
    const vm = describeResult({ ...base, stale: true, input_revision: 3 });
    expect(vm.stale).toBe(true);
    expect(vm.staleText).toMatch(/Stale/);
    expect(vm.revisionText).toBe("Input revision: 3");
    expect(vm.staleReasonText).toMatch(/revision 3/);
    // Still rendered, not hidden: the evidence survives.
    expect(vm.evidence).toBe(base.evidence);
  });

  it("does not claim a reason when no revision was reported", () => {
    const vm = describeResult({ ...base, stale: true, input_revision: null });
    expect(vm.staleReasonText).toBeNull();
  });
});

// ---------------------------------------------------------------- window alignment
describe("result window ↔ transcript span alignment", () => {
  const seg = (
    id: string,
    start: number,
    end: number,
    text: string,
    is_final = true,
  ): LiveTranscriptSegment => ({ id, start_seconds: start, end_seconds: end, text, is_final });

  const segments = [
    seg("s1", 0, 4, "first answer part"),
    seg("s2", 4.5, 9, "second answer part"),
    seg("s3", 20, 25, "much later"),
    seg("s4", 5, 6, "interim words", false),
  ];

  it("ties a result to the final segments its window overlaps on the same timeline", () => {
    const span = transcriptSpanFor({ window_start_seconds: 3, window_end_seconds: 9 }, segments);
    expect(span.aligned).toBe(true);
    expect(span.segmentCount).toBe(2);
    expect(span.firstSegmentSeconds).toBe(0);
    expect(span.lastSegmentSeconds).toBe(9);
    expect(span.text).toBe("first answer part second answer part");
    expect(span.note).toMatch(/Covers 2 final transcript segments/);
    // Interim partials are excluded: results are computed from final text.
    expect(span.text).not.toMatch(/interim/);
  });

  it("says so instead of guessing when the window overlaps nothing", () => {
    const span = transcriptSpanFor({ window_start_seconds: 11, window_end_seconds: 12 }, segments);
    expect(span.aligned).toBe(false);
    expect(span.segmentCount).toBe(0);
    expect(span.text).toBe("");
    expect(span.note).toMatch(/does not overlap any stored final transcript segment/);
  });

  it("says so instead of guessing when no window was reported", () => {
    const span = transcriptSpanFor(
      { window_start_seconds: null, window_end_seconds: null },
      segments,
    );
    expect(span.aligned).toBe(false);
    expect(span.note).toMatch(/cannot be tied to a transcript span/);
  });

  it("attaches the span to the view model when segments are supplied", () => {
    const vm = describeResult({ ...base, window_start_seconds: 0, window_end_seconds: 4 }, segments);
    expect(vm.transcriptSpan?.aligned).toBe(true);
    expect(vm.transcriptSpan?.text).toBe("first answer part");
    expect(describeResult(base).transcriptSpan).toBeNull();
    expect(groupResults([base], segments)[0].items[0].transcriptSpan?.aligned).toBe(true);
  });
});

// ---------------------------------------------------------------- responsiveness
describe("pending / loading reporting", () => {
  const live = (over: Partial<LiveSessionPayload> = {}) =>
    ({ session_id: "s", status: "active", transcript_segments: [], ...over }) as LiveSessionPayload;

  it("reports a first load, a refresh and a pending backend analysis distinctly", () => {
    expect(analysisPendingText(null, true)).toMatch(/Loading the stored session/);
    expect(analysisPendingText(live(), true)).toMatch(/Refreshing/);
    expect(analysisPendingText(live({ analysis: { refreshing: true } }), false)).toMatch(
      /Background analysis is running/,
    );
    expect(analysisPendingText(live(), false)).toBeNull();
    expect(analysisPendingText(null, false)).toBeNull();
  });
});
