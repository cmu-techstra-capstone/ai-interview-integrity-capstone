import assert from "node:assert/strict";
import { test } from "node:test";
import type { TimelineItem } from "../live/liveSessions";
import { parseOffset, videoSummaryOf } from "./video";

const followup = (q: string, status: string, start: number, extra: Record<string, unknown> = {}): TimelineItem => ({
  source: "video_import",
  kind: "video_followup",
  start_seconds: start,
  end_seconds: start + 20,
  aligned: false,
  data: {
    import_key: "video:rec-1",
    question_id: q,
    status,
    payload: {
      question_text: `Question ${q}`,
      conditions: [
        { name: "delayed_start", status: "met", required: true, explanation: "Answer started 3.1 s after the question." },
        { name: "read_like_delivery", status: "unmeasurable", required: false, explanation: "Not provided." },
      ],
      reviewer_brief_status: "not_requested",
      ...extra,
    },
  },
});

const event: TimelineItem = {
  source: "video_import", kind: "video_event", start_seconds: 40, end_seconds: 42, aligned: false,
  data: { import_key: "video:rec-1", status: "relative_gaze_change", payload: { recording_id: "rec-1" } },
};
const live: TimelineItem = { source: "live", kind: "transcript", start_seconds: 1, end_seconds: 2, aligned: true, data: {} };

test("no video items gives null, so the page shows only the import control", () => {
  assert.equal(videoSummaryOf([live]), null);
  assert.equal(videoSummaryOf(undefined), null);
});

test("summarises follow-up findings in time order and counts events separately", () => {
  const s = videoSummaryOf([live, followup("q2", "no_pattern", 60), event, followup("q1", "suggest_followup", 10)])!;
  assert.deepEqual(s.findings.map((f) => f.questionId), ["q1", "q2"]);
  assert.deepEqual(s.counts, { suggest_followup: 1, no_pattern: 1, insufficient_evidence: 0 });
  assert.equal(s.events, 1);
  assert.deepEqual(s.recordings, ["rec-1"]);
  assert.equal(s.unaligned, true);
  assert.equal(s.findings[0].statusLabel, "Suggest follow-up");
  assert.equal(s.findings[0].conditions[0].label, "Delayed start");
  assert.equal(s.findings[0].conditions[1].required, false);
});

test("unknown statuses are dropped, never mapped to a label", () => {
  const s = videoSummaryOf([followup("q1", "cheating", 0), followup("q2", "insufficient_evidence", 5)])!;
  assert.deepEqual(s.findings.map((f) => f.status), ["insufficient_evidence"]);
});

test("only accepted reviewer briefs are shown", () => {
  const brief = { summary: "Started late, looked down.", suggested_followup_questions: ["What would you check first?"] };
  const accepted = videoSummaryOf([followup("q1", "suggest_followup", 0, { reviewer_brief_status: "accepted", reviewer_brief: brief })])!;
  assert.deepEqual(accepted.findings[0].brief, { summary: brief.summary, questions: brief.suggested_followup_questions });
  const rejected = videoSummaryOf([followup("q1", "suggest_followup", 0, { reviewer_brief_status: "rejected", reviewer_brief: brief })])!;
  assert.equal(rejected.findings[0].brief, null);
});

test("offset parsing: empty is unknown, numbers pass, text is refused", () => {
  assert.equal(parseOffset("  "), null);
  assert.equal(parseOffset("-12.5"), -12.5);
  assert.throws(() => parseOffset("abc"));
});
