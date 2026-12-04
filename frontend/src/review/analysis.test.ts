import assert from "node:assert/strict";
import { test } from "node:test";
import { baselineOf, bandOf, describeContribution, fmtClock, fmtDuration, insightsFor, median, peakOf } from "./analysis";
import type { Answer, ReviewSession } from "./types";

const ans = (i: number, wpm: number, pauses: number, complete = true): Answer => ({
  index: i, start_seconds: i * 20, end_seconds: i * 20 + 15, word_count: 30, text: `answer ${i}`,
  gap_before_seconds: null, complete,
  measurements: {
    word_count: 30, duration_seconds: 15, words_per_minute: wpm, long_pause_count: 0,
    long_pauses_per_100_words: pauses, max_pause_seconds: null, filler_word_count: 0,
    filler_rate_per_100_words: 0, self_comparison: { status: "compared", baseline_answers: 3 },
  },
});

function session(): ReviewSession {
  return {
    session_id: "s1", origin: "live", status: "stopped", created_at: 0, stopped_at: 120, interrupted_reason: null,
    capture_resumable: false, stt_status: "ready", session_audio_seconds: 126, transcript_segments: [], results: [],
    findings_count: 0, retention: { audio: "", transcripts_and_results: "", retention_days: null, note: "" },
    answers: [ans(0, 99, 3.2), ans(1, 117, 6.9), ans(2, 125, 0), ans(3, 128, 0), ans(4, 180, 0)],
    signal_score: {
      status: "scored", calibrated: false, current: null, followup: null, note: "",
      answers: [
        { answer_index: 0, start_seconds: 0, end_seconds: 15, status: "waiting", reason: "building_baseline" },
        { answer_index: 1, start_seconds: 20, end_seconds: 35, status: "scored", score: 1, band: "low", contributions: [] },
        { answer_index: 2, start_seconds: 40, end_seconds: 55, status: "scored", score: 2, band: "low", contributions: [] },
        { answer_index: 3, start_seconds: 60, end_seconds: 75, status: "scored", score: 4, band: "second_look",
          contributions: [{ signal: "long_pauses_per_100_words", label: "", weight: 0.35, value: 0, self_median: 3.2, strength: 1, points: 3.15 }] },
        { answer_index: 4, start_seconds: 80, end_seconds: 95, status: "scored", score: 9, band: "high",
          contributions: [
            { signal: "words_per_minute", label: "", weight: 0.45, value: 180, self_median: 121, strength: 1, points: 4.05 },
            { signal: "long_pauses_per_100_words", label: "", weight: 0.35, value: 0, self_median: 1.6, strength: 1, points: 3.15 },
          ] },
      ],
    },
  };
}

test("median and bands", () => {
  assert.equal(median([3, 1, 2]), 2);
  assert.equal(median([1, 2, 3, 4]), 2.5);
  assert.equal(median([]), null);
  assert.deepEqual([0, 3, 4, 5, 6, 9].map(bandOf), ["low", "low", "second_look", "second_look", "high", "high"]);
});

test("formatting", () => {
  assert.equal(fmtClock(83), "01:23");
  assert.equal(fmtDuration(126), "2m 6s");
  assert.equal(fmtDuration(42), "42s");
});

test("baseline uses complete answers only", () => {
  const b = baselineOf([ans(0, 100, 2), ans(1, 120, 4), ans(2, 300, 0, false)]);
  assert.equal(b.wpm, 110);
  assert.equal(b.answers, 2);
});

test("contribution phrasing", () => {
  assert.equal(describeContribution("words_per_minute", 180, 120), "50% faster than usual (180 vs 120 words/min)");
  assert.equal(describeContribution("long_pauses_per_100_words", 0, 3), "no long pauses");
});

test("insights: calm answers grouped, flagged answers explained, highest first", () => {
  const text = insightsFor(session()).map((i) => i.text);
  assert.equal(text[0], "5 answers over 2m 6s.");
  assert.equal(text[1], "Answers 2 and 3 were in line with this candidate's usual delivery.");
  assert.match(text[2], /^Answer 5 scored 9: 49% faster than usual .* and no long pauses\.$/);
  assert.match(text[3], /^Answer 4 scored 4: no long pauses\.$/);
  assert.equal(text[4], "Worth revisiting: answers 4 and 5 with a follow-up question.");
});

test("insights when nothing could be scored", () => {
  const s = session();
  s.signal_score!.answers = s.signal_score!.answers.map((a) => ({ ...a, status: "waiting" as const, score: undefined }));
  assert.match(insightsFor(s)[1].text, /Too few answers/);
  assert.equal(peakOf(s), null);
});

test("peak is the highest score", () => {
  assert.equal(peakOf(session())?.answer_index, 4);
});
