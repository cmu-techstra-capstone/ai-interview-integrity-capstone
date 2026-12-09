import type { LiveSignalScore } from "../types/liveApi";

export const SCORE_MAX = 9;

export type GaugeViewModel = {
  /** Needle position 0..9; 0 while waiting. */
  needle: number;
  scoreText: string;
  bandLabel: string;
  tone: "waiting" | "low" | "second_look" | "high";
  reasons: string[];
  waitingText: string | null;
  history: Array<{ index: number; score: number | null }>;
  note: string;
};

const BAND_LABEL = { low: "Low", second_look: "Worth a second look", high: "High" } as const;

const WAITING_TEXT: Record<string, string> = {
  building_baseline: "Learning usual delivery from substantive answers",
  answer_in_progress: "Candidate is still answering",
  no_measurable_signals: "Not enough speech to measure",
};

export const DEFAULT_NOTE =
  "Delivery compared with this candidate's own answers. Tuned on simulated data. Not a probability of AI use. " +
  "A high score means ask a follow-up, never reject.";

function waitingText(signal: LiveSignalScore | undefined): string {
  const last = signal?.answers?.[signal.answers.length - 1];
  if (!last) return "Waiting for the first answer";
  if (last.reason === "building_baseline") {
    const have = signal!.answers.filter((a) => a.status === "scored" || a.reason === "building_baseline").length;
    return `${WAITING_TEXT.building_baseline} (${Math.min(have, 4)}/4 answers)`;
  }
  return WAITING_TEXT[last.reason ?? ""] ?? "Waiting";
}

/** 180.1 -> "180", 1.613 -> "1.6": enough precision to read at a glance. */
function fmt(n: number): string {
  return Math.abs(n) >= 10 ? String(Math.round(n)) : String(Math.round(n * 10) / 10);
}

export function describeGauge(signal: LiveSignalScore | undefined | null): GaugeViewModel {
  const history = (signal?.answers ?? []).map((a) => ({
    index: a.answer_index,
    score: a.status === "scored" && typeof a.score === "number" ? a.score : null,
  }));
  const note = signal?.note
    ? `${signal.note} Tuned on simulated data. A high score means ask a follow-up, never reject.`
    : DEFAULT_NOTE;
  const cur = signal?.current;
  // Only a "scored" result with a real number may move the needle; nothing defaults to a score.
  if (!signal || signal.status !== "scored" || !cur || typeof cur.score !== "number" || !cur.band) {
    return {
      needle: 0, scoreText: "–", bandLabel: "Waiting", tone: "waiting", reasons: [],
      waitingText: waitingText(signal ?? undefined), history, note,
    };
  }
  const score = Math.max(0, Math.min(SCORE_MAX, Math.round(cur.score)));
  const reasons = (cur.contributions ?? [])
    .filter((c) => c.points > 0)
    .slice(0, 3)
    .map((c) => `${c.label} (${fmt(c.value)} vs usual ${fmt(c.self_median)})`);
  return {
    needle: score, scoreText: String(score), bandLabel: BAND_LABEL[cur.band], tone: cur.band,
    reasons: reasons.length ? reasons : ["Delivery close to this candidate's usual"],
    waitingText: null, history, note,
  };
}

/** Point on the gauge arc for a value 0..9 (left = 0, top = 4.5, right = 9). */
export function arcPoint(value: number, cx: number, cy: number, r: number): [number, number] {
  const theta = Math.PI * (1 - Math.max(0, Math.min(SCORE_MAX, value)) / SCORE_MAX);
  return [cx + r * Math.cos(theta), cy - r * Math.sin(theta)];
}
