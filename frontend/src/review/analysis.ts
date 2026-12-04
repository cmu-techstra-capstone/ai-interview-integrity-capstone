/**
 * Plain-language analysis of one stored session, built only from the measurements the
 * backend already computed. No model, no external service, no verdict: it says which
 * answers differed from the candidate's own usual delivery and by how much.
 */

import type { Answer, AnswerSignal, Band, ReviewSession } from "./types";

export const FOLLOWUP_MIN_SCORE = 3;
/** Contributions weaker than this (e.g. "2% faster") are noise and are not listed as reasons. */
export const MIN_REASON_STRENGTH = 0.25;

export function bandOf(score: number): Band {
  return score <= 3 ? "low" : score <= 5 ? "second_look" : "high";
}

export const BAND_LABEL: Record<Band, string> = {
  low: "Low",
  second_look: "Second look",
  high: "High",
};

export function median(xs: number[]): number | null {
  const v = xs.filter((x) => Number.isFinite(x)).sort((a, b) => a - b);
  if (!v.length) return null;
  const m = Math.floor(v.length / 2);
  return v.length % 2 ? v[m] : (v[m - 1] + v[m]) / 2;
}

export interface Baseline {
  wpm: number | null;
  pausesPer100: number | null;
  fillersPer100: number | null;
  answers: number;
}

/** The candidate's usual delivery: medians over complete answers. */
export function baselineOf(answers: Answer[]): Baseline {
  const done = answers.filter((a) => a.complete);
  const pick = (f: (a: Answer) => number | null) =>
    median(done.map(f).filter((x): x is number => x !== null));
  return {
    wpm: pick((a) => a.measurements.words_per_minute),
    pausesPer100: pick((a) => a.measurements.long_pauses_per_100_words),
    fillersPer100: pick((a) => a.measurements.filler_rate_per_100_words),
    answers: done.length,
  };
}

export function fmtClock(seconds: number): string {
  const s = Math.max(0, Math.round(seconds));
  return `${String(Math.floor(s / 60)).padStart(2, "0")}:${String(s % 60).padStart(2, "0")}`;
}

export function fmtDuration(seconds: number): string {
  const s = Math.max(0, Math.round(seconds));
  if (s < 60) return `${s}s`;
  const m = Math.floor(s / 60);
  return s % 60 ? `${m}m ${s % 60}s` : `${m}m`;
}

export function fmtDate(epochSeconds: number): string {
  return new Date(epochSeconds * 1000).toLocaleString(undefined, {
    month: "short",
    day: "numeric",
    hour: "numeric",
    minute: "2-digit",
  });
}

export function fmtNumber(n: number | null | undefined): string {
  if (n === null || n === undefined || !Number.isFinite(n)) return "–";
  return Math.abs(n) >= 10 ? String(Math.round(n)) : String(Math.round(n * 10) / 10);
}

/** "49% faster than usual", "no long pauses (usual 3.2)" ... for one contribution. */
export function describeContribution(signal: string, value: number, usual: number): string {
  const pct = usual > 0 ? Math.round((Math.abs(value - usual) / usual) * 100) : null;
  switch (signal) {
    case "words_per_minute":
      return pct === null
        ? `spoke at ${fmtNumber(value)} words/min`
        : `${pct}% ${value >= usual ? "faster" : "slower"} than usual (${fmtNumber(value)} vs ${fmtNumber(usual)} words/min)`;
    case "long_pauses_per_100_words":
      return value === 0
        ? "no long pauses"
        : `${pct}% fewer long pauses than usual`;
    case "filler_rate_per_100_words":
      return value === 0 ? "no filler words" : `${pct}% fewer filler words than usual`;
    default:
      return signal.replace(/_/g, " ");
  }
}

function joinPhrases(parts: string[]): string {
  if (parts.length <= 1) return parts.join("");
  return `${parts.slice(0, -1).join(", ")} and ${parts[parts.length - 1]}`;
}

function listAnswers(indices: number[]): string {
  const n = indices.map((i) => i + 1);
  if (n.length === 1) return `Answer ${n[0]}`;
  const contiguous = n.every((x, i) => i === 0 || x === n[i - 1] + 1);
  return contiguous && n.length > 2 ? `Answers ${n[0]}–${n[n.length - 1]}` : `Answers ${joinPhrases(n.map(String))}`;
}

export interface Insight {
  tone: "neutral" | "calm" | "flag";
  text: string;
  answerIndex?: number;
}

/** Short, ordered observations a reviewer can read in ten seconds. */
export function insightsFor(session: ReviewSession): Insight[] {
  const answers = session.answers ?? [];
  const signals = session.signal_score?.answers ?? [];
  const out: Insight[] = [];
  const duration = session.session_audio_seconds ?? 0;

  if (!answers.length) {
    return [{ tone: "neutral", text: "No answers were detected in this session." }];
  }
  out.push({
    tone: "neutral",
    text: `${answers.length} answer${answers.length === 1 ? "" : "s"} over ${fmtDuration(duration)}.`,
  });

  const scored = signals.filter((s): s is AnswerSignal & { score: number } => s.status === "scored" && typeof s.score === "number");
  if (!scored.length) {
    out.push({
      tone: "neutral",
      text: "Too few answers to compare against this candidate's usual delivery (4 are needed).",
    });
    return out;
  }

  const calm = scored.filter((s) => s.score < FOLLOWUP_MIN_SCORE).map((s) => s.answer_index);
  if (calm.length) {
    out.push({
      tone: "calm",
      text: `${listAnswers(calm)} ${calm.length === 1 ? "was" : "were"} in line with this candidate's usual delivery.`,
    });
  }

  const flagged = scored.filter((s) => s.score >= FOLLOWUP_MIN_SCORE).sort((a, b) => b.score - a.score);
  for (const s of flagged) {
    const reasons = (s.contributions ?? [])
      .filter((c) => c.strength >= MIN_REASON_STRENGTH)
      .map((c) => describeContribution(c.signal, c.value, c.self_median));
    out.push({
      tone: "flag",
      answerIndex: s.answer_index,
      text: `Answer ${s.answer_index + 1} scored ${s.score}${reasons.length ? `: ${joinPhrases(reasons)}` : ""}.`,
    });
  }

  out.push(
    flagged.length
      ? {
          tone: "flag",
          text: `Worth revisiting: ${listAnswers(flagged.map((s) => s.answer_index).sort((a, b) => a - b)).toLowerCase()} with a follow-up question.`,
        }
      : { tone: "calm", text: "No answer stood out from this candidate's usual delivery." },
  );
  return out;
}

/** Highest-scoring answer, if any was scored. */
export function peakOf(session: ReviewSession): AnswerSignal | null {
  const scored = (session.signal_score?.answers ?? []).filter((s) => s.status === "scored" && typeof s.score === "number");
  if (!scored.length) return null;
  return scored.reduce((a, b) => ((b.score ?? 0) > (a.score ?? 0) ? b : a));
}

/** Transcript segments that overlap an answer window. */
export function segmentsIn<T extends { start_seconds: number; end_seconds: number }>(
  segments: T[],
  start: number,
  end: number,
): T[] {
  return segments.filter((s) => s.end_seconds > start - 0.05 && s.start_seconds < end + 0.05);
}
