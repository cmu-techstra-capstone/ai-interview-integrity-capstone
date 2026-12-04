import type { LiveSession, LiveSessionSummary } from "../live/liveSessions";

export type Band = "low" | "second_look" | "high";

export interface Contribution {
  signal: string;
  label: string;
  weight: number;
  value: number;
  self_median: number;
  strength: number;
  points: number;
}

export interface Followup {
  answer_index: number;
  reason: string;
  questions: string[];
  source: string;
}

export interface AnswerSignal {
  answer_index: number;
  start_seconds: number;
  end_seconds: number;
  status: "scored" | "waiting";
  reason?: string;
  baseline_answers?: number;
  score?: number;
  band?: Band;
  contributions?: Contribution[];
  followup?: Followup | null;
}

export interface FeatureComparison {
  value: number | null;
  self_median: number | null;
  difference: number | null;
}

export interface Measurements {
  word_count: number;
  duration_seconds: number;
  words_per_minute: number | null;
  long_pause_count: number;
  long_pauses_per_100_words: number | null;
  max_pause_seconds: number | null;
  filler_word_count: number;
  filler_rate_per_100_words: number | null;
  self_comparison: {
    status: string;
    baseline_answers: number;
    features?: Record<string, FeatureComparison>;
  };
}

export interface Answer {
  index: number;
  start_seconds: number;
  end_seconds: number;
  word_count: number;
  text: string;
  gap_before_seconds: number | null;
  complete: boolean;
  measurements: Measurements;
}

export interface SignalScore {
  status: string;
  calibrated: false;
  current: AnswerSignal | null;
  followup: Followup | null;
  answers: AnswerSignal[];
  note: string;
}

export interface ReviewSession extends LiveSession {
  answers?: Answer[];
  signal_score?: SignalScore;
}

export interface SessionSignalSummary {
  answers: number;
  scored: number;
  flagged: number;
  max_score: number | null;
  scores: (number | null)[];
}

export interface ReviewSummary extends LiveSessionSummary {
  signal?: SessionSignalSummary;
}
