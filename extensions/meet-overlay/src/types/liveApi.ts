/** Live FastAPI response shapes (localhost only). */

export type LiveTranscriptSegment = {
  id: string;
  text: string;
  start_seconds: number;
  end_seconds: number;
  is_final: boolean;
  speaker?: string;
  words?: Array<{ text: string; start: number; end: number }>;
};

/** Legacy per-modality shape; new UI reads `results` instead. */
/**
 * live_model_result.v1 — see docs/contracts/live-model-result.v1.md.
 * Owned by the integrator. Do not add or rename fields here without that contract
 * changing first; tests/test_live_result_contract.py pins this type against it.
 */
export type LiveResultStatus =
  | "available"
  | "insufficient_evidence"
  | "model_unavailable"
  | "failed";

export type LiveResearchResult = {
  model_id: string | null;
  /** Identifies the ARTIFACT, e.g. "v1+sha256:ab12…". Null when none is loaded. */
  model_version: string | null;
  research_target: string;
  /** Open enum: an unrecognised value must render as unavailable, never as clean. */
  status: LiveResultStatus | string;
  /** Non-null only when status === "available". */
  label: string | null;
  evidence: string;
  /** Non-null only when status === "available". Never a probability of cheating. */
  raw_score: number | null;
  score_type: string | null;
  /** A clearly-labelled stand-in. Must never be rendered as a model prediction. */
  is_fixture: boolean;
  /** True only when a real trained artifact produced the score. */
  used_real_artifact: boolean;
  is_cheating_probability: boolean;
  /** Set by the client when input_revision is behind the session revision. */
  stale?: boolean;
};

/** A persisted result row as served for a saved session. */
export type LiveStoredResult = LiveResearchResult & {
  id: number;
  modality: "audio" | "text" | string;
  target: string;
  window_start_seconds: number | null;
  window_end_seconds: number | null;
  input_revision: number;
  created_at: number;
};

/**
 * True when a result may be shown with its score. Everything else shows status +
 * evidence only. Consumers should route through this rather than testing fields.
 */
export function isPresentablePrediction(r: LiveResearchResult): boolean {
  return (
    r.status === "available" &&
    r.raw_score !== null &&
    r.is_fixture === false &&
    r.used_real_artifact === true
  );
}

export type ResultStatus =
  | "available"
  | "insufficient_evidence"
  | "model_unavailable"
  | "failed"
  | "no_result";

/** One analysis target's stored result. Rendered generically — no provider-specific fields. */
export type LiveAnalysisResult = {
  modality: "audio" | "text" | string;
  target: string;
  status: ResultStatus | string;
  label: string | null;
  evidence: string;
  model_id: string | null;
  model_version: string | null;
  window_start_seconds: number | null;
  window_end_seconds: number | null;
  input_revision: number | null;
  is_fixture: boolean;
  /** Only ever non-null when status === "available"; null means "not scored", never 0. */
  raw_score: number | null;
  stale: boolean;
  refreshing?: boolean;
};

export type RetentionInfo = {
  audio: "transient" | string;
  audio_note?: string;
  transcripts_and_results: "kept_until_deleted" | "auto_delete" | string;
  retention_days: number | null;
  note: string;
  expires_at?: number | null;
};

export type SignalContribution = {
  signal: string;
  label: string;
  weight: number;
  value: number;
  self_median: number;
  strength: number;
  points: number;
};

export type AnswerSignal = {
  answer_index: number;
  start_seconds: number;
  end_seconds: number;
  status: "scored" | "waiting";
  reason?: string;
  baseline_answers?: number;
  score?: number;
  band?: "low" | "second_look" | "high";
  contributions?: SignalContribution[];
};

/** Uncalibrated 0-9 delivery signal. Never a probability of AI use. */
export type LiveSignalScore = {
  score_kind: string;
  calibrated: false;
  status: "scored" | "waiting";
  current: AnswerSignal | null;
  /** Suggested follow-ups for the latest answer scoring 4+; null otherwise. */
  followup?: {
    answer_index: number;
    reason: string;
    questions: string[];
    source: string;
  } | null;
  answers: AnswerSignal[];
  note: string;
};

export type LiveBaselineInfo = {
  started_seconds: number | null;
  mode: "auto" | "anchored" | string;
  eligible_complete: number;
  excluded_complete: number;
  min_baseline_answers: number;
  note: string;
};

export type LiveSessionPayload = {
  session_id: string;
  status: string;
  stt_status: string;
  stt_message: string | null;
  stt_name?: string | null;
  sample_rate?: number;
  session_audio_seconds?: number;
  next_expected_sequence?: number;
  baseline_started_seconds?: number | null;
  baseline?: LiveBaselineInfo;
  transcript_segments: LiveTranscriptSegment[];
  signal_score?: LiveSignalScore;
  audio_feature_summary?: Record<string, unknown>;
  quality_warnings?: Array<{ id: string; code: string; message: string }>;
  audio_research?: LiveResearchResult | null;
  transcript_research?: LiveResearchResult | null;
  origin?: string;
  created_at?: number;
  stopped_at?: number | null;
  interrupted_reason?: string | null;
  /** Always false: an interrupted session is review-only and is never silently resumed. */
  capture_resumable?: boolean;
  results?: LiveAnalysisResult[];
  analysis?: { refreshing: boolean };
  findings_count?: number;
  retention?: RetentionInfo;
  detection?: {
    status: string;
    message: string;
    confidence_status: string;
  };
  error_code?: string | null;
  error_message?: string | null;
  backend?: { connected: boolean };
};

export type LiveApiResult =
  | { ok: true; live: LiveSessionPayload }
  | { ok: false; error: { code: string; message: string }; live?: LiveSessionPayload };
