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
export type LiveResearchResult = {
  model_id: string | null;
  research_target: string;
  status: string;
  label: string | null;
  evidence: string;
  raw_score: number | null;
  is_cheating_probability: boolean;
  stale?: boolean;
};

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

export type LiveSessionPayload = {
  session_id: string;
  status: string;
  stt_status: string;
  stt_message: string | null;
  stt_name?: string | null;
  sample_rate?: number;
  session_audio_seconds?: number;
  next_expected_sequence?: number;
  transcript_segments: LiveTranscriptSegment[];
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
