/**
 * Stored live-interview sessions (real Google Meet captures) from the local backend.
 *
 * The floating Meet panel and this dashboard read the SAME endpoints, so they show the same
 * stored results. Everything here is generic over the result contract (modality / target /
 * status / evidence / model id+version / covered window / stale / fixture) — no provider- or
 * model-specific logic, and no scoring.
 */

export type ResultStatus =
  | "available"
  | "insufficient_evidence"
  | "model_unavailable"
  | "failed"
  | "no_result";

export interface LiveResult {
  modality: string;
  target: string;
  status: ResultStatus | string;
  label: string | null;
  evidence: string;
  model_id: string | null;
  model_version: string | null;
  window_start_seconds: number | null;
  window_end_seconds: number | null;
  is_fixture: boolean;
  raw_score: number | null;
  stale: boolean;
  refreshing?: boolean;
}

export interface Retention {
  audio: string;
  audio_note?: string;
  transcripts_and_results: string;
  retention_days: number | null;
  note: string;
  expires_at?: number | null;
}

export interface LiveSegment {
  id: string;
  text: string;
  start_seconds: number;
  end_seconds: number;
  is_final: boolean;
}

export interface LiveSession {
  session_id: string;
  origin: string;
  status: "active" | "stopped" | "interrupted" | string;
  created_at: number;
  stopped_at: number | null;
  interrupted_reason: string | null;
  capture_resumable: boolean;
  stt_status: string | null;
  session_audio_seconds: number;
  transcript_segments: LiveSegment[];
  results: LiveResult[];
  findings_count: number;
  retention: Retention;
}

export interface LiveSessionSummary {
  session_id: string;
  origin: string;
  status: string;
  created_at: number;
  stopped_at: number | null;
  interrupted_reason: string | null;
  audio_seconds: number;
  final_segments: number;
  findings_count: number;
}

export interface TimelineItem {
  source: "live" | "video_import" | string;
  kind: string;
  start_seconds: number | null;
  end_seconds: number | null;
  /** False when a video finding's recording time has not been mapped onto session time. */
  aligned: boolean;
  data: Record<string, unknown>;
}

export interface Timeline {
  session_id: string;
  status: string;
  current_results: LiveResult[];
  items: TimelineItem[];
  retention: Retention;
}

export class LiveApiError extends Error {
  constructor(
    public code: string,
    message: string,
  ) {
    super(message);
  }
}

type FetchLike = (input: string, init?: RequestInit) => Promise<Response>;

export function createLiveApi(base: string, fetchImpl: FetchLike = (u, i) => fetch(u, i)) {
  const root = base.replace(/\/+$/, "");
  async function call<T>(path: string, init?: RequestInit): Promise<T> {
    let res: Response;
    try {
      res = await fetchImpl(`${root}${path}`, {
        ...init,
        headers: { Accept: "application/json", ...(init?.body ? { "Content-Type": "application/json" } : {}) },
      });
    } catch {
      throw new LiveApiError("backend_unavailable", "The local API is unreachable. Is the backend running?");
    }
    let data: { ok?: boolean; error?: { code?: string; message?: string } } & Record<string, unknown>;
    try {
      data = await res.json();
    } catch {
      throw new LiveApiError("invalid_response", `Unexpected response (${res.status})`);
    }
    if (!res.ok || data.ok === false) {
      throw new LiveApiError(
        data.error?.code ?? "request_failed",
        data.error?.message ?? `Request failed (${res.status})`,
      );
    }
    return data as T;
  }
  const sid = (id: string) => encodeURIComponent(id);
  return {
    async list() {
      const d = await call<{ sessions: LiveSessionSummary[]; retention: Retention }>("/v1/live/sessions");
      return { sessions: d.sessions, retention: d.retention };
    },
    async get(id: string) {
      return (await call<{ live: LiveSession }>(`/v1/live/sessions/${sid(id)}`)).live;
    },
    async timeline(id: string) {
      return (await call<{ timeline: Timeline }>(`/v1/live/sessions/${sid(id)}/timeline`)).timeline;
    },
    async remove(id: string) {
      await call(`/v1/live/sessions/${sid(id)}`, { method: "DELETE" });
    },
    async importVideo(id: string, analysis: unknown, offsetSeconds: number | null) {
      return (
        await call<{ import: { imported: number; recording_id: string; aligned: boolean } }>(
          `/v1/live/sessions/${sid(id)}/video-findings`,
          { method: "POST", body: JSON.stringify({ analysis, offset_seconds: offsetSeconds }) },
        )
      ).import;
    },
  };
}

export type LiveApi = ReturnType<typeof createLiveApi>;

// ---------------------------------------------------------------- view helpers

export const humanize = (v: string) => {
  const s = v.replace(/[_-]+/g, " ").trim();
  return s ? s.charAt(0).toUpperCase() + s.slice(1) : v;
};

export const statusLabel: Record<string, string> = {
  available: "Result available",
  insufficient_evidence: "Insufficient evidence",
  model_unavailable: "Model unavailable",
  failed: "Analysis failed",
  no_result: "No result yet",
};
export const statusTone = (status: string) =>
  status === "available" ? "teal" : status === "failed" ? "coral" : status === "model_unavailable" ? "amber" : "neutral";

export const windowText = (start: number | null, end: number | null) =>
  start == null || end == null
    ? "Covered window: none yet"
    : `Covered window: ${start.toFixed(1)}s–${end.toFixed(1)}s of session audio`;

export function describeResult(r: LiveResult) {
  const available = r.status === "available";
  const score = available && typeof r.raw_score === "number" && Number.isFinite(r.raw_score) ? r.raw_score : null;
  return {
    key: `${r.modality}:${r.target}`,
    target: humanize(r.target),
    status: statusLabel[r.status] ?? humanize(r.status),
    tone: statusTone(r.status),
    // Missing / insufficient / failed results never expose a label or score.
    label: available ? r.label : null,
    rawScore: score,
    scoreNote:
      score !== null
        ? "Raw model output as reported. Not a cheating probability."
        : "Not scored. Missing or insufficient input is never treated as a low score.",
    model: r.model_id ? `${r.model_id} · ${r.model_version ?? "version not reported"}` : "No model has run",
    window: windowText(r.window_start_seconds, r.window_end_seconds),
    stale: r.stale,
    staleText: r.stale
      ? r.refreshing
        ? "Stale: newer input exists; re-analysing…"
        : "Stale: newer input exists that this result does not cover."
      : null,
    fixtureText: r.is_fixture ? "FIXTURE: fixed stand-in output, not produced by a real model." : null,
    evidence: r.evidence,
  };
}

/** Audio first, then text, then any other modality; modalities are never merged. */
export function groupByModality(results: LiveResult[]) {
  const order = ["audio", "text"];
  const keys = [...new Set(results.map((r) => r.modality))].sort(
    (a, b) => (order.indexOf(a) + 1 || 99) - (order.indexOf(b) + 1 || 99),
  );
  return keys.map((k) => ({
    modality: k,
    label: k === "audio" ? "Audio" : k === "text" ? "Transcript text" : humanize(k),
    results: results.filter((r) => r.modality === k).map(describeResult),
  }));
}

export interface TimelineRow {
  key: string;
  source: string;
  sourceLabel: string;
  kind: string;
  when: string;
  summary: string;
  unaligned: boolean;
  isVideo: boolean;
}

const range = (s: number | null, e: number | null) =>
  s == null ? "no time" : e == null || e === s ? `${s.toFixed(1)}s` : `${s.toFixed(1)}s–${e.toFixed(1)}s`;

/**
 * One row per timeline item. Video-import rows are labelled as a different source and, when the
 * importer gave no offset, flagged "recording time, not aligned" instead of pretending alignment.
 */
export function timelineRows(t: Timeline): TimelineRow[] {
  return t.items.map((it, i) => {
    const d = it.data as Record<string, unknown>;
    const isVideo = it.source === "video_import";
    let summary = humanize(it.kind);
    if (it.kind === "transcript") summary = String(d.text ?? "");
    else if (it.kind === "audio_window") summary = `Audio window evidence · speech ${String(d.speech_seconds ?? "n/a")}s`;
    else if (it.kind === "result") {
      const label = d.status === "available" && d.label ? ` · ${String(d.label)}` : "";
      summary = `${humanize(String(d.target ?? "result"))}: ${statusLabel[String(d.status)] ?? String(d.status)}${label}${d.is_fixture ? " (fixture)" : ""}`;
    } else if (it.kind === "video_followup") {
      summary = `${String(d.question_id ?? "Answer")}: ${humanize(String(d.status ?? ""))}`;
    } else if (it.kind === "video_event") {
      summary = humanize(String(d.status ?? "video event"));
    }
    return {
      key: `${it.source}:${it.kind}:${i}`,
      source: it.source,
      sourceLabel: isVideo ? "Video import" : "Live",
      kind: it.kind,
      when: range(it.start_seconds, it.end_seconds),
      summary,
      unaligned: isVideo && !it.aligned,
      isVideo,
    };
  });
}

export const formatTime = (epochSeconds: number | null) =>
  epochSeconds == null ? "—" : new Date(epochSeconds * 1000).toLocaleString();

export const retentionLine = (r: Retention | undefined) =>
  r ? `${r.audio_note ?? "Raw audio is never written to disk."} ${r.note}` : "Raw audio is never written to disk.";

export function sessionNotice(s: Pick<LiveSession, "status" | "interrupted_reason">): string | null {
  if (s.status === "interrupted")
    return `Capture was interrupted${s.interrupted_reason ? ` (${humanize(s.interrupted_reason).toLowerCase()})` : ""}. Everything saved before that is shown below. Capture was not resumed.`;
  if (s.status === "active") return "This session is still capturing. Results update as analysis completes.";
  return null;
}
