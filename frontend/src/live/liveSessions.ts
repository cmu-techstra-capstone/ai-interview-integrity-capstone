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

/**
 * One row of `live_model_result.v1` as the backend serialises it.
 *
 * `used_real_artifact`, `score_type` and `input_revision` are optional here because the
 * synthetic `no_result` placeholder the backend emits for an un-analysed target omits them.
 * A missing `used_real_artifact` is read as "no real artifact", never as a real prediction.
 */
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
  input_revision?: number | null;
  is_fixture: boolean;
  /** True only when a real trained artifact on disk produced the score. */
  used_real_artifact?: boolean;
  score_type?: string | null;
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
  /** Backend-side flag: a re-analysis is in flight. The page reports it, never waits for it. */
  analysis?: { refreshing: boolean };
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
/** `known` is false for a status outside the contract enum, which must read as unavailable. */
export const statusTone = (status: string, known = status in statusLabel) =>
  !known
    ? "amber"
    : status === "available"
      ? "teal"
      : status === "failed"
        ? "coral"
        : status === "model_unavailable"
          ? "amber"
          : "neutral";

export const windowText = (start: number | null, end: number | null) =>
  start == null || end == null
    ? "Covered window: none yet"
    : `Covered window: ${start.toFixed(1)}s–${end.toFixed(1)}s of session audio`;

/**
 * Contract rule 2 gate. This mirrors `isPresentablePrediction()` in
 * `extensions/meet-overlay/src/types/liveApi.ts` field for field; the dashboard is a
 * separate package and cannot import it, so the two must be changed together.
 */
export const isPresentablePrediction = (r: LiveResult) =>
  r.status === "available" &&
  r.raw_score !== null &&
  r.is_fixture === false &&
  r.used_real_artifact === true;

const standInReason = (r: LiveResult) =>
  r.is_fixture
    ? "STAND-IN: fixture output, not produced by a real model. Not a model prediction."
    : "STAND-IN: the backend did not report a real trained artifact for this result " +
      "(used_real_artifact is false). Not a model prediction.";

/** Final transcript segments whose time overlaps a result's analysed window. */
export function transcriptSpanFor(
  r: Pick<LiveResult, "window_start_seconds" | "window_end_seconds">,
  segments: LiveSegment[] | undefined,
) {
  const start = r.window_start_seconds;
  const end = r.window_end_seconds;
  const none = { aligned: false, segmentCount: 0, text: "" };
  if (start == null || end == null)
    return {
      ...none,
      note: "No analysed window was reported, so this result cannot be tied to a transcript span.",
    };
  // Same session timeline (seconds, t=0 at the first accepted chunk) as the window.
  const covered = (segments ?? []).filter(
    (s) => s.is_final && s.end_seconds >= start && s.start_seconds <= end,
  );
  if (!covered.length)
    return {
      ...none,
      note: `Window ${start.toFixed(1)}s–${end.toFixed(1)}s does not overlap any stored final transcript segment.`,
    };
  const first = covered[0];
  const last = covered[covered.length - 1];
  return {
    aligned: true,
    segmentCount: covered.length,
    text: covered.map((s) => s.text).join(" "),
    note:
      `Covers ${covered.length} final transcript segment${covered.length === 1 ? "" : "s"} ` +
      `(${first.start_seconds.toFixed(1)}s–${last.end_seconds.toFixed(1)}s on the same session timeline).`,
  };
}

export function describeResult(r: LiveResult, segments?: LiveSegment[]) {
  const known = r.status in statusLabel;
  const available = r.status === "available";
  const presentable = isPresentablePrediction(r);
  const score = available && typeof r.raw_score === "number" && Number.isFinite(r.raw_score) ? r.raw_score : null;
  return {
    key: `${r.modality}:${r.target}`,
    target: humanize(r.target),
    // Rule 4: an unrecognised status is shown as unavailable, never prettified into a clean result.
    status: known ? statusLabel[r.status] : `Unavailable (unrecognised status "${r.status}")`,
    tone: statusTone(r.status, known),
    unrecognisedStatus: !known,
    presentable,
    // Rules 1/2/4: missing / insufficient / failed / fixture / non-real-artifact results
    // never expose a label or score in the ordinary prediction fields.
    label: presentable ? r.label : null,
    rawScore: presentable ? score : null,
    scoreType: available && r.score_type ? `Score type: ${r.score_type}` : null,
    scoreNote: presentable
      ? "Raw model output as reported. Not a cheating probability."
      : available
        ? "Not a model prediction. Shown as a stand-in only."
        : "Not scored. Missing or insufficient input is never treated as a low score.",
    standIn:
      available && !presentable
        ? { reason: standInReason(r), labelText: r.label, scoreText: score === null ? null : String(score) }
        : null,
    model: r.model_id ? `${r.model_id} · ${r.model_version ?? "version not reported"}` : "No model has run",
    window: windowText(r.window_start_seconds, r.window_end_seconds),
    revision: r.input_revision == null ? "Input revision: not reported" : `Input revision: ${r.input_revision}`,
    stale: r.stale,
    staleText: r.stale
      ? r.refreshing
        ? "Stale: newer input exists; re-analysing…"
        : "Stale: newer input exists that this result does not cover."
      : null,
    staleReason:
      r.stale && r.input_revision != null
        ? `Computed from input revision ${r.input_revision}, which the session has since moved past.`
        : null,
    fixtureText: r.is_fixture ? "FIXTURE: fixed stand-in output, not produced by a real model." : null,
    evidence: r.evidence,
    transcriptSpan: segments ? transcriptSpanFor(r, segments) : null,
  };
}

/** Audio first, then text, then any other modality; modalities are never merged. */
export function groupByModality(results: LiveResult[], segments?: LiveSegment[]) {
  const order = ["audio", "text"];
  const keys = [...new Set(results.map((r) => r.modality))].sort(
    (a, b) => (order.indexOf(a) + 1 || 99) - (order.indexOf(b) + 1 || 99),
  );
  return keys.map((k) => ({
    modality: k,
    label: k === "audio" ? "Audio" : k === "text" ? "Transcript text" : humanize(k),
    results: results.filter((r) => r.modality === k).map((r) => describeResult(r, segments)),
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
      const status = String(d.status);
      // Same rule-2 gate as the result cards: a label only appears for a real-artifact
      // prediction; anything else is suffixed as a stand-in rather than read as a verdict.
      const presentable =
        status === "available" && d.raw_score !== null && d.is_fixture === false && d.used_real_artifact === true;
      const label = presentable && d.label ? ` · ${String(d.label)}` : "";
      const standIn = status === "available" && !presentable ? " (stand-in, not a model prediction)" : "";
      summary = `${humanize(String(d.target ?? "result"))}: ${statusLabel[status] ?? `unavailable (unrecognised status "${status}")`}${label}${standIn}`;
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

/**
 * Loading / pending line. The page always renders whatever is already stored: a slow fetch
 * or a pending backend analysis is reported here, never waited for.
 */
export function pendingText(
  session: Pick<LiveSession, "analysis"> | null | undefined,
  loading: boolean,
): string | null {
  if (loading && !session) return "Loading stored session…";
  if (loading) return "Refreshing stored session…";
  if (session?.analysis?.refreshing)
    return "Background analysis is running; results below may be replaced.";
  return null;
}
