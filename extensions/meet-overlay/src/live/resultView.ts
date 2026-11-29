/**
 * Pure view-model for stored live analysis results.
 *
 * Generic on purpose: it only knows the result contract
 * (docs/contracts/live-model-result.v1.md) — modality / target / status / evidence /
 * model id+version / score type / window / revision / stale / fixture / real-artifact
 * provenance. It has no provider- or model-specific branches and no scoring logic.
 *
 * Consumer rules it enforces, in the contract's numbering:
 *  1. a score is shown only when the backend marks the result `available` and supplies one,
 *     otherwise "not scored" is shown (never 0 / low risk);
 *  2. a result that is a fixture, or that did not come from a real trained artifact, is
 *     never shown in the ordinary prediction fields — it is routed into a stand-in block
 *     that says so. The gate is `isPresentablePrediction()` from the contract types;
 *  3. nothing here is ever described as a probability that a candidate cheated;
 *  4. an unrecognised `status` renders as unavailable, never as clean/negative;
 *  5. a stale result is marked, never hidden and never trusted;
 *  6. an absent result is "not analysed", never "no elevated signal".
 */

import {
  isPresentablePrediction,
  type LiveAnalysisResult,
  type LiveSessionPayload,
  type LiveTranscriptSegment,
} from "../types/liveApi";

/**
 * A result row as the backend actually serialises it.
 *
 * `LiveAnalysisResult` (owned by the integrator) does not yet declare the provenance
 * fields that `build_results_view` emits, and the synthetic `no_result` placeholder omits
 * them altogether. They are therefore read optionally, and a missing `used_real_artifact`
 * is treated as "no real artifact" — never as a real prediction.
 */
export type LiveResultRow = LiveAnalysisResult & {
  used_real_artifact?: boolean;
  score_type?: string | null;
  is_cheating_probability?: boolean;
};

export type ResultTone = "ok" | "muted" | "warn" | "error";

/** How a result relates to the transcript segments on the same session timeline. */
export type ResultTranscriptSpan = {
  /** True only when the result reports a window that overlaps a stored final segment. */
  aligned: boolean;
  segmentCount: number;
  firstSegmentSeconds: number | null;
  lastSegmentSeconds: number | null;
  /** Concatenated text of the overlapping final segments. Empty when nothing overlaps. */
  text: string;
  note: string;
};

/** A fixture / non-real-artifact value, kept visible but never as a prediction. */
export type ResultStandIn = {
  reason: string;
  labelText: string | null;
  scoreText: string | null;
};

export type ResultViewModel = {
  key: string;
  modality: string;
  modalityLabel: string;
  targetLabel: string;
  statusLabel: string;
  tone: ResultTone;
  /** True when `status` is outside the contract's enum; rendered as unavailable. */
  unrecognisedStatus: boolean;
  /** True only when the contract's `isPresentablePrediction()` gate passes. */
  presentable: boolean;
  /** Model label. Only for results that pass the presentable gate. */
  label: string | null;
  evidence: string;
  modelText: string;
  windowText: string;
  /** Present only for presentable results with a backend-provided raw score. */
  rawScoreText: string | null;
  /** The backend's `score_type`, never restated as a probability of cheating. */
  scoreTypeText: string | null;
  scoreNote: string;
  /** Set when the row is `available` but is a fixture / not from a real artifact. */
  standIn: ResultStandIn | null;
  stale: boolean;
  refreshing: boolean;
  staleText: string | null;
  revisionText: string;
  staleReasonText: string | null;
  fixtureText: string | null;
  transcriptSpan: ResultTranscriptSpan | null;
};

const STATUS_LABEL: Record<string, string> = {
  available: "Result available",
  insufficient_evidence: "Insufficient evidence",
  model_unavailable: "Model unavailable",
  failed: "Analysis failed",
  no_result: "No result yet",
};

const MODALITY_LABEL: Record<string, string> = { audio: "Audio", text: "Transcript text" };

export function humanize(value: string): string {
  const spaced = value.replace(/[_-]+/g, " ").trim();
  return spaced ? spaced.charAt(0).toUpperCase() + spaced.slice(1) : value;
}

export function formatWindow(start: number | null, end: number | null): string {
  if (start == null || end == null) return "Covered window: none yet";
  return `Covered window: ${start.toFixed(1)}s–${end.toFixed(1)}s of session audio`;
}

function toneFor(status: string, known: boolean): ResultTone {
  if (!known) return "warn"; // rule 4: unknown is never styled like a clean result
  if (status === "available") return "ok";
  if (status === "failed") return "error";
  if (status === "model_unavailable") return "warn";
  return "muted";
}

/**
 * Rule 2 gate, routed through the contract's own helper rather than re-derived.
 * A row missing `used_real_artifact` fails the gate.
 */
export function isPresentable(r: LiveResultRow): boolean {
  return isPresentablePrediction({
    model_id: r.model_id,
    model_version: r.model_version,
    research_target: r.target,
    status: r.status,
    label: r.label,
    evidence: r.evidence,
    raw_score: r.raw_score,
    score_type: r.score_type ?? null,
    is_fixture: r.is_fixture === true,
    used_real_artifact: r.used_real_artifact === true,
    is_cheating_probability: false,
  });
}

function standInReason(r: LiveResultRow): string {
  if (r.is_fixture) {
    return "STAND-IN: fixture output, not produced by a real model. Not a model prediction.";
  }
  return (
    "STAND-IN: the backend did not report a real trained artifact for this result " +
    "(used_real_artifact is false). Not a model prediction."
  );
}

/**
 * Final transcript segments overlapping a result's window.
 *
 * `window_*_seconds` and `segment.start_seconds`/`end_seconds` are on the same session
 * timeline (seconds, float, t=0 at the first accepted chunk), so overlap can be compared
 * directly. Interim partials are excluded: a result is computed from final text only.
 */
export function transcriptSpanFor(
  r: Pick<LiveResultRow, "window_start_seconds" | "window_end_seconds">,
  segments: LiveTranscriptSegment[] | undefined,
): ResultTranscriptSpan {
  const start = r.window_start_seconds;
  const end = r.window_end_seconds;
  const empty: ResultTranscriptSpan = {
    aligned: false,
    segmentCount: 0,
    firstSegmentSeconds: null,
    lastSegmentSeconds: null,
    text: "",
    note: "",
  };
  if (start == null || end == null) {
    return {
      ...empty,
      note: "No analysed window was reported, so this result cannot be tied to a transcript span.",
    };
  }
  const covered = (segments ?? []).filter(
    (s) => s.is_final && s.end_seconds >= start && s.start_seconds <= end,
  );
  if (!covered.length) {
    return {
      ...empty,
      note: `Window ${start.toFixed(1)}s–${end.toFixed(1)}s does not overlap any stored final transcript segment.`,
    };
  }
  const first = covered[0];
  const last = covered[covered.length - 1];
  return {
    aligned: true,
    segmentCount: covered.length,
    firstSegmentSeconds: first.start_seconds,
    lastSegmentSeconds: last.end_seconds,
    text: covered.map((s) => s.text).join(" "),
    note:
      `Covers ${covered.length} final transcript segment${covered.length === 1 ? "" : "s"} ` +
      `(${first.start_seconds.toFixed(1)}s–${last.end_seconds.toFixed(1)}s on the same session timeline).`,
  };
}

export function describeResult(
  r: LiveResultRow,
  segments?: LiveTranscriptSegment[],
): ResultViewModel {
  const known = r.status in STATUS_LABEL;
  const available = r.status === "available";
  const presentable = isPresentable(r);
  const hasScore = available && typeof r.raw_score === "number" && Number.isFinite(r.raw_score);
  const scoreText = hasScore ? String(r.raw_score) : null;
  const staleText = r.stale
    ? r.refreshing
      ? "Stale: newer input exists; re-analysing…"
      : "Stale: newer input exists that this result does not cover."
    : null;
  return {
    key: `${r.modality}:${r.target}`,
    modality: r.modality,
    modalityLabel: MODALITY_LABEL[r.modality] ?? humanize(r.modality),
    targetLabel: humanize(r.target),
    statusLabel: known
      ? STATUS_LABEL[r.status]
      : `Unavailable (unrecognised status "${r.status}")`,
    tone: toneFor(r.status, known),
    unrecognisedStatus: !known,
    presentable,
    // Rules 1/2/4: a label is shown only behind the presentable gate.
    label: presentable ? r.label : null,
    evidence: r.evidence,
    modelText: r.model_id
      ? `${r.model_id}${r.model_version ? ` · ${r.model_version}` : " · version not reported"}`
      : "No model has run",
    windowText: formatWindow(r.window_start_seconds, r.window_end_seconds),
    rawScoreText: presentable ? scoreText : null,
    scoreTypeText: available && r.score_type ? `Score type: ${r.score_type}` : null,
    scoreNote: presentable
      ? "Raw model output as reported. Not a cheating probability."
      : available
        ? "Not a model prediction. Shown as a stand-in only."
        : "Not scored. Missing or insufficient input is never treated as a low score.",
    standIn:
      available && !presentable
        ? { reason: standInReason(r), labelText: r.label, scoreText }
        : null,
    stale: r.stale,
    refreshing: Boolean(r.refreshing),
    staleText,
    revisionText:
      r.input_revision == null
        ? "Input revision: not reported"
        : `Input revision: ${r.input_revision}`,
    staleReasonText:
      r.stale && r.input_revision != null
        ? `Computed from input revision ${r.input_revision}, which the session has since moved past.`
        : null,
    fixtureText: r.is_fixture
      ? "FIXTURE: fixed stand-in output, not produced by a real model."
      : null,
    transcriptSpan: segments ? transcriptSpanFor(r, segments) : null,
  };
}

export type ResultGroup = { modality: string; modalityLabel: string; items: ResultViewModel[] };

/** Audio and text stay in separate groups; unknown modalities follow, in input order. */
export function groupResults(
  results: LiveResultRow[] | undefined,
  segments?: LiveTranscriptSegment[],
): ResultGroup[] {
  const order = ["audio", "text"];
  const byModality = new Map<string, ResultViewModel[]>();
  for (const r of results ?? []) {
    const vm = describeResult(r, segments);
    byModality.set(r.modality, [...(byModality.get(r.modality) ?? []), vm]);
  }
  const keys = [
    ...order.filter((k) => byModality.has(k)),
    ...[...byModality.keys()].filter((k) => !order.includes(k)),
  ];
  return keys.map((k) => ({
    modality: k,
    modalityLabel: MODALITY_LABEL[k] ?? humanize(k),
    items: byModality.get(k) ?? [],
  }));
}

export type SessionNotice = { tone: ResultTone; text: string } | null;

/** Banner for sessions that are no longer capturing. */
export function sessionNotice(live: LiveSessionPayload | null | undefined): SessionNotice {
  if (!live) return null;
  if (live.status === "interrupted") {
    const why = live.interrupted_reason ? ` (${humanize(live.interrupted_reason).toLowerCase()})` : "";
    return {
      tone: "warn",
      text: `Capture was interrupted${why}. Transcript and results saved so far remain reviewable. Capture was not resumed; start a new session to capture again.`,
    };
  }
  if (live.status === "stopped") {
    return { tone: "muted", text: "Session stopped. Stored transcript and results remain reviewable." };
  }
  return null;
}

export function retentionText(live: LiveSessionPayload | null | undefined): string {
  const r = live?.retention;
  if (!r) return "Retention: raw audio is never written to disk.";
  return `Retention: ${r.audio_note ?? "raw audio is never written to disk."} ${r.note}`;
}

export function isClosed(live: LiveSessionPayload | null | undefined): boolean {
  return live?.status === "stopped" || live?.status === "interrupted";
}

/**
 * Line describing whether the stored session is being fetched or re-analysed.
 * A pending analysis is reported, never waited for: the panel always renders whatever is
 * stored right now.
 */
export function analysisPendingText(
  live: LiveSessionPayload | null | undefined,
  loading: boolean,
): string | null {
  if (loading && !live) return "Loading the stored session…";
  if (loading) return "Refreshing the stored session…";
  if (live?.analysis?.refreshing) {
    return "Background analysis is running; results below may be replaced.";
  }
  return null;
}
