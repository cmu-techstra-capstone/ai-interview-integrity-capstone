/**
 * Pure view-model for stored live analysis results.
 *
 * Generic on purpose: it only knows the result contract (modality / target / status / evidence /
 * model id+version / window / stale / fixture). It has no provider- or model-specific branches and
 * no scoring logic — a score is shown only when the backend marks the result `available` and
 * supplies one, otherwise "not scored" is shown (never 0 / low risk).
 */

import type { LiveAnalysisResult, LiveSessionPayload } from "../types/liveApi";

export type ResultTone = "ok" | "muted" | "warn" | "error";

export type ResultViewModel = {
  key: string;
  modality: string;
  modalityLabel: string;
  targetLabel: string;
  statusLabel: string;
  tone: ResultTone;
  /** Model label, only for `available` results. */
  label: string | null;
  evidence: string;
  modelText: string;
  windowText: string;
  /** Present only for available results with a backend-provided raw score. */
  rawScoreText: string | null;
  scoreNote: string;
  stale: boolean;
  refreshing: boolean;
  staleText: string | null;
  fixtureText: string | null;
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

function toneFor(status: string): ResultTone {
  if (status === "available") return "ok";
  if (status === "failed") return "error";
  if (status === "model_unavailable") return "warn";
  return "muted";
}

export function describeResult(r: LiveAnalysisResult): ResultViewModel {
  const available = r.status === "available";
  const hasScore = available && typeof r.raw_score === "number" && Number.isFinite(r.raw_score);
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
    statusLabel: STATUS_LABEL[r.status] ?? humanize(r.status),
    tone: toneFor(r.status),
    label: available ? r.label : null,
    evidence: r.evidence,
    modelText: r.model_id
      ? `${r.model_id}${r.model_version ? ` · ${r.model_version}` : " · version not reported"}`
      : "No model has run",
    windowText: formatWindow(r.window_start_seconds, r.window_end_seconds),
    rawScoreText: hasScore ? String(r.raw_score) : null,
    scoreNote: hasScore
      ? "Raw model output as reported. Not a cheating probability."
      : "Not scored. Missing or insufficient input is never treated as a low score.",
    stale: r.stale,
    refreshing: Boolean(r.refreshing),
    staleText,
    fixtureText: r.is_fixture
      ? "FIXTURE: fixed stand-in output, not produced by a real model."
      : null,
  };
}

export type ResultGroup = { modality: string; modalityLabel: string; items: ResultViewModel[] };

/** Audio and text stay in separate groups; unknown modalities follow, in input order. */
export function groupResults(results: LiveAnalysisResult[] | undefined): ResultGroup[] {
  const order = ["audio", "text"];
  const byModality = new Map<string, ResultViewModel[]>();
  for (const r of results ?? []) {
    const vm = describeResult(r);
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
