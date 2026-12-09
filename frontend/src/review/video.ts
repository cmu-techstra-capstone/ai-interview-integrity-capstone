/**
 * Video findings attached to a stopped live session (POST /v1/live/sessions/{id}/video-findings),
 * read back from the session timeline. Pure helpers so the review page stays a thin renderer.
 *
 * Findings carry a follow-up status per answer, never a score or a probability.
 */
import type { TimelineItem } from "../live/liveSessions";
import { conditionLabel, followupLabel } from "../videoAnalysis";
import type { FollowupStatus } from "../data";

export interface VideoCondition {
  name: string;
  label: string;
  status: string;
  required: boolean;
  explanation: string;
}

export interface VideoBrief {
  summary: string;
  questions: string[];
}

export interface VideoFinding {
  questionId: string;
  questionText: string | null;
  status: FollowupStatus;
  statusLabel: string;
  start: number | null;
  end: number | null;
  aligned: boolean;
  conditions: VideoCondition[];
  brief: VideoBrief | null;
}

export interface VideoSummary {
  recordings: string[];
  findings: VideoFinding[];
  events: number;
  unaligned: boolean;
  counts: Record<FollowupStatus, number>;
}

const STATUSES: FollowupStatus[] = ["suggest_followup", "no_pattern", "insufficient_evidence"];
const isObj = (v: unknown): v is Record<string, unknown> => typeof v === "object" && v !== null && !Array.isArray(v);
const str = (v: unknown) => (typeof v === "string" ? v : "");
const strList = (v: unknown) => (Array.isArray(v) ? v.filter((x): x is string => typeof x === "string" && !!x) : []);

function toBrief(raw: unknown): VideoBrief | null {
  if (!isObj(raw)) return null;
  const summary = str(raw.summary);
  const questions = strList(raw.suggested_followup_questions);
  return summary || questions.length ? { summary, questions } : null;
}

/** Null when the session has no imported video findings. */
export function videoSummaryOf(items: TimelineItem[] | null | undefined): VideoSummary | null {
  const video = (items ?? []).filter((it) => it.source === "video_import");
  if (!video.length) return null;
  const counts = { suggest_followup: 0, no_pattern: 0, insufficient_evidence: 0 } as Record<FollowupStatus, number>;
  const recordings = new Set<string>();
  const findings: VideoFinding[] = [];
  let events = 0;
  for (const it of video) {
    const d = isObj(it.data) ? it.data : {};
    const payload = isObj(d.payload) ? d.payload : {};
    const key = str(d.import_key).replace(/^video:/, "") || str(payload.recording_id);
    if (key) recordings.add(key);
    if (it.kind === "video_event") {
      events += 1;
      continue;
    }
    if (it.kind !== "video_followup") continue;
    const status = str(d.status) as FollowupStatus;
    if (!STATUSES.includes(status)) continue; // never guess a status the importer did not give
    counts[status] += 1;
    const conditions = Array.isArray(payload.conditions)
      ? payload.conditions.filter(isObj).map((c) => ({
          name: str(c.name),
          label: conditionLabel[str(c.name)] ?? str(c.name),
          status: str(c.status),
          required: c.required !== false,
          explanation: str(c.explanation),
        }))
      : [];
    findings.push({
      questionId: str(d.question_id) || `q${findings.length + 1}`,
      questionText: str(payload.question_text) || null,
      status,
      statusLabel: followupLabel[status],
      start: typeof it.start_seconds === "number" ? it.start_seconds : null,
      end: typeof it.end_seconds === "number" ? it.end_seconds : null,
      aligned: it.aligned,
      conditions,
      // The helper already drops briefs that were not accepted; check again rather than trust it.
      brief: str(payload.reviewer_brief_status) === "accepted" ? toBrief(payload.reviewer_brief) : null,
    });
  }
  findings.sort((a, b) => (a.start ?? Infinity) - (b.start ?? Infinity));
  return {
    recordings: [...recordings],
    findings,
    events,
    unaligned: video.some((it) => !it.aligned),
    counts,
  };
}

/** Offset field → API value: empty means unknown (null); anything else must be a finite number. */
export function parseOffset(raw: string): number | null {
  const t = raw.trim();
  if (t === "") return null;
  const n = Number(t);
  if (!Number.isFinite(n)) throw new Error("Offset must be a number of seconds, or empty if unknown.");
  return n;
}
