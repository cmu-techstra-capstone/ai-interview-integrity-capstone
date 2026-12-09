import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { ChevronRight, Headphones, ListVideo } from "lucide-react";
import { logo } from "../logo";
import { createLiveApi, LiveApiError } from "../live/liveSessions";
import type { LiveSegment, TimelineItem } from "../live/liveSessions";
import { AnalysisImportError, importAnalysis } from "../videoAnalysis";
import { parseOffset, videoSummaryOf } from "./video";
import {
  BAND_LABEL,
  FOLLOWUP_MIN_SCORE,
  bandOf,
  baselineOf,
  describeContribution,
  fmtClock,
  fmtDate,
  fmtDuration,
  fmtNumber,
  insightsFor,
  peakOf,
  segmentsIn,
} from "./analysis";
import { MIN_REASON_STRENGTH } from "./analysis";
import type { Answer, AnswerSignal, Band, ReviewSession, ReviewSummary } from "./types";

const API_BASE = (import.meta.env.VITE_LIVE_API_BASE as string | undefined) ?? "http://127.0.0.1:8765";
const api = createLiveApi(API_BASE);

// ------------------------------------------------------------------ routing

type Route = { page: "list" } | { page: "session"; id: string };

export function readReviewRoute(): Route {
  const m = location.hash.match(/^#\/live\/([^/?]+)/);
  return m ? { page: "session", id: decodeURIComponent(m[1]) } : { page: "list" };
}

function useRoute(): Route {
  const [route, setRoute] = useState(readReviewRoute);
  useEffect(() => {
    const on = () => setRoute(readReviewRoute());
    window.addEventListener("hashchange", on);
    return () => window.removeEventListener("hashchange", on);
  }, []);
  return route;
}

// ------------------------------------------------------------------ shell

function Shell({
  children,
  connected,
  crumb,
  count,
}: {
  children: React.ReactNode;
  connected: boolean | null;
  crumb: string;
  count: number | null;
}) {
  return (
    <div className="app-shell">
      <aside className="sidebar">
        <a className="brand brand-v2" href="#/live" aria-label="Techstra live interviews">
          <img src={logo} alt="Techstra Solutions" />
        </a>
        <nav>
          <a className="nav-item active" href="#/live">
            <Headphones size={19} />
            Live interviews{count !== null && <span>{count}</span>}
          </a>
          <a className="nav-item" href="#/interviews">
            <ListVideo size={19} />
            Sample interviews
          </a>
        </nav>
      </aside>
      <div className="main-shell">
        <header className="topbar">
          <div>
            <span className="breadcrumb">Techstra</span>
            <ChevronRight size={14} />
            <b>{crumb}</b>
          </div>
          <div className="topbar-right">
            <span className={`rv-conn rv-conn-${connected === null ? "wait" : connected ? "on" : "off"}`}>
              <i aria-hidden="true" />
              {connected === null ? "Connecting…" : connected ? "Live data · local helper" : "Helper offline"}
            </span>
          </div>
        </header>
        <main>
          <div className="rv">{children}</div>
          <footer className="rv-foot">
            Scores compare each answer with the same candidate's other answers. Tuned on simulated
            data; not a probability of AI use.
          </footer>
        </main>
      </div>
    </div>
  );
}

function ErrorState({ error }: { error: string }) {
  return (
    <section className="rv-card rv-empty">
      <h2>Can't reach the local helper</h2>
      <p>{error}</p>
      <p className="rv-dim">Start the helper with this dashboard allowed, then refresh:</p>
      <pre>
        {`INTERVIEW_INTEGRITY_API_ALLOWED_ORIGINS="chrome-extension://<id>,${location.origin}" \\
  .venv/bin/python -m interview_integrity.api`}
      </pre>
    </section>
  );
}

// ------------------------------------------------------------------ small graphics

function bandColor(band: Band | undefined): string {
  return band === "high" ? "var(--rv-high)" : band === "second_look" ? "var(--rv-mid)" : "var(--rv-low)";
}

function ScorePill({ score, band }: { score: number | undefined; band: Band | undefined }) {
  if (score === undefined || !band) return <span className="rv-pill rv-pill-wait">Baseline</span>;
  return (
    <span className={`rv-pill rv-pill-${band}`}>
      <b>{score}</b>
      {BAND_LABEL[band]}
    </span>
  );
}

/** Tiny per-answer bars for the sessions list. */
function ScoreStrip({ scores }: { scores: (number | null)[] }) {
  if (!scores.length) return <span className="rv-dim">No answers</span>;
  return (
    <span className="rv-strip" aria-label={`Scores per answer: ${scores.map((s) => (s === null ? "baseline" : s)).join(", ")}`}>
      {scores.map((s, i) => (
        <i
          key={i}
          title={`Answer ${i + 1}: ${s === null ? "building baseline" : `${s} (${BAND_LABEL[bandOf(s)]})`}`}
          className={s === null ? "rv-strip-wait" : `rv-strip-${bandOf(s)}`}
          style={{ height: s === null ? 6 : 6 + (s / 9) * 22 }}
        />
      ))}
    </span>
  );
}

/** Radial ring for the session's highest score. */
function ScoreRing({ score, band }: { score: number | null; band: Band | undefined }) {
  const r = 52;
  const c = 2 * Math.PI * r;
  const frac = score === null ? 0 : score / 9;
  const color = score === null ? "#d9dde1" : bandColor(band);
  return (
    <svg className="rv-ring" viewBox="0 0 140 140" role="img" aria-label={score === null ? "Not scored" : `Highest score ${score} of 9`}>
      <circle cx="70" cy="70" r={r} fill="none" stroke="#eef0f2" strokeWidth="10" />
      <circle
        cx="70"
        cy="70"
        r={r}
        fill="none"
        stroke={color}
        strokeWidth="10"
        strokeLinecap="round"
        strokeDasharray={`${c * frac} ${c}`}
        transform="rotate(-90 70 70)"
        
      />
      <text x="70" y="76" textAnchor="middle" className="rv-ring-num">
        {score === null ? "–" : score}
      </text>
      <text x="70" y="96" textAnchor="middle" className="rv-ring-sub">
        of 9
      </text>
    </svg>
  );
}

/** Score per answer as bars, with band thresholds and hover detail. */
function ScoreTimeline({
  signals,
  answers,
  onPick,
}: {
  signals: AnswerSignal[];
  answers: Answer[];
  onPick: (i: number) => void;
}) {
  const [hover, setHover] = useState<number | null>(null);
  const W = 1000;
  const H = 260;
  const pad = { l: 34, r: 12, t: 26, b: 30 };
  const iw = W - pad.l - pad.r;
  const ih = H - pad.t - pad.b;
  const n = Math.max(signals.length, 1);
  const slot = iw / n;
  const bw = Math.min(34, slot * 0.5);
  const y = (v: number) => pad.t + ih - (v / 9) * ih;
  const h = hover === null ? null : signals[hover];

  return (
    <div className="rv-chart">
      <svg viewBox={`0 0 ${W} ${H}`} role="img" aria-label="Score per answer">
        <defs>
          {(["low", "second_look", "high"] as Band[]).map((b) => (
            <linearGradient key={b} id={`rv-bar-${b}`} x1="0" y1="0" x2="0" y2="1">
              <stop offset="0%" stopColor={bandColor(b)} stopOpacity="1" />
              <stop offset="100%" stopColor={bandColor(b)} stopOpacity="0.35" />
            </linearGradient>
          ))}
          <pattern id="rv-hatch" width="6" height="6" patternUnits="userSpaceOnUse" patternTransform="rotate(45)">
            <line x1="0" y1="0" x2="0" y2="6" stroke="#cfd4d8" strokeWidth="2" />
          </pattern>
        </defs>
        {/* band zones */}
        <rect x={pad.l} y={y(9)} width={iw} height={y(5.5) - y(9)} fill="var(--rv-high)" opacity="0.05" />
        <rect x={pad.l} y={y(5.5)} width={iw} height={y(3.5) - y(5.5)} fill="var(--rv-mid)" opacity="0.05" />
        {[0, 3, 6, 9].map((t) => (
          <g key={t}>
            <line x1={pad.l} x2={W - pad.r} y1={y(t)} y2={y(t)} className="rv-grid" />
            <text x={pad.l - 10} y={y(t) + 4} textAnchor="end" className="rv-axis">
              {t}
            </text>
          </g>
        ))}
        <line x1={pad.l} x2={W - pad.r} y1={y(3.5)} y2={y(3.5)} className="rv-threshold" />
        <text x={pad.l + 6} y={y(3.5) - 6} className="rv-axis-note">
          FOLLOW-UP FROM 3
        </text>
        {signals.map((s, i) => {
          const cx = pad.l + slot * i + slot / 2;
          const scored = s.status === "scored" && typeof s.score === "number";
          const v = scored ? Math.max(s.score!, 0.25) : 9 * 0.18;
          const top = y(v);
          return (
            <g
              key={s.answer_index}
              className="rv-bar"
              onMouseEnter={() => setHover(i)}
              onMouseLeave={() => setHover(null)}
              onClick={() => onPick(s.answer_index)}
            >
              <rect x={cx - slot / 2} y={pad.t} width={slot} height={ih} fill="transparent" />
              <rect
                x={cx - bw / 2}
                y={top}
                width={bw}
                height={y(0) - top}
                rx="4"
                fill={scored ? `url(#rv-bar-${s.band})` : "url(#rv-hatch)"}
                stroke={scored ? "none" : "#c3c9ce"}
                strokeDasharray={scored ? undefined : "3 3"}
                opacity={hover === null || hover === i ? 1 : 0.45}
              />
              {scored && (
                <text x={cx} y={top - 7} textAnchor="middle" className="rv-bar-label">
                  {s.score}
                </text>
              )}
              <text x={cx} y={H - 10} textAnchor="middle" className="rv-axis">
                A{s.answer_index + 1}
              </text>
            </g>
          );
        })}
      </svg>
      {h && (
        <div className="rv-tip" style={{ left: `${((pad.l + slot * hover! + slot / 2) / W) * 100}%` }}>
          <strong>Answer {h.answer_index + 1}</strong>
          <span className="rv-mono">
            {fmtClock(h.start_seconds)}–{fmtClock(h.end_seconds)}
          </span>
          <span>
            {h.status === "scored" ? `Score ${h.score} · ${BAND_LABEL[h.band!]}` : "Building this candidate's baseline"}
          </span>
          {answers[h.answer_index]?.measurements.words_per_minute != null && (
            <span className="rv-dim">{fmtNumber(answers[h.answer_index].measurements.words_per_minute)} words/min</span>
          )}
        </div>
      )}
    </div>
  );
}

/** One series across answers: speaking speed. */
function Sparkline({ values }: { values: (number | null)[] }) {
  const pts = values.map((v, i) => ({ v, i })).filter((p): p is { v: number; i: number } => p.v !== null);
  if (pts.length < 2) return null;
  const W = 220;
  const H = 54;
  const lo = Math.min(...pts.map((p) => p.v));
  const hi = Math.max(...pts.map((p) => p.v));
  const x = (i: number) => 6 + (i / Math.max(values.length - 1, 1)) * (W - 12);
  const yy = (v: number) => H - 8 - ((v - lo) / Math.max(hi - lo, 1)) * (H - 16);
  const d = pts.map((p, k) => `${k ? "L" : "M"}${x(p.i).toFixed(1)},${yy(p.v).toFixed(1)}`).join(" ");
  const area = `${d} L${x(pts[pts.length - 1].i).toFixed(1)},${H} L${x(pts[0].i).toFixed(1)},${H} Z`;
  return (
    <svg className="rv-spark" viewBox={`0 0 ${W} ${H}`} role="img" aria-label="Speaking speed per answer">
      <defs>
        <linearGradient id="rv-spark-fill" x1="0" y1="0" x2="0" y2="1">
          <stop offset="0%" stopColor="var(--rv-accent)" stopOpacity="0.35" />
          <stop offset="100%" stopColor="var(--rv-accent)" stopOpacity="0" />
        </linearGradient>
      </defs>
      <path d={area} fill="url(#rv-spark-fill)" />
      <path d={d} fill="none" stroke="var(--rv-accent)" strokeWidth="2" strokeLinejoin="round" />
      {pts.map((p) => (
        <circle key={p.i} cx={x(p.i)} cy={yy(p.v)} r="4" fill="#ffffff" stroke="var(--rv-accent)" strokeWidth="2">
          <title>{`Answer ${p.i + 1}: ${fmtNumber(p.v)} words/min`}</title>
        </circle>
      ))}
    </svg>
  );
}

/** This answer's value against the candidate's usual (marker). */
function CompareBar({
  label,
  value,
  usual,
  unit,
}: {
  label: string;
  value: number | null;
  usual: number | null;
  unit: string;
}) {
  const max = Math.max(value ?? 0, usual ?? 0, 0.0001) * 1.25;
  const pct = (v: number) => `${Math.min(100, (v / max) * 100)}%`;
  return (
    <div className="rv-cmp">
      <div className="rv-cmp-head">
        <span>{label}</span>
        <span className="rv-mono">
          {fmtNumber(value)} <em>{unit}</em>
          <span className="rv-dim"> · usual {fmtNumber(usual)}</span>
        </span>
      </div>
      <div className="rv-cmp-track">
        {value !== null && <div className="rv-cmp-fill" style={{ width: pct(value) }} />}
        {usual !== null && <div className="rv-cmp-usual" style={{ left: pct(usual) }} title={`Usual: ${fmtNumber(usual)}`} />}
      </div>
    </div>
  );
}

// ------------------------------------------------------------------ reviewer notes (local)

type Tag = "Relevant" | "Explained by context" | "Inconclusive";
type Note = { tag: Tag | null; text: string };

function useNotes(sessionId: string) {
  const key = `rv-notes:${sessionId}`;
  const [notes, setNotes] = useState<Record<number, Note>>(() => {
    try {
      return JSON.parse(localStorage.getItem(key) || "{}");
    } catch {
      return {};
    }
  });
  const update = useCallback(
    (i: number, n: Note) =>
      setNotes((prev) => {
        const next = { ...prev, [i]: n };
        localStorage.setItem(key, JSON.stringify(next));
        return next;
      }),
    [key],
  );
  return { notes, update };
}

function ReviewNote({ note, onChange }: { note: Note | undefined; onChange: (n: Note) => void }) {
  const cur = note ?? { tag: null, text: "" };
  return (
    <div className="rv-note">
      <div className="rv-chips" role="group" aria-label="Your assessment">
        {(["Relevant", "Explained by context", "Inconclusive"] as Tag[]).map((t) => (
          <button
            key={t}
            type="button"
            className={cur.tag === t ? "rv-chip rv-chip-on" : "rv-chip"}
            aria-pressed={cur.tag === t}
            onClick={() => onChange({ ...cur, tag: cur.tag === t ? null : t })}
          >
            {t}
          </button>
        ))}
      </div>
      <textarea
        placeholder="Your notes on this answer…"
        value={cur.text}
        onChange={(e) => onChange({ ...cur, text: e.target.value })}
        rows={2}
      />
    </div>
  );
}

// ------------------------------------------------------------------ list page

function ListPage({
  onConnected,
  onCount,
}: {
  onConnected: (c: boolean) => void;
  onCount: (n: number) => void;
}) {
  const [rows, setRows] = useState<ReviewSummary[] | null>(null);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    let live = true;
    const load = () =>
      api
        .list()
        .then((d) => {
          if (!live) return;
          setRows((d.sessions as ReviewSummary[]).slice().sort((a, b) => b.created_at - a.created_at));
          onCount(d.sessions.length);
          setError(null);
          onConnected(true);
        })
        .catch((e: unknown) => {
          if (!live) return;
          setError(e instanceof LiveApiError ? e.message : String(e));
          onConnected(false);
        });
    void load();
    const t = window.setInterval(load, 5000);
    return () => {
      live = false;
      window.clearInterval(t);
    };
  }, [onConnected, onCount]);

  const totals = useMemo(() => {
    const r = rows ?? [];
    const answers = r.reduce((n, s) => n + (s.signal?.answers ?? 0), 0);
    const flagged = r.reduce((n, s) => n + (s.signal?.flagged ?? 0), 0);
    const peak = r.reduce<number | null>((m, s) => {
      const v = s.signal?.max_score;
      return v === null || v === undefined ? m : m === null ? v : Math.max(m, v);
    }, null);
    return { sessions: r.length, answers, flagged, peak };
  }, [rows]);

  if (error && !rows) return <ErrorState error={error} />;

  return (
    <>
      <section className="rv-hero">
        <h1>Live interviews</h1>
        <p className="rv-lede">Every Meet session captured by the panel, with how each answer compared to the candidate's own usual delivery.</p>
      </section>

      <section className="rv-stats">
        <Stat label="Sessions" value={totals.sessions} />
        <Stat label="Answers analysed" value={totals.answers} />
        <Stat label="Answers flagged" value={totals.flagged} accent={totals.flagged ? "high" : undefined} />
        <Stat label="Highest score" value={totals.peak ?? "–"} accent={totals.peak !== null ? bandOf(totals.peak) : undefined} />
      </section>

      {rows === null ? (
        <section className="rv-card rv-loading">Loading sessions…</section>
      ) : rows.length === 0 ? (
        <section className="rv-card rv-empty">
          <h2>No interviews yet</h2>
          <p>Start listening from the Meet panel. Sessions appear here as soon as they begin.</p>
        </section>
      ) : (
        <section className="rv-list">
          {rows.map((s) => {
            const sig = s.signal;
            const peak = sig?.max_score ?? null;
            return (
              <a key={s.session_id} className="rv-row" href={`#/live/${encodeURIComponent(s.session_id)}`}>
                <span className="rv-row-when">
                  <strong>{fmtDate(s.created_at)}</strong>
                  <span className="rv-mono rv-dim">{s.session_id.slice(0, 8)}</span>
                </span>
                <span className="rv-row-meta">
                  <span>{fmtDuration(s.audio_seconds)}</span>
                  <span className="rv-dim">{sig?.answers ?? 0} answers</span>
                </span>
                <ScoreStrip scores={sig?.scores ?? []} />
                <span className="rv-row-flags">
                  {sig?.flagged ? (
                    <span className="rv-flag">{sig.flagged} flagged</span>
                  ) : (
                    <span className="rv-dim">{sig?.scored ? "Nothing flagged" : "Too short to score"}</span>
                  )}
                </span>
                <span className="rv-row-score">
                  {peak === null ? (
                    <span className="rv-pill rv-pill-wait">–</span>
                  ) : (
                    <ScorePill score={peak} band={bandOf(peak)} />
                  )}
                </span>
                {s.status === "active" && <span className="rv-livebadge">Live</span>}
                <span className="rv-row-go" aria-hidden="true">→</span>
              </a>
            );
          })}
        </section>
      )}
    </>
  );
}

function Stat({ label, value, accent }: { label: string; value: number | string; accent?: Band }) {
  return (
    <div className={`rv-stat ${accent ? `rv-stat-${accent}` : ""}`}>
      <span>{label}</span>
      <strong>{value}</strong>
    </div>
  );
}

// ------------------------------------------------------------------ video findings

const VIDEO_TONE: Record<string, string> = {
  suggest_followup: "rv-vstatus-ask",
  no_pattern: "rv-vstatus-none",
  insufficient_evidence: "rv-vstatus-na",
};

/**
 * Attach a post-interview video analysis (analyze_video.py JSON) to this stopped session and show
 * what the helper stored. Video findings are a separate source: they never change live scores.
 */
function VideoFindings({ sessionId, active }: { sessionId: string; active: boolean }) {
  const [items, setItems] = useState<TimelineItem[] | null>(null);
  const [offset, setOffset] = useState("");
  const [busy, setBusy] = useState(false);
  const [notice, setNotice] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);

  const load = useCallback(async () => {
    try {
      setItems((await api.timeline(sessionId)).items);
    } catch (e) {
      setError(e instanceof LiveApiError ? e.message : String(e));
    }
  }, [sessionId]);

  useEffect(() => {
    if (!active) void load();
  }, [active, load]);

  const onFile = async (file: File | undefined) => {
    if (!file) return;
    setBusy(true);
    setNotice(null);
    setError(null);
    try {
      const payload: unknown = JSON.parse(await file.text());
      importAnalysis(payload, file.name); // same checks as the sample-dashboard import, before sending
      const out = await api.importVideo(sessionId, payload, parseOffset(offset));
      setNotice(
        `Attached ${out.imported} items from recording ${out.recording_id}. ` +
          (out.aligned
            ? "Placed on session time using your offset."
            : "No offset: times are recording time and marked unaligned."),
      );
      await load();
    } catch (e) {
      setError(
        e instanceof AnalysisImportError
          ? `Not a valid video analysis: ${e.message}`
          : e instanceof SyntaxError
            ? "Not a valid video analysis: the file is not JSON."
            : e instanceof LiveApiError || e instanceof Error
              ? e.message
              : String(e),
      );
    } finally {
      setBusy(false);
    }
  };

  const summary = useMemo(() => videoSummaryOf(items), [items]);

  return (
    <section className="rv-card rv-video">
      <div className="rv-card-head">
        <h2>Recorded video analysis</h2>
        {summary && (
          <span className="rv-dim">
            {summary.counts.suggest_followup} suggest follow-up · {summary.counts.no_pattern} no pattern ·{" "}
            {summary.counts.insufficient_evidence} insufficient evidence · {summary.events} video events
          </span>
        )}
      </div>
      <p className="rv-dim rv-small">
        Attach the JSON from <code>experiments/fusion/analyze_video.py</code>. It adds a follow-up status per
        answer from timing, head and gaze; it is not a score and does not change the live results.
      </p>
      <div className="rv-video-import">
        <label className="rv-video-offset">
          Offset seconds (optional)
          <input
            type="number"
            step="0.1"
            value={offset}
            placeholder="unknown"
            disabled={active || busy}
            onChange={(e) => setOffset(e.target.value)}
            title="Session time = recording time + offset. Leave empty if unknown."
          />
        </label>
        <label className={`rv-btn ${active || busy ? "rv-btn-disabled" : ""}`}>
          {busy ? "Importing…" : summary ? "Replace video analysis" : "Import video analysis"}
          <input
            type="file"
            accept="application/json,.json"
            hidden
            disabled={active || busy}
            onChange={(e) => {
              void onFile(e.target.files?.[0]);
              e.target.value = "";
            }}
          />
        </label>
        {active && <span className="rv-dim rv-small">Stop listening first; video findings attach to a stopped interview.</span>}
      </div>
      {notice && <p className="rv-video-notice">{notice}</p>}
      {error && <p className="rv-video-error">{error}</p>}
      {summary && (
        <>
          {summary.unaligned && (
            <p className="rv-dim rv-small">
              Times below are recording time ({summary.recordings.join(", ")}), not aligned to this session.
            </p>
          )}
          <ol className="rv-video-list">
            {summary.findings.map((f) => (
              <li key={f.questionId} className="rv-video-item">
                <header>
                  <span className={`rv-vstatus ${VIDEO_TONE[f.status]}`}>{f.statusLabel}</span>
                  <strong>{f.questionText ?? f.questionId}</strong>
                  {f.start !== null && (
                    <span className="rv-mono rv-dim">
                      {fmtClock(f.start)}
                      {f.end !== null ? `–${fmtClock(f.end)}` : ""}
                    </span>
                  )}
                </header>
                <ul className="rv-video-conds">
                  {f.conditions.map((c) => (
                    <li key={c.name} className={`rv-vcond rv-vcond-${c.status}`}>
                      <b>{c.label}</b>
                      {!c.required && <span className="rv-dim"> (context only)</span>}: {c.explanation}
                    </li>
                  ))}
                </ul>
                {f.brief && (
                  <div className="rv-followups">
                    <p className="rv-kicker">Reviewer brief</p>
                    {f.brief.summary && <p>{f.brief.summary}</p>}
                    {f.brief.questions.map((q) => (
                      <p key={q} className="rv-fq">
                        {q}
                      </p>
                    ))}
                  </div>
                )}
              </li>
            ))}
          </ol>
        </>
      )}
    </section>
  );
}

// ------------------------------------------------------------------ session page

function SessionPage({ id, onConnected }: { id: string; onConnected: (c: boolean) => void }) {
  const [session, setSession] = useState<ReviewSession | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [confirming, setConfirming] = useState(false);
  const { notes, update } = useNotes(id);
  const cards = useRef<Record<number, HTMLElement | null>>({});

  useEffect(() => {
    let live = true;
    let timer: number | undefined;
    const load = () =>
      api
        .get(id)
        .then((s) => {
          if (!live) return;
          setSession(s as ReviewSession);
          setError(null);
          onConnected(true);
          if (s.status === "active") timer = window.setTimeout(load, 3000);
        })
        .catch((e: unknown) => {
          if (!live) return;
          setError(e instanceof LiveApiError ? e.message : String(e));
          onConnected(false);
        });
    void load();
    return () => {
      live = false;
      window.clearTimeout(timer);
    };
  }, [id, onConnected]);

  if (error && !session) return <ErrorState error={error} />;
  if (!session) return <section className="rv-card rv-loading">Loading interview…</section>;

  const answers = session.answers ?? [];
  const signals = session.signal_score?.answers ?? [];
  const peak = peakOf(session);
  const base = baselineOf(answers);
  const insights = insightsFor(session);
  const segments = session.transcript_segments as LiveSegment[];
  const flaggedWindows = signals
    .filter((s) => s.status === "scored" && (s.score ?? 0) >= FOLLOWUP_MIN_SCORE)
    .map((s) => [s.start_seconds, s.end_seconds] as const);

  const scrollTo = (i: number) => cards.current[i]?.scrollIntoView({ behavior: "smooth", block: "start" });

  const exportJson = () => {
    const blob = new Blob([JSON.stringify({ session, reviewer_notes: notes }, null, 2)], { type: "application/json" });
    const a = document.createElement("a");
    a.href = URL.createObjectURL(blob);
    a.download = `interview-${session.session_id.slice(0, 8)}.json`;
    a.click();
    URL.revokeObjectURL(a.href);
  };

  const remove = async () => {
    try {
      await api.remove(session.session_id);
      localStorage.removeItem(`rv-notes:${session.session_id}`);
      location.hash = "#/live";
    } catch (e) {
      setError(e instanceof LiveApiError ? e.message : String(e));
      setConfirming(false);
    }
  };

  return (
    <>
      <a className="rv-back" href="#/live">← All interviews</a>
      <section className="rv-head">
        <div>
          <p className="rv-kicker">
            Interview · <span className="rv-mono">{session.session_id.slice(0, 8)}</span>
            {session.status === "active" && <span className="rv-livebadge">Live</span>}
          </p>
          <h1>{fmtDate(session.created_at)}</h1>
          <p className="rv-lede">
            {fmtDuration(session.session_audio_seconds)} · {answers.length} answers · {segments.length} transcript lines
          </p>
        </div>
        <div className="rv-head-actions">
          <button type="button" className="rv-btn" onClick={exportJson}>
            Export
          </button>
          {confirming ? (
            <>
              <button type="button" className="rv-btn rv-btn-danger" onClick={() => void remove()}>
                Delete permanently
              </button>
              <button type="button" className="rv-btn" onClick={() => setConfirming(false)}>
                Cancel
              </button>
            </>
          ) : (
            <button
              type="button"
              className="rv-btn rv-btn-ghost"
              disabled={session.status === "active"}
              title={session.status === "active" ? "Stop listening before deleting" : undefined}
              onClick={() => setConfirming(true)}
            >
              Delete
            </button>
          )}
        </div>
      </section>

      <section className="rv-grid-2">
        <div className="rv-card rv-peak">
          <ScoreRing score={peak?.score ?? null} band={peak?.band} />
          <div>
            <p className="rv-kicker">Highest score</p>
            <h2>{peak ? `Answer ${peak.answer_index + 1}` : "Not scored yet"}</h2>
            {peak && <ScorePill score={peak.score} band={peak.band} />}
            {peak && (
              <button type="button" className="rv-link" onClick={() => scrollTo(peak.answer_index)}>
                Jump to answer →
              </button>
            )}
          </div>
        </div>
        <div className="rv-card rv-insights">
          <p className="rv-kicker">Analysis</p>
          <ul>
            {insights.map((ins, k) => (
              <li key={k} className={`rv-ins rv-ins-${ins.tone}`}>
                <i aria-hidden="true" />
                {ins.answerIndex !== undefined ? (
                  <button type="button" className="rv-ins-link" onClick={() => scrollTo(ins.answerIndex!)}>
                    {ins.text}
                  </button>
                ) : (
                  <span>{ins.text}</span>
                )}
              </li>
            ))}
          </ul>
        </div>
      </section>

      <section className="rv-card">
        <div className="rv-card-head">
          <h2>Score per answer</h2>
          <span className="rv-legend">
            <span><i className="rv-sw rv-sw-low" />0–3 low</span>
            <span><i className="rv-sw rv-sw-second_look" />4–5 second look</span>
            <span><i className="rv-sw rv-sw-high" />6–9 high</span>
            <span><i className="rv-sw rv-sw-wait" />baseline</span>
          </span>
        </div>
        {signals.length ? (
          <ScoreTimeline signals={signals} answers={answers} onPick={scrollTo} />
        ) : (
          <p className="rv-dim">No answers detected yet.</p>
        )}
      </section>

      <section className="rv-card">
        <div className="rv-card-head">
          <h2>This candidate's usual delivery</h2>
          <span className="rv-dim">Median of {base.answers} answers</span>
        </div>
        <div className="rv-baseline">
          <Stat label="Speaking speed" value={`${fmtNumber(base.wpm)} wpm`} />
          <Stat label="Long pauses" value={`${fmtNumber(base.pausesPer100)} / 100 words`} />
          <Stat label="Filler words" value={`${fmtNumber(base.fillersPer100)} / 100 words`} />
          <div className="rv-stat rv-stat-spark">
            <span>Speed across answers</span>
            <Sparkline values={answers.map((a) => a.measurements.words_per_minute)} />
          </div>
        </div>
      </section>

      <h2 className="rv-section-title">Answers</h2>
      <section className="rv-answers">
        {answers.map((a) => {
          const sig = signals.find((s) => s.answer_index === a.index);
          const feats = a.measurements.self_comparison.features ?? {};
          const flagged = sig?.status === "scored" && (sig.score ?? 0) >= FOLLOWUP_MIN_SCORE;
          const reasons = flagged ? (sig?.contributions ?? []).filter((c) => c.strength >= MIN_REASON_STRENGTH) : [];
          return (
            <article
              key={a.index}
              ref={(el) => {
                cards.current[a.index] = el;
              }}
              className={`rv-card rv-answer rv-answer-${sig?.band ?? "wait"}`}
            >
              <header>
                <div>
                  <h3>Answer {a.index + 1}</h3>
                  <span className="rv-mono rv-dim">
                    {fmtClock(a.start_seconds)}–{fmtClock(a.end_seconds)} · {a.word_count} words
                  </span>
                </div>
                <ScorePill score={sig?.status === "scored" ? sig.score : undefined} band={sig?.band} />
              </header>
              <div className="rv-answer-body">
                <blockquote>{a.text}</blockquote>
                <div className="rv-answer-side">
                  <CompareBar
                    label="Speaking speed"
                    unit="wpm"
                    value={a.measurements.words_per_minute}
                    usual={feats.words_per_minute?.self_median ?? null}
                  />
                  <CompareBar
                    label="Long pauses"
                    unit="/100w"
                    value={a.measurements.long_pauses_per_100_words}
                    usual={feats.long_pauses_per_100_words?.self_median ?? null}
                  />
                  <CompareBar
                    label="Filler words"
                    unit="/100w"
                    value={a.measurements.filler_rate_per_100_words}
                    usual={feats.filler_rate_per_100_words?.self_median ?? null}
                  />
                  {sig?.status !== "scored" && (
                    <p className="rv-dim rv-small">Used to learn this candidate's usual delivery; not scored.</p>
                  )}
                </div>
              </div>
              {reasons.length > 0 && (
                <div className="rv-reasons">
                  {reasons.map((c) => (
                    <span key={c.signal} className="rv-reason">
                      {describeContribution(c.signal, c.value, c.self_median)}
                    </span>
                  ))}
                </div>
              )}
              {sig?.followup && (
                <div className="rv-followups">
                  <p className="rv-kicker">Suggested follow-up</p>
                  {sig.followup.questions.map((q) => (
                    <p key={q} className="rv-fq">
                      {q}
                    </p>
                  ))}
                </div>
              )}
              <ReviewNote note={notes[a.index]} onChange={(n) => update(a.index, n)} />
            </article>
          );
        })}
      </section>

      <VideoFindings sessionId={session.session_id} active={session.status === "active" || session.status === "stopping"} />

      <section className="rv-card">
        <div className="rv-card-head">
          <h2>Full transcript</h2>
          <span className="rv-dim">Flagged answers highlighted</span>
        </div>
        {segments.length ? (
          <ol className="rv-transcript">
            {segments.map((seg) => {
              const hot = flaggedWindows.some(([s, e]) => segmentsIn([seg], s, e).length > 0);
              return (
                <li key={seg.id} className={hot ? "rv-hot" : undefined}>
                  <span className="rv-mono rv-dim">{fmtClock(seg.start_seconds)}</span>
                  <span>{seg.text}</span>
                </li>
              );
            })}
          </ol>
        ) : (
          <p className="rv-dim">No transcript yet.</p>
        )}
      </section>
    </>
  );
}

// ------------------------------------------------------------------ root

export default function ReviewApp() {
  const route = useRoute();
  const [connected, setConnected] = useState<boolean | null>(null);
  const [count, setCount] = useState<number | null>(null);
  const onConnected = useCallback((c: boolean) => setConnected(c), []);
  useEffect(() => {
    document.title = "Techstra | Live interviews";
  }, []);
  return (
    <Shell
      connected={connected}
      count={count}
      crumb={route.page === "session" ? "Interview review" : "Live interviews"}
    >
      {route.page === "session" ? (
        <SessionPage key={route.id} id={route.id} onConnected={onConnected} />
      ) : (
        <ListPage onConnected={onConnected} onCount={setCount} />
      )}
    </Shell>
  );
}
