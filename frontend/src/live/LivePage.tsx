import { useCallback, useEffect, useMemo, useState } from "react";
import { importAnalysis, AnalysisImportError } from "../videoAnalysis";
import { logo } from "../logo";
import {
  createLiveApi,
  formatTime,
  groupByModality,
  LiveApiError,
  pendingText,
  retentionLine,
  sessionNotice,
  timelineRows,
  type LiveSession,
  type LiveSessionSummary,
  type Retention,
  type Timeline,
} from "./liveSessions";

const API_BASE = (import.meta.env.VITE_LIVE_API_BASE as string | undefined) ?? "http://127.0.0.1:8765";
const POLL_MS = 3000;

export function readLiveRoute(): { id: string | null } | null {
  const m = location.hash.match(/^#\/live(?:\/([^/?]+))?/);
  return m ? { id: m[1] ? decodeURIComponent(m[1]) : null } : null;
}

const toneFor = (status: string) =>
  status === "active" ? "teal" : status === "interrupted" ? "amber" : "neutral";

function Shell({ children }: { children: React.ReactNode }) {
  return (
    <div className="app-shell">
      <aside className="sidebar">
        <a className="brand brand-v2" href="#/interviews" aria-label="Techstra interviews">
          <img src={logo} alt="Techstra Solutions" />
        </a>
        <nav>
          <a className="nav-item" href="#/interviews">Interviews (sample + imported)</a>
          <a className="nav-item active" href="#/live">Live sessions</a>
        </nav>
      </aside>
      <div className="main-shell">
        <header className="topbar">
          <div>
            <span className="breadcrumb">Techstra</span> › <b>Live sessions</b>
          </div>
          <div className="topbar-right">
            <span className="badge teal"><span className="badge-dot" />Real data from the local backend</span>
          </div>
        </header>
        <main className="live-main">{children}</main>
      </div>
    </div>
  );
}

function useApi() {
  return useMemo(() => createLiveApi(API_BASE), []);
}

const errText = (e: unknown) => (e instanceof LiveApiError || e instanceof Error ? e.message : "Request failed");

export function LiveSessionList() {
  const api = useApi();
  const [sessions, setSessions] = useState<LiveSessionSummary[] | null>(null);
  const [retention, setRetention] = useState<Retention | undefined>();
  const [error, setError] = useState<string | null>(null);

  const load = useCallback(async () => {
    try {
      const d = await api.list();
      setSessions(d.sessions);
      setRetention(d.retention);
      setError(null);
    } catch (e) {
      setError(errText(e));
    }
  }, [api]);
  useEffect(() => {
    void load();
  }, [load]);

  return (
    <Shell>
      <section className="panel">
        <div className="panel-heading"><h3>Live Meet sessions</h3></div>
        <p className="live-note">
          Sessions captured from Google Meet through the floating panel. Demo and sample interviews are
          kept separately on the Interviews page and never appear here.
        </p>
        <p className="live-note">{retentionLine(retention)}</p>
        {error && <p className="live-error" role="alert">{error}</p>}
        {sessions && sessions.length === 0 && !error && (
          <div className="empty">No live sessions stored yet. Start live audio in the Meet panel.</div>
        )}
        {sessions && sessions.length > 0 && (
          <div className="table-wrap">
            <table>
              <thead>
                <tr><th>Session</th><th>Status</th><th>Started</th><th>Audio</th><th>Final segments</th><th>Video findings</th><th /></tr>
              </thead>
              <tbody>
                {sessions.map((s) => (
                  <tr key={s.session_id}>
                    <td><code>{s.session_id.slice(0, 8)}…</code></td>
                    <td><span className={`badge ${toneFor(s.status)}`}><span className="badge-dot" />{s.status}</span></td>
                    <td>{formatTime(s.created_at)}</td>
                    <td>{s.audio_seconds.toFixed(0)}s</td>
                    <td>{s.final_segments}</td>
                    <td>{s.findings_count}</td>
                    <td><a href={`#/live/${encodeURIComponent(s.session_id)}`}>Open</a></td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </section>
    </Shell>
  );
}

export function LiveSessionDetail({ id }: { id: string }) {
  const api = useApi();
  const [session, setSession] = useState<LiveSession | null>(null);
  const [timeline, setTimeline] = useState<Timeline | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [notice, setNotice] = useState<string | null>(null);
  const [confirmDelete, setConfirmDelete] = useState(false);
  const [offset, setOffset] = useState("");
  const [busy, setBusy] = useState(false);
  const [loading, setLoading] = useState(true);

  const load = useCallback(async () => {
    setLoading(true);
    try {
      const [s, t] = await Promise.all([api.get(id), api.timeline(id)]);
      setSession(s);
      setTimeline(t);
      setError(null);
    } catch (e) {
      // A failed refresh keeps whatever is already on screen; it is real stored data.
      setError(errText(e));
    } finally {
      setLoading(false);
    }
  }, [api, id]);

  useEffect(() => {
    setSession(null);
    setTimeline(null);
    setLoading(true);
    void load();
  }, [load]);
  const active = session?.status === "active";
  useEffect(() => {
    if (!active) return;
    const t = setInterval(() => void load(), POLL_MS);
    return () => clearInterval(t);
  }, [active, load]);

  const remove = async () => {
    setBusy(true);
    try {
      await api.remove(id);
      location.hash = "#/live";
    } catch (e) {
      setError(errText(e));
      setConfirmDelete(false);
    } finally {
      setBusy(false);
    }
  };

  const onFile = async (file: File | undefined) => {
    if (!file) return;
    setNotice(null);
    setBusy(true);
    try {
      const payload = JSON.parse(await file.text());
      importAnalysis(payload, file.name); // same validation as the existing post-interview import
      const off = offset.trim() === "" ? null : Number(offset);
      if (off !== null && !Number.isFinite(off)) throw new Error("Offset must be a number of seconds");
      const out = await api.importVideo(id, payload, off);
      setNotice(
        `Attached ${out.imported} video findings from recording ${out.recording_id}. ` +
          (out.aligned
            ? "They are placed using your offset."
            : "No offset given: they stay in recording time and are marked unaligned."),
      );
      await load();
    } catch (e) {
      setNotice(null);
      setError(e instanceof AnalysisImportError ? `Not a valid video analysis: ${e.message}` : errText(e));
    } finally {
      setBusy(false);
    }
  };

  const groups = useMemo(
    () => groupByModality(session?.results ?? [], session?.transcript_segments ?? []),
    [session],
  );
  const rows = useMemo(() => (timeline ? timelineRows(timeline) : []), [timeline]);
  const banner = session ? sessionNotice(session) : null;
  const closed = session ? session.status !== "active" : false;
  const pending = pendingText(session, loading);

  return (
    <Shell>
      <p><a href="#/live">← All live sessions</a></p>
      {error && <p className="live-error" role="alert">{error}</p>}
      {pending && <p className="live-note" role="status">{pending}</p>}
      {!session && !error && loading && <div className="empty">Loading stored session…</div>}
      {session && (
        <>
          <section className="panel">
            <div className="panel-heading">
              <h3>Live session <code>{session.session_id}</code></h3>
              <span className={`badge ${toneFor(session.status)}`}><span className="badge-dot" />{session.status}</span>
            </div>
            <p className="live-note">
              <b>Real session</b> captured {formatTime(session.created_at)} · {session.session_audio_seconds.toFixed(0)}s of audio ·
              transcription: {session.stt_status ?? "n/a"}
            </p>
            {banner && <p className="live-warn" role="status">{banner}</p>}
            <p className="live-note">{retentionLine(session.retention)}</p>
            <div className="live-actions">
              {!confirmDelete ? (
                <button className="secondary" disabled={!closed || busy} onClick={() => setConfirmDelete(true)}
                  title={closed ? undefined : "Stop the session before deleting it"}>Delete session</button>
              ) : (
                <>
                  <button className="primary" disabled={busy} onClick={() => void remove()}>Confirm delete (transcript, evidence, results, video findings)</button>
                  <button className="secondary" disabled={busy} onClick={() => setConfirmDelete(false)}>Cancel</button>
                </>
              )}
            </div>
          </section>

          {groups.map((g) => (
            <section className="panel" key={g.modality}>
              <div className="panel-heading"><h3>{g.label} results</h3></div>
              {g.results.map((r) => (
                <article className={`live-result${r.stale ? " stale" : ""}`} key={r.key}>
                  <div className="live-result-head">
                    <b>{r.target}</b>
                    <span className={`badge ${r.tone}`}><span className="badge-dot" />{r.status}</span>
                  </div>
                  {r.staleText && <p className="live-warn">{r.staleText}</p>}
                  {r.staleReason && <p className="live-note">{r.staleReason}</p>}
                  {r.fixtureText && <p className="live-fixture">{r.fixtureText}</p>}
                  {/* Contract rule 2: a fixture / non-real-artifact value never appears in
                      the ordinary label and score fields; it is marked as a stand-in. */}
                  {r.standIn && (
                    <div className="live-standin">
                      <p className="live-fixture">{r.standIn.reason}</p>
                      {r.standIn.labelText && <p className="live-note">Stand-in label: {r.standIn.labelText}</p>}
                      {r.standIn.scoreText && <p className="live-note">Stand-in value: {r.standIn.scoreText}</p>}
                    </div>
                  )}
                  {r.label && <p>Label: <b>{r.label}</b></p>}
                  {r.rawScore !== null && <p>Raw output: {r.rawScore}</p>}
                  {r.scoreType && <p className="live-note">{r.scoreType}</p>}
                  <p>{r.evidence}</p>
                  <p className="live-note">Model: {r.model} · {r.window} · {r.revision}</p>
                  {r.transcriptSpan && (
                    <>
                      <p className={r.transcriptSpan.aligned ? "live-note" : "live-warn"}>
                        {r.transcriptSpan.note}
                      </p>
                      {r.transcriptSpan.aligned && r.transcriptSpan.text && (
                        <p className="live-note">Transcript in this window: “{r.transcriptSpan.text}”</p>
                      )}
                    </>
                  )}
                  <p className="live-note">{r.scoreNote}</p>
                </article>
              ))}
            </section>
          ))}

          <section className="panel">
            <div className="panel-heading"><h3>Timeline</h3></div>
            {rows.length === 0 ? (
              <div className="empty">Nothing stored for this session yet.</div>
            ) : (
              <div className="table-wrap">
                <table>
                  <thead><tr><th>When</th><th>Source</th><th>Item</th></tr></thead>
                  <tbody>
                    {rows.map((r) => (
                      <tr key={r.key} className={r.isVideo ? "live-video-row" : undefined}>
                        <td>{r.when}{r.unaligned && <span className="live-chip"> recording time · not aligned</span>}</td>
                        <td><span className={`badge ${r.isVideo ? "amber" : "neutral"}`}><span className="badge-dot" />{r.sourceLabel}</span></td>
                        <td>{r.summary}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            )}
          </section>

          <section className="panel">
            <div className="panel-heading"><h3>Attach post-interview video analysis</h3></div>
            <p className="live-note">
              Import the same <code>followup_pattern.v1</code> JSON the Interviews page accepts. Findings are added to this
              timeline as a separate "Video import" source; the original live results above are never changed.
            </p>
            {!closed && <p className="live-warn">Available once the live session has stopped.</p>}
            <label className="live-field">Offset seconds (optional: recording time → session time)
              <input type="number" step="0.1" value={offset} onChange={(e) => setOffset(e.target.value)} placeholder="leave empty if unknown" />
            </label>
            <input type="file" accept="application/json,.json" disabled={!closed || busy}
              onChange={(e) => { void onFile(e.target.files?.[0]); e.target.value = ""; }} />
            {notice && <p className="live-note" role="status">{notice}</p>}
          </section>

          <section className="panel">
            <div className="panel-heading"><h3>Transcript</h3></div>
            {session.transcript_segments.length === 0 ? (
              <div className="empty">No transcript was stored for this session.</div>
            ) : (
              <ul className="live-transcript">
                {session.transcript_segments.map((s) => (
                  <li key={s.id}>
                    <span className="live-note">{s.start_seconds.toFixed(1)}s–{s.end_seconds.toFixed(1)}s · {s.is_final ? "final" : "partial"}</span>
                    <p>{s.text}</p>
                  </li>
                ))}
              </ul>
            )}
          </section>
        </>
      )}
    </Shell>
  );
}

export default function LiveRoute() {
  const route = readLiveRoute();
  if (!route) return null;
  return route.id ? <LiveSessionDetail id={route.id} /> : <LiveSessionList />;
}
