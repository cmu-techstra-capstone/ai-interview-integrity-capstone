import type { CaptureSnapshot } from "../types/capture";
import {
  analysisPendingText,
  groupResults,
  sessionNotice,
  type LiveResultRow,
  type ResultViewModel,
} from "../live/resultView";
import type { LiveSessionPayload, LiveTranscriptSegment } from "../types/liveApi";
import { LiveSessionActions } from "./LiveSessionActions";
import { SignalGauge } from "./SignalGauge";

/**
 * Meet tab audio is a single mixed stream and nothing in the live path runs
 * diarization, so an unknown speaker must be shown as unattributed rather than
 * silently attributed to the candidate.
 */
function speakerLabel(speaker?: string): string {
  if (!speaker || speaker === "unknown") return "Unattributed speech";
  return speaker;
}

type Props = {
  snapshot: CaptureSnapshot;
  /** Stored backend session (same data as the dashboard); preferred over the in-flight snapshot. */
  stored?: LiveSessionPayload | null;
  storedError?: string | null;
  /** True while a stored-session fetch is in flight. Rendering never waits on it. */
  storedLoading?: boolean;
  expanded?: boolean;
  onDeleted?: () => void;
};

function ResultCard({ vm }: { vm: ResultViewModel }) {
  return (
    <article
      className={`ii-result ii-result-${vm.tone}${vm.stale ? " ii-result-stale" : ""}`}
      aria-label={`${vm.modalityLabel}: ${vm.targetLabel}`}
    >
      <div className="ii-section-head">
        <h3>{vm.targetLabel}</h3>
        <span className={`ii-pill ii-pill-${vm.tone === "ok" ? "ok" : vm.tone === "muted" ? "muted" : "warn"}`}>
          {vm.statusLabel}
        </span>
      </div>
      {vm.staleText && <p className="ii-badge ii-badge-stale">{vm.staleText}</p>}
      {vm.staleReasonText && <p className="ii-meta">{vm.staleReasonText}</p>}
      {vm.fixtureText && <p className="ii-badge ii-badge-fixture">{vm.fixtureText}</p>}
      {/* Contract rule 2: a fixture / non-real-artifact value never appears in the
          ordinary label and score fields. It is shown here, marked as a stand-in. */}
      {vm.standIn && (
        <div className="ii-standin" aria-label="Stand-in value, not a model prediction">
          <p className="ii-badge ii-badge-fixture">{vm.standIn.reason}</p>
          {vm.standIn.labelText && <p className="ii-meta">Stand-in label: {vm.standIn.labelText}</p>}
          {vm.standIn.scoreText && <p className="ii-meta">Stand-in value: {vm.standIn.scoreText}</p>}
        </div>
      )}
      {vm.label && <p className="ii-review-label">Label: {vm.label}</p>}
      {vm.rawScoreText && <p className="ii-meta">Raw output: {vm.rawScoreText}</p>}
      {vm.scoreTypeText && <p className="ii-meta">{vm.scoreTypeText}</p>}
      <p className="ii-notice">{vm.evidence}</p>
      <p className="ii-meta">Model: {vm.modelText}</p>
      <p className="ii-meta">
        {vm.windowText} · {vm.revisionText}
      </p>
      {vm.transcriptSpan && (
        <>
          <p className={vm.transcriptSpan.aligned ? "ii-meta" : "ii-status-warn"}>
            {vm.transcriptSpan.note}
          </p>
          {vm.transcriptSpan.aligned && vm.transcriptSpan.text && (
            <p className="ii-notice">Transcript in this window: “{vm.transcriptSpan.text}”</p>
          )}
        </>
      )}
      <p className="ii-meta">{vm.scoreNote}</p>
    </article>
  );
}

function ResultGroups({
  results,
  segments,
}: {
  results: LiveResultRow[] | undefined;
  segments: LiveTranscriptSegment[];
}) {
  const groups = groupResults(results, segments);
  if (!groups.length) {
    return <p className="ii-empty">No analysis targets reported by the backend yet.</p>;
  }
  return (
    <>
      {groups.map((g) => (
        <section className="ii-section" key={g.modality} aria-label={`${g.modalityLabel} results`}>
          <div className="ii-section-head">
            <h2>{g.modalityLabel} results</h2>
          </div>
          {g.items.map((vm) => (
            <ResultCard key={vm.key} vm={vm} />
          ))}
        </section>
      ))}
    </>
  );
}

function TranscriptList({
  segments,
  expanded,
}: {
  segments: LiveTranscriptSegment[];
  expanded?: boolean;
}) {
  if (!segments.length) {
    return (
      <p className="ii-empty">
        Waiting for backend transcript updates. Live mode never invents demo words.
      </p>
    );
  }
  return (
    <ul className={`ii-transcript ${expanded ? "ii-transcript-roomy" : ""}`}>
      {segments.map((seg) => (
        <li key={seg.id} className="ii-transcript-item">
          <div className="ii-transcript-meta">
            <span>{speakerLabel(seg.speaker)}</span>
            <span>
              {seg.start_seconds.toFixed(1)}s–{seg.end_seconds.toFixed(1)}s
            </span>
            <span>{seg.is_final ? "final" : "partial"}</span>
          </div>
          <p>{seg.text}</p>
        </li>
      ))}
    </ul>
  );
}

export function LiveResultsPanel({
  snapshot,
  stored,
  storedError,
  storedLoading = false,
  expanded = false,
  onDeleted,
}: Props) {
  const live = stored ?? snapshot.live;
  const notice = sessionNotice(live);
  const segments = live?.transcript_segments || [];
  const warnings = live?.quality_warnings || [];
  const features = live?.audio_feature_summary;
  const pending = analysisPendingText(live, storedLoading);

  return (
    <div className="ii-live-results">
      {pending && (
        <p className="ii-meta" role="status">
          {pending}
        </p>
      )}
      {notice && (
        <p className={notice.tone === "warn" ? "ii-status-warn" : "ii-meta"} role="status">
          {notice.text}
        </p>
      )}
      {storedError && (
        <p className="ii-status-error" role="alert">
          {storedError}
        </p>
      )}
      <SignalGauge signal={live?.signal_score} />

      <section className="ii-section" aria-label="Live transcript">
        <div className="ii-section-head">
          <h2>Live transcript</h2>
          <span className="ii-pill ii-pill-live">
            {live?.stt_status || "no session"}
          </span>
        </div>
        <p className="ii-notice">
          Words below come from the localhost FastAPI live session only. Aditi detector
          remains unavailable.
        </p>
        <TranscriptList segments={segments} expanded={expanded} />
      </section>

      {warnings.length > 0 && (
        <section className="ii-section" aria-label="Quality warnings">
          <div className="ii-section-head">
            <h2>Quality warnings</h2>
          </div>
          <ul className="ii-quality-block">
            {warnings.map((w) => (
              <li key={w.id}>
                <strong>{w.code}</strong>: {w.message}
              </li>
            ))}
          </ul>
        </section>
      )}

      {features && Object.keys(features).length > 0 && (
        <section className="ii-section" aria-label="Audio speech-window evidence">
          <div className="ii-section-head">
            <h2>Audio speech-window evidence</h2>
            <span className="ii-pill ii-pill-muted">Unassigned</span>
          </div>
          <p className="ii-meta">
            Speech seconds: {String(features.speech_seconds ?? "—")} · intervals:{" "}
            {String(features.speech_interval_count ?? "—")} · pauses:{" "}
            {String(features.pause_count ?? "—")}
          </p>
          <p className="ii-notice">
            {String(features.note || "Not mapped to a candidate answer yet.")}
          </p>
        </section>
      )}

      <ResultGroups results={live?.results} segments={segments} />

      <LiveSessionActions
        sessionId={snapshot.reviewSessionId ?? live?.session_id ?? null}
        live={live}
        capturing={snapshot.sessionId != null}
        onDeleted={onDeleted}
      />

      <section className="ii-section" aria-label="Final detector">
        <div className="ii-section-head">
          <h2>Aditi detector</h2>
          <span className="ii-pill ii-pill-muted">model_unavailable</span>
        </div>
        <p className="ii-meta">
          {live?.detection?.message ||
            "Final detector remains unavailable until an approved live contract is integrated."}
        </p>
        <p className="ii-meta">Confidence: unavailable_not_calibrated</p>
      </section>
    </div>
  );
}
