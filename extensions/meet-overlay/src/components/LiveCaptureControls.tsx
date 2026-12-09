import {
  CaptureStatus,
  captureStatusLabel,
  type CaptureSnapshot,
} from "../types/capture";

type Props = {
  consentConfirmed: boolean;
  snapshot: CaptureSnapshot;
  errorMessage: string | null;
  busy: boolean;
  baselineStartedSeconds?: number | null;
  baselineEligibleComplete?: number;
  onConsentChange: (checked: boolean) => void;
  onStart: () => void;
  onStop: () => void;
  onStartBaseline?: () => void;
};

const ACTIVE = new Set<string>([
  CaptureStatus.CAPTURING,
  CaptureStatus.TRANSMITTING,
  CaptureStatus.TRANSCRIBING,
  CaptureStatus.STARTING,
]);
const PROBLEM = new Set<string>([
  CaptureStatus.PERMISSION_DENIED,
  CaptureStatus.ERROR,
  CaptureStatus.BACKEND_DISCONNECTED,
  CaptureStatus.STT_UNAVAILABLE,
  CaptureStatus.INTERRUPTED,
]);

/** Consent + one Start/Stop button. Technical detail lives under "Details". */
export function LiveCaptureControls({
  consentConfirmed,
  snapshot,
  errorMessage,
  busy,
  baselineStartedSeconds = null,
  baselineEligibleComplete = 0,
  onConsentChange,
  onStart,
  onStop,
  onStartBaseline,
}: Props) {
  const active = ACTIVE.has(snapshot.status);
  const problem = PROBLEM.has(snapshot.status);
  const canStart = !busy && !active && consentConfirmed;
  const label = active ? "Listening" : problem ? captureStatusLabel(snapshot.status) : "Not listening";
  const baselineAnchored = baselineStartedSeconds != null;

  return (
    <section className="ii-section ii-capture" aria-label="Live audio">
      <div className="ii-section-head">
        <h2>Interview audio</h2>
        <span
          className={`ii-pill ${active ? "ii-pill-live" : problem ? "ii-pill-warn" : "ii-pill-muted"}`}
          aria-live="polite"
        >
          {active && <span className="ii-live-dot" aria-hidden="true" />}
          {label}
        </span>
      </div>

      {!active && (
        <label className="ii-consent">
          <input
            type="checkbox"
            checked={consentConfirmed}
            disabled={busy}
            onChange={(e) => onConsentChange(e.target.checked)}
          />
          <span>The candidate has consented to this call being analysed.</span>
        </label>
      )}

      {active ? (
        <button type="button" className="ii-danger ii-block-btn" onClick={onStop} disabled={busy}>
          Stop
        </button>
      ) : (
        <button
          type="button"
          className="ii-primary ii-block-btn"
          onClick={onStart}
          disabled={!canStart}
          title={consentConfirmed ? undefined : "Confirm consent first"}
        >
          Start listening
        </button>
      )}

      {active && onStartBaseline && (
        <div className="ii-baseline-controls">
          <button
            type="button"
            className="ii-secondary ii-block-btn"
            onClick={onStartBaseline}
            disabled={busy}
            title="Ignore greetings and mic checks before this moment when learning usual delivery"
          >
            {baselineAnchored ? "Restart baseline from now" : "Start baseline learning"}
          </button>
          <p className="ii-baseline-note">
            {baselineAnchored
              ? `Baseline anchored at ${baselineStartedSeconds?.toFixed(0)}s · ${baselineEligibleComplete} substantive answer(s)`
              : `Auto baseline (skips greetings) · ${baselineEligibleComplete} substantive answer(s)`}
          </p>
        </div>
      )}

      {(errorMessage || (problem && snapshot.message)) && (
        <p className="ii-status-error" role="alert">
          {errorMessage || snapshot.message}
        </p>
      )}
    </section>
  );
}
