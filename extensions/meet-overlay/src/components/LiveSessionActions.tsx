import { useState } from "react";
import { bridgeLiveSessionDelete, bridgeOpenDashboard } from "../live/captureBridge";
import { isClosed, retentionText } from "../live/resultView";
import type { LiveSessionPayload } from "../types/liveApi";

type Props = {
  sessionId: string | null;
  live: LiveSessionPayload | null | undefined;
  capturing: boolean;
  onDeleted?: () => void;
};

/** Retention notice, dashboard deep link and session deletion for the stored live session. */
export function LiveSessionActions({ sessionId, live, capturing, onDeleted }: Props) {
  const [confirming, setConfirming] = useState(false);
  const [message, setMessage] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);

  const closed = isClosed(live);

  const openDashboard = async () => {
    if (!sessionId) return;
    setMessage(null);
    const res = await bridgeOpenDashboard(sessionId);
    if (!res.ok) setMessage(res.error.message);
  };

  const remove = async () => {
    if (!sessionId) return;
    setBusy(true);
    setMessage(null);
    const res = await bridgeLiveSessionDelete(sessionId);
    setBusy(false);
    setConfirming(false);
    if (res.ok) {
      onDeleted?.();
    } else {
      setMessage(res.error.message);
    }
  };

  return (
    <section className="ii-section" aria-label="Stored session">
      <div className="ii-section-head">
        <h2>Stored session</h2>
        <span className="ii-pill ii-pill-muted">{live?.origin === "live" || !live?.origin ? "Real session" : live.origin}</span>
      </div>
      <p className="ii-meta">
        {sessionId ? `Session ${sessionId.slice(0, 8)}…` : "No stored session yet. Start live audio to create one."}
      </p>
      <p className="ii-meta">{retentionText(live)}</p>
      {message && (
        <p className="ii-status-error" role="alert">
          {message}
        </p>
      )}
      <div className="ii-btn-row">
        <button
          type="button"
          className="ii-secondary"
          disabled={!sessionId}
          onClick={() => void openDashboard()}
          aria-label="Open this session in the review dashboard"
        >
          Open dashboard
        </button>
        {!confirming ? (
          <button
            type="button"
            className="ii-secondary"
            disabled={!sessionId || !closed || capturing}
            title={closed ? undefined : "Stop the session before deleting it"}
            onClick={() => setConfirming(true)}
          >
            Delete session
          </button>
        ) : (
          <>
            <button type="button" className="ii-danger" disabled={busy} onClick={() => void remove()}>
              Confirm delete
            </button>
            <button type="button" className="ii-secondary" disabled={busy} onClick={() => setConfirming(false)}>
              Cancel
            </button>
          </>
        )}
      </div>
    </section>
  );
}
