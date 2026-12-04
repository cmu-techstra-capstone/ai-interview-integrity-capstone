import { useState } from "react";
import { bridgeLiveSessionDelete, bridgeOpenDashboard } from "../live/captureBridge";

type Props = {
  sessionId: string | null;
  /** Links show only once listening has stopped. */
  capturing: boolean;
  onDeleted?: () => void;
};

/** After a session: open it in the review dashboard, or delete its saved transcript. */
export function SessionLinks({ sessionId, capturing, onDeleted }: Props) {
  const [confirming, setConfirming] = useState(false);
  const [message, setMessage] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);

  if (!sessionId || capturing) return null;

  const openDashboard = async () => {
    setMessage(null);
    const res = await bridgeOpenDashboard(sessionId);
    if (!res.ok) setMessage(res.error.message);
  };

  const remove = async () => {
    setBusy(true);
    setMessage(null);
    const res = await bridgeLiveSessionDelete(sessionId);
    setBusy(false);
    setConfirming(false);
    if (res.ok) onDeleted?.();
    else setMessage(res.error.message);
  };

  return (
    <div className="ii-session-links">
      {!confirming ? (
        <>
          <button type="button" className="ii-link-btn" onClick={() => void openDashboard()}>
            Open in dashboard
          </button>
          <span aria-hidden="true">·</span>
          <button type="button" className="ii-link-btn ii-link-danger" onClick={() => setConfirming(true)}>
            Delete this session
          </button>
        </>
      ) : (
        <>
          <span className="ii-meta">Delete the saved transcript permanently?</span>
          <button type="button" className="ii-link-btn ii-link-danger" disabled={busy} onClick={() => void remove()}>
            Delete
          </button>
          <button type="button" className="ii-link-btn" disabled={busy} onClick={() => setConfirming(false)}>
            Cancel
          </button>
        </>
      )}
      {message && (
        <p className="ii-status-error" role="alert">
          {message}
        </p>
      )}
    </div>
  );
}
