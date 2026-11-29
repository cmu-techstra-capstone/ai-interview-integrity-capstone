import { useCallback, useEffect, useRef, useState } from "react";
import type { LiveSessionPayload } from "../types/liveApi";
import { bridgeLiveSessionGet } from "./captureBridge";

const POLL_MS = 2500;

/**
 * Reads the stored backend session (the same data the dashboard shows). While `active`, it polls so
 * results from background analysis appear without waiting for the next audio chunk. After a panel
 * reload it rehydrates from the backend using the session id.
 */
export function useStoredSession(sessionId: string | null, active: boolean) {
  const [stored, setStored] = useState<LiveSessionPayload | null>(null);
  const [error, setError] = useState<string | null>(null);
  const idRef = useRef(sessionId);
  idRef.current = sessionId;

  const refresh = useCallback(async () => {
    const id = idRef.current;
    if (!id) {
      setStored(null);
      setError(null);
      return;
    }
    const res = await bridgeLiveSessionGet(id);
    if (idRef.current !== id) return; // session changed while the request was in flight
    if (res.ok) {
      setStored(res.live);
      setError(null);
    } else if (res.error.code === "session_not_found") {
      setStored(null);
      setError("This session no longer exists (it may have been deleted).");
    } else {
      setError(res.error.message);
    }
  }, []);

  useEffect(() => {
    void refresh();
    if (!sessionId || !active) return;
    const timer = setInterval(() => void refresh(), POLL_MS);
    return () => clearInterval(timer);
  }, [sessionId, active, refresh]);

  const clear = useCallback(() => {
    setStored(null);
    setError(null);
  }, []);

  return { stored, error, refresh, clear };
}
