import { useCallback, useEffect, useReducer, useRef } from "react";
import { bridgeLiveSessionGet } from "./captureBridge";
import {
  initialStoredSessionState,
  storedSessionReducer,
} from "./storedSessionState";

const POLL_MS = 2500;

/**
 * Reads the stored backend session (the same data the dashboard shows). While `active`, it polls so
 * results from background analysis appear without waiting for the next audio chunk. After a panel
 * reload it rehydrates from the backend using the session id.
 *
 * State transitions live in `storedSessionState.ts`. A fetch that is slow, or a backend
 * analysis that is still pending, never blocks rendering: `loading` is reported and the
 * payload already stored stays on screen. Only one request is in flight at a time, so a
 * slow backend cannot pile up polls.
 */
export function useStoredSession(sessionId: string | null, active: boolean) {
  const [state, dispatch] = useReducer(storedSessionReducer, initialStoredSessionState);
  const idRef = useRef(sessionId);
  idRef.current = sessionId;
  const busyRef = useRef(false);

  const refresh = useCallback(async () => {
    const id = idRef.current;
    if (!id) {
      dispatch({ type: "cleared" });
      return;
    }
    if (busyRef.current) return; // a poll never queues behind a slow request
    busyRef.current = true;
    dispatch({ type: "fetch_started" });
    try {
      const res = await bridgeLiveSessionGet(id);
      if (idRef.current !== id) {
        dispatch({ type: "fetch_abandoned" }); // session changed while in flight
        return;
      }
      if (res.ok) {
        dispatch({ type: "fetch_succeeded", live: res.live });
      } else {
        dispatch({ type: "fetch_failed", code: res.error.code, message: res.error.message });
      }
    } finally {
      busyRef.current = false;
    }
  }, []);

  useEffect(() => {
    void refresh();
    if (!sessionId || !active) return;
    const timer = setInterval(() => void refresh(), POLL_MS);
    return () => clearInterval(timer);
  }, [sessionId, active, refresh]);

  const clear = useCallback(() => dispatch({ type: "cleared" }), []);

  return { stored: state.stored, error: state.error, loading: state.loading, refresh, clear };
}
