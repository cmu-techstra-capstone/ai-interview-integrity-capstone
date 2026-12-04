/**
 * Pure state machine behind `useStoredSession`.
 *
 * It is a separate module because the panel's whole value depends on staying responsive:
 * the only correct behaviour while a stored-session fetch is slow or a backend analysis is
 * still pending is to keep rendering what is already stored and say a fetch is in flight.
 * Keeping that in a reducer makes it testable without a DOM.
 *
 * Invariants:
 *  - a fetch starting never discards the payload already on screen;
 *  - a failed refresh surfaces the error but keeps the last good payload (it is real stored
 *    data, not a guess) — except for `session_not_found`, where the session is gone;
 *  - a response that arrives after the session changed is dropped, never applied.
 */

import type { LiveSessionPayload } from "../types/liveApi";

export type StoredSessionState = {
  stored: LiveSessionPayload | null;
  error: string | null;
  /** True while a request is in flight. Rendering never waits on it. */
  loading: boolean;
};

export const initialStoredSessionState: StoredSessionState = {
  stored: null,
  error: null,
  loading: false,
};

export type StoredSessionEvent =
  | { type: "fetch_started" }
  /** The in-flight request's session id no longer matches; its response is discarded. */
  | { type: "fetch_abandoned" }
  | { type: "fetch_succeeded"; live: LiveSessionPayload }
  | { type: "fetch_failed"; code: string; message: string }
  /** No session id to read (or the session was deleted from the panel). */
  | { type: "cleared" };

export function storedSessionReducer(
  state: StoredSessionState,
  event: StoredSessionEvent,
): StoredSessionState {
  switch (event.type) {
    case "fetch_started":
      // Keep `stored` so a slow request does not blank the panel.
      return { ...state, loading: true };
    case "fetch_abandoned":
      return { ...state, loading: false };
    case "fetch_succeeded":
      return { stored: event.live, error: null, loading: false };
    case "fetch_failed":
      return event.code === "session_not_found"
        ? {
            stored: null,
            error: "This session no longer exists (it may have been deleted).",
            loading: false,
          }
        : { ...state, error: event.message, loading: false };
    case "cleared":
      return initialStoredSessionState;
    default:
      return state;
  }
}
