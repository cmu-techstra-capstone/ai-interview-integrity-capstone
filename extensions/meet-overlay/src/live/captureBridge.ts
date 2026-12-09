/**
 * Content-script bridge for live tab-audio capture (service worker only).
 * Page context never redeems media streams; capture APIs stay in SW/offscreen.
 */

import type { CaptureSnapshot } from "../types/capture";
import { initialCaptureSnapshot } from "../types/capture";
import { MessageType, type ExtensionResponse } from "../types/messages";
import type { LiveSessionPayload } from "../types/liveApi";

function send<T extends ExtensionResponse>(message: unknown): Promise<T> {
  return new Promise((resolve, reject) => {
    try {
      chrome.runtime.sendMessage(message, (response) => {
        const err = chrome.runtime.lastError;
        if (err) {
          reject(new Error(err.message));
          return;
        }
        resolve(response as T);
      });
    } catch (err) {
      reject(err);
    }
  });
}

function asCaptureResult(res: ExtensionResponse): {
  ok: boolean;
  snapshot: CaptureSnapshot;
  errorMessage: string | null;
} {
  if (res && "ok" in res && res.ok && "kind" in res && res.kind === "capture") {
    return { ok: true, snapshot: res.snapshot, errorMessage: null };
  }
  if (res && "ok" in res && res.ok === false) {
    return {
      ok: false,
      snapshot: res.snapshot ?? initialCaptureSnapshot(),
      errorMessage: res.error.message,
    };
  }
  return {
    ok: false,
    snapshot: initialCaptureSnapshot(),
    errorMessage: "Unexpected capture response",
  };
}

export async function bridgeCaptureStart(consentConfirmed: boolean): Promise<{
  ok: boolean;
  snapshot: CaptureSnapshot;
  errorMessage: string | null;
}> {
  try {
    const res = await send<ExtensionResponse>({
      type: MessageType.CAPTURE_START,
      payload: { consentConfirmed },
    });
    return asCaptureResult(res);
  } catch (err) {
    return {
      ok: false,
      snapshot: initialCaptureSnapshot(),
      errorMessage: err instanceof Error ? err.message : "Could not start capture",
    };
  }
}

export async function bridgeCaptureStop(): Promise<{
  ok: boolean;
  snapshot: CaptureSnapshot;
  errorMessage: string | null;
}> {
  try {
    const res = await send<ExtensionResponse>({ type: MessageType.CAPTURE_STOP });
    return asCaptureResult(res);
  } catch (err) {
    return {
      ok: false,
      snapshot: initialCaptureSnapshot(),
      errorMessage: err instanceof Error ? err.message : "Could not stop capture",
    };
  }
}

export async function bridgeCaptureStatus(): Promise<CaptureSnapshot> {
  try {
    const res = await send<ExtensionResponse>({ type: MessageType.CAPTURE_STATUS });
    return asCaptureResult(res).snapshot;
  } catch {
    return initialCaptureSnapshot();
  }
}

type BridgeError = { code: string; message: string };

export async function bridgeLiveSessionGet(
  sessionId: string,
): Promise<{ ok: true; live: LiveSessionPayload } | { ok: false; error: BridgeError }> {
  try {
    const res = await send<ExtensionResponse>({ type: MessageType.LIVE_SESSION_GET, sessionId });
    if (res && "ok" in res && res.ok && "kind" in res && res.kind === "live_session") {
      return { ok: true, live: res.live };
    }
    if (res && "ok" in res && res.ok === false) return { ok: false, error: res.error };
  } catch {
    /* fall through */
  }
  return { ok: false, error: { code: "backend_unavailable", message: "Could not read the stored session" } };
}

export async function bridgeLiveBaselineStart(
  sessionId: string,
): Promise<{ ok: true; live: LiveSessionPayload } | { ok: false; error: BridgeError }> {
  try {
    const res = await send<ExtensionResponse>({
      type: MessageType.LIVE_SESSION_BASELINE_START,
      sessionId,
    });
    if (res && "ok" in res && res.ok && "kind" in res && res.kind === "live_session") {
      return { ok: true, live: res.live };
    }
    if (res && "ok" in res && res.ok === false) return { ok: false, error: res.error };
  } catch {
    /* fall through */
  }
  return {
    ok: false,
    error: { code: "backend_unavailable", message: "Could not start baseline learning" },
  };
}

async function simpleSessionAction(
  type: typeof MessageType.LIVE_SESSION_DELETE | typeof MessageType.OPEN_DASHBOARD,
  sessionId: string,
): Promise<{ ok: true } | { ok: false; error: BridgeError }> {
  try {
    const res = await send<ExtensionResponse>({ type, sessionId });
    if (res && "ok" in res && res.ok) return { ok: true };
    if (res && "ok" in res && res.ok === false) return { ok: false, error: res.error };
  } catch {
    /* fall through */
  }
  return { ok: false, error: { code: "backend_unavailable", message: "Request failed" } };
}

export const bridgeLiveSessionDelete = (sessionId: string) =>
  simpleSessionAction(MessageType.LIVE_SESSION_DELETE, sessionId);
export const bridgeOpenDashboard = (sessionId: string) =>
  simpleSessionAction(MessageType.OPEN_DASHBOARD, sessionId);
