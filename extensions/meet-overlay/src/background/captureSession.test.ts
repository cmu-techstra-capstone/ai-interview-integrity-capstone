import { describe, expect, it } from "vitest";
import { CaptureStatus } from "../types/capture";
import {
  beginStart,
  createCaptureSession,
  isCaptureActive,
  markCapturing,
  markError,
  markFromLivePayload,
  markInterrupted,
  markPermissionDenied,
  markStopped,
} from "./captureSession";

describe("captureSession state machine", () => {
  it("starts idle/stopped with no active stream", () => {
    const session = createCaptureSession();
    expect(session.snapshot.status).toBe(CaptureStatus.STOPPED);
    expect(session.snapshot.hasActiveStream).toBe(false);
    expect(isCaptureActive(session)).toBe(false);
  });

  it("rejects duplicate start while starting or capturing", () => {
    const base = createCaptureSession();
    const started = beginStart(base, 42);
    expect(started.ok).toBe(true);
    if (!started.ok) return;

    const dupWhileStarting = beginStart(started.session, 99);
    expect(dupWhileStarting.ok).toBe(false);

    const capturing = markCapturing(started.session, { sessionId: "abc" });
    const dupWhileCapturing = beginStart(capturing, 7);
    expect(dupWhileCapturing.ok).toBe(false);
  });

  it("transitions through capturing then stopped", () => {
    const started = beginStart(createCaptureSession(), 5);
    expect(started.ok).toBe(true);
    if (!started.ok) return;

    const capturing = markCapturing(started.session, {
      sessionId: "sess-1",
      startedAt: 1_700_000_000_000,
    });
    expect(capturing.snapshot.status).toBe(CaptureStatus.CAPTURING);
    expect(capturing.snapshot.hasActiveStream).toBe(true);
    expect(capturing.snapshot.sessionId).toBe("sess-1");

    const stopped = markStopped(capturing, "stopped by test");
    expect(stopped.snapshot.status).toBe(CaptureStatus.STOPPED);
    expect(stopped.snapshot.hasActiveStream).toBe(false);
    expect(stopped.snapshot.message).toMatch(/stopped by test/);
  });

  it("maps live STT statuses into UI capture statuses", () => {
    const started = beginStart(createCaptureSession(), 3);
    expect(started.ok).toBe(true);
    if (!started.ok) return;
    const capturing = markCapturing(started.session, { sessionId: "s1" });
    const unavailable = markFromLivePayload(capturing, {
      session_id: "s1",
      status: "active",
      stt_status: "unavailable",
      stt_message: "weights missing",
      transcript_segments: [],
    });
    expect(unavailable.snapshot.status).toBe(CaptureStatus.STT_UNAVAILABLE);
  });

  it("records permission denied, interrupted, and error", () => {
    const started = beginStart(createCaptureSession(), 3);
    expect(started.ok).toBe(true);
    if (!started.ok) return;

    const denied = markPermissionDenied(started.session, "denied");
    expect(denied.snapshot.status).toBe(CaptureStatus.PERMISSION_DENIED);

    const interrupted = markInterrupted(started.session, "tab closed");
    expect(interrupted.snapshot.status).toBe(CaptureStatus.INTERRUPTED);

    const errored = markError(started.session, "boom");
    expect(errored.snapshot.status).toBe(CaptureStatus.ERROR);
    expect(errored.snapshot.message).toBe("boom");
  });
});

describe("reviewable sessions (persistence)", () => {
  const id = "3f2b1c9e-8a4d-4c0e-9b1a-1234567890ab";

  function capturing() {
    const started = beginStart(createCaptureSession(), 5);
    if (!started.ok) throw new Error("start failed");
    return markCapturing(started.session, { sessionId: id });
  }

  it("keeps one session id for capture, stop and review", () => {
    const active = capturing();
    expect(active.snapshot.sessionId).toBe(id);
    expect(active.snapshot.reviewSessionId).toBe(id);
    const stopped = markStopped(active);
    expect(stopped.snapshot.sessionId).toBeNull();
    expect(stopped.snapshot.reviewSessionId).toBe(id);
  });

  it("interrupted capture stays reviewable, is not active, and says it was not resumed", () => {
    const interrupted = markInterrupted(capturing(), "Meet tab closed.");
    expect(interrupted.snapshot.status).toBe(CaptureStatus.INTERRUPTED);
    expect(interrupted.snapshot.reviewSessionId).toBe(id);
    expect(interrupted.snapshot.sessionId).toBeNull();
    expect(interrupted.snapshot.hasActiveStream).toBe(false);
    expect(isCaptureActive(interrupted)).toBe(false);
    expect(interrupted.snapshot.message).toMatch(/start a new session/);
  });

  it("starting again after an interruption is an explicit new session", () => {
    const interrupted = markInterrupted(capturing(), "lost");
    const again = beginStart(interrupted, 5);
    expect(again.ok).toBe(true);
    if (!again.ok) return;
    expect(again.session.snapshot.reviewSessionId).toBeNull();
    expect(again.session.snapshot.sessionId).toBeNull();
  });

  it("restart reconciliation can point at the session the backend interrupted", () => {
    const restarted = markInterrupted(createCaptureSession(), "The extension restarted.", {
      reviewSessionId: id,
    });
    expect(restarted.snapshot.reviewSessionId).toBe(id);
    expect(isCaptureActive(restarted)).toBe(false);
  });
});
