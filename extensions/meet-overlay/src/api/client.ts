/**
 * Typed local API client. Transport-injectable for tests.
 * Does not perform browser media capture.
 */

import type { OfflineAnalysisDocument } from "../types/analysisContract";
import {
  assertLoopbackApiBaseUrl,
  DEFAULT_API_CONFIG,
  isSafeRelativePath,
  type ApiClientConfig,
} from "./config";
import type { LiveApiResult, LiveSessionPayload } from "../types/liveApi";
import type { AnalyzeOfflineRequestPayload, AnalyzeResult, HealthResult } from "./types";

export type FetchLike = typeof fetch;

export type LiveChunkPayload = {
  sequence: number;
  sampleRate: number;
  channels: number;
  encoding: "pcm_s16le";
  pcmBase64: string;
  durationMs: number;
  clientRelStartMs?: number;
};

export class LocalApiClient {
  readonly config: ApiClientConfig;
  private readonly fetchImpl: FetchLike;

  constructor(config: Partial<ApiClientConfig> = {}, fetchImpl?: FetchLike) {
    this.config = { ...DEFAULT_API_CONFIG, ...config };
    // The global fetch must be called with the global object as `this`. Storing the bare
    // function and calling it as `this.fetchImpl(...)` throws "Illegal invocation" in
    // browsers (incl. MV3 service workers), which the catch blocks below then report as
    // "Local API is unreachable" without any request being sent.
    this.fetchImpl = fetchImpl ?? ((input, init) => globalThis.fetch(input, init));
    assertLoopbackApiBaseUrl(this.config.apiBaseUrl, this.config.allowedHosts);
  }

  private url(path: string): string {
    const base = assertLoopbackApiBaseUrl(this.config.apiBaseUrl, this.config.allowedHosts);
    return new URL(path, base).toString();
  }

  private async parseLive(res: Response): Promise<LiveApiResult> {
    const data = (await res.json()) as {
      ok?: boolean;
      live?: LiveSessionPayload;
      error?: { code?: string; message?: string };
    };
    if (!res.ok || data.ok === false) {
      return {
        ok: false,
        error: {
          code: data.error?.code || "live_failed",
          message: data.error?.message || `Live request failed (${res.status})`,
        },
        live: data.live,
      };
    }
    if (!data.live?.session_id) {
      return {
        ok: false,
        error: { code: "invalid_response", message: "Live API returned no session payload" },
      };
    }
    return { ok: true, live: data.live };
  }

  async liveStart(
    payload: { consentConfirmed: boolean; meetTabConfirmed: boolean; stt?: string },
    signal?: AbortSignal,
  ): Promise<LiveApiResult> {
    try {
      const res = await this.fetchImpl(this.url("/v1/live/sessions"), {
        method: "POST",
        headers: { Accept: "application/json", "Content-Type": "application/json" },
        body: JSON.stringify({
          consent_confirmed: payload.consentConfirmed,
          meet_tab_confirmed: payload.meetTabConfirmed,
          stt: payload.stt || null,
        }),
        signal,
      });
      return await this.parseLive(res);
    } catch (err) {
      if (err instanceof DOMException && err.name === "AbortError") {
        return { ok: false, error: { code: "aborted", message: "Request was cancelled" } };
      }
      return {
        ok: false,
        error: {
          code: "backend_unavailable",
          message: "Local API is unreachable. Is the localhost server running?",
        },
      };
    }
  }

  async liveChunk(
    sessionId: string,
    chunk: LiveChunkPayload,
    signal?: AbortSignal,
  ): Promise<LiveApiResult> {
    try {
      const res = await this.fetchImpl(this.url(`/v1/live/sessions/${encodeURIComponent(sessionId)}/chunks`), {
        method: "POST",
        headers: { Accept: "application/json", "Content-Type": "application/json" },
        body: JSON.stringify({
          sequence: chunk.sequence,
          sample_rate: chunk.sampleRate,
          channels: chunk.channels,
          encoding: chunk.encoding,
          pcm_base64: chunk.pcmBase64,
          duration_ms: chunk.durationMs,
          client_rel_start_ms: chunk.clientRelStartMs ?? null,
        }),
        signal,
      });
      return await this.parseLive(res);
    } catch (err) {
      if (err instanceof DOMException && err.name === "AbortError") {
        return { ok: false, error: { code: "aborted", message: "Request was cancelled" } };
      }
      return {
        ok: false,
        error: {
          code: "backend_unavailable",
          message: "Local API is unreachable during live chunk upload",
        },
      };
    }
  }

  async liveStop(sessionId: string, signal?: AbortSignal): Promise<LiveApiResult> {
    try {
      const res = await this.fetchImpl(this.url(`/v1/live/sessions/${encodeURIComponent(sessionId)}/stop`), {
        method: "POST",
        headers: { Accept: "application/json" },
        signal,
      });
      return await this.parseLive(res);
    } catch (err) {
      if (err instanceof DOMException && err.name === "AbortError") {
        return { ok: false, error: { code: "aborted", message: "Request was cancelled" } };
      }
      return {
        ok: false,
        error: {
          code: "backend_unavailable",
          message: "Local API is unreachable while stopping the live session",
        },
      };
    }
  }

  /** Stored view of a session (same payload the dashboard reads). Works after stop/restart. */
  async liveGet(sessionId: string, signal?: AbortSignal): Promise<LiveApiResult> {
    return this.liveRequest("GET", `/v1/live/sessions/${encodeURIComponent(sessionId)}`, signal);
  }

  /** Anchor baseline learning at the current session-audio time. */
  async liveBaselineStart(sessionId: string, signal?: AbortSignal): Promise<LiveApiResult> {
    return this.liveRequest(
      "POST",
      `/v1/live/sessions/${encodeURIComponent(sessionId)}/baseline/start`,
      signal,
    );
  }

  /** Report that capture was lost. The backend keeps saved results and never resumes capture. */
  async liveInterrupt(sessionId: string, reason: string, signal?: AbortSignal): Promise<LiveApiResult> {
    return this.liveRequest(
      "POST",
      `/v1/live/sessions/${encodeURIComponent(sessionId)}/interrupt`,
      signal,
      { reason },
    );
  }

  async liveDelete(
    sessionId: string,
    signal?: AbortSignal,
  ): Promise<{ ok: true } | { ok: false; error: { code: string; message: string } }> {
    try {
      const res = await this.fetchImpl(this.url(`/v1/live/sessions/${encodeURIComponent(sessionId)}`), {
        method: "DELETE",
        headers: { Accept: "application/json" },
        signal,
      });
      const data = (await res.json()) as { ok?: boolean; error?: { code?: string; message?: string } };
      if (!res.ok || data.ok === false) {
        return {
          ok: false,
          error: {
            code: data.error?.code || "delete_failed",
            message: data.error?.message || `Delete failed (${res.status})`,
          },
        };
      }
      return { ok: true };
    } catch {
      return {
        ok: false,
        error: { code: "backend_unavailable", message: "Local API is unreachable. Nothing was deleted." },
      };
    }
  }

  /** Sessions the backend still lists as capturing (used to reconcile after a service-worker restart). */
  async liveOpenSessionIds(signal?: AbortSignal): Promise<string[] | null> {
    try {
      const res = await this.fetchImpl(this.url("/v1/live/sessions"), {
        method: "GET",
        headers: { Accept: "application/json" },
        signal,
      });
      if (!res.ok) return null;
      const data = (await res.json()) as { sessions?: Array<{ session_id: string; status: string }> };
      return (data.sessions ?? []).filter((s) => s.status === "active").map((s) => s.session_id);
    } catch {
      return null;
    }
  }

  private async liveRequest(
    method: "GET" | "POST",
    path: string,
    signal?: AbortSignal,
    body?: unknown,
  ): Promise<LiveApiResult> {
    try {
      const res = await this.fetchImpl(this.url(path), {
        method,
        headers:
          body === undefined
            ? { Accept: "application/json" }
            : { Accept: "application/json", "Content-Type": "application/json" },
        body: body === undefined ? undefined : JSON.stringify(body),
        signal,
      });
      return await this.parseLive(res);
    } catch (err) {
      if (err instanceof DOMException && err.name === "AbortError") {
        return { ok: false, error: { code: "aborted", message: "Request was cancelled" } };
      }
      return {
        ok: false,
        error: { code: "backend_unavailable", message: "Local API is unreachable. Is the localhost server running?" },
      };
    }
  }

  async health(signal?: AbortSignal): Promise<HealthResult> {
    try {
      const res = await this.fetchImpl(this.url("/health"), {
        method: "GET",
        headers: { Accept: "application/json" },
        signal,
      });
      if (!res.ok) {
        return {
          ok: false,
          error: { code: "backend_unavailable", message: `Health check failed (${res.status})` },
        };
      }
      const data = (await res.json()) as {
        ok?: boolean;
        detection_model?: string;
        recordings_dir_configured?: boolean;
      };
      return {
        ok: true,
        detectionModel: data.detection_model || "unavailable",
        recordingsDirConfigured: Boolean(data.recordings_dir_configured),
      };
    } catch {
      return {
        ok: false,
        error: {
          code: "backend_unavailable",
          message: "Local API is unreachable. Is the localhost server running?",
        },
      };
    }
  }

  async analyzeOffline(
    payload: AnalyzeOfflineRequestPayload,
    signal?: AbortSignal,
  ): Promise<AnalyzeResult> {
    if (!isSafeRelativePath(payload.recordingRelpath)) {
      return {
        ok: false,
        error: {
          code: "validation_error",
          message: "recordingRelpath must be a relative path without '..'",
        },
      };
    }
    if (!isSafeRelativePath(payload.metadataRelpath)) {
      return {
        ok: false,
        error: {
          code: "validation_error",
          message: "metadataRelpath must be a relative path without '..'",
        },
      };
    }
    if (payload.transcriptRelpath && !isSafeRelativePath(payload.transcriptRelpath)) {
      return {
        ok: false,
        error: {
          code: "validation_error",
          message: "transcriptRelpath must be a relative path without '..'",
        },
      };
    }

    const body = {
      recording_relpath: payload.recordingRelpath.trim(),
      metadata_relpath: payload.metadataRelpath.trim(),
      transcript_relpath: payload.transcriptRelpath?.trim() || null,
      stt: payload.stt?.trim() || null,
    };

    try {
      const res = await this.fetchImpl(this.url("/v1/analyze-offline"), {
        method: "POST",
        headers: { Accept: "application/json", "Content-Type": "application/json" },
        body: JSON.stringify(body),
        signal,
      });
      const data = (await res.json()) as {
        ok?: boolean;
        analysis?: OfflineAnalysisDocument;
        error?: { code?: string; message?: string };
      };

      if (res.status === 422 && data.analysis) {
        return {
          ok: false,
          error: {
            code: data.error?.code || "processing_failed",
            message: data.error?.message || "Offline processing failed",
          },
          analysis: data.analysis,
        };
      }

      if (!res.ok || data.ok === false) {
        return {
          ok: false,
          error: {
            code: data.error?.code || "analysis_failed",
            message: data.error?.message || `Request failed (${res.status})`,
          },
          analysis: data.analysis,
        };
      }

      if (!data.analysis || data.analysis.schema_version !== "analysis.v1") {
        return {
          ok: false,
          error: {
            code: "invalid_response",
            message: "API returned an unexpected analysis payload",
          },
        };
      }

      return { ok: true, analysis: data.analysis };
    } catch (err) {
      if (err instanceof DOMException && err.name === "AbortError") {
        return {
          ok: false,
          error: { code: "aborted", message: "Request was cancelled" },
        };
      }
      return {
        ok: false,
        error: {
          code: "backend_unavailable",
          message: "Local API is unreachable. Is the localhost server running?",
        },
      };
    }
  }
}
