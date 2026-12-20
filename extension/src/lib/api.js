/**
 * Plain JavaScript API client for the RevuLens backend.
 * Uses a configurable fetch timeout and returns structured error messages.
 */

export const DEFAULT_BACKEND_URL = "http://localhost:8000";
export const DEFAULT_FETCH_TIMEOUT_MS = 10000;

/**
 * Strip trailing slashes from a base URL string.
 * @param {string} url
 * @returns {string}
 */
export function normalizeBaseUrl(url) {
  const trimmed = (url || DEFAULT_BACKEND_URL).trim();
  return trimmed.replace(/\/+$/, "");
}

/**
 * Extract a short user-facing error message from an API error payload or fallback.
 * @param {unknown} payload
 * @param {number} status
 * @returns {{ code: string, message: string }}
 */
export function extractApiError(payload, status) {
  if (payload && typeof payload === "object" && "error" in payload) {
    const err = /** @type {{ error?: { code?: unknown, message?: unknown } }} */ (payload).error;
    if (err && typeof err === "object") {
      return {
        code: typeof err.code === "string" ? err.code : `HTTP_${status}`,
        message: typeof err.message === "string" ? err.message : `Request failed (${status}).`,
      };
    }
  }
  return {
    code: `HTTP_${status}`,
    message: `Request failed (${status}).`,
  };
}

/**
 * Perform a JSON HTTP request with an AbortController timeout.
 * @param {string} url
 * @param {RequestInit} options
 * @param {number} timeoutMs
 * @param {typeof fetch} fetchImpl
 * @returns {Promise<any>}
 */
export async function fetchJsonWithTimeout(
  url,
  options = {},
  timeoutMs = DEFAULT_FETCH_TIMEOUT_MS,
  fetchImpl = fetch,
) {
  const controller = new AbortController();
  const timerId = setTimeout(() => controller.abort(), timeoutMs);

  try {
    const response = await fetchImpl(url, {
      ...options,
      signal: controller.signal,
      headers: {
        "Content-Type": "application/json",
        ...(options.headers || {}),
      },
    });

    let body = null;
    try {
      body = await response.json();
    } catch {
      body = null;
    }

    if (!response.ok) {
      const apiErr = extractApiError(body, response.status);
      const error = new Error(apiErr.message);
      error.name = "ApiError";
      // @ts-ignore - attach structured code for callers
      error.code = apiErr.code;
      // @ts-ignore - attach HTTP status for callers
      error.status = response.status;
      throw error;
    }

    return body;
  } catch (err) {
    if (err && err.name === "AbortError") {
      const timeoutError = new Error("Request timed out. Please try again.");
      timeoutError.name = "TimeoutError";
      // @ts-ignore - attach structured code
      timeoutError.code = "TIMEOUT";
      throw timeoutError;
    }
    throw err;
  } finally {
    clearTimeout(timerId);
  }
}

/**
 * Create a RevuLens API client bound to a backend URL and timeout.
 * @param {{ baseUrl?: string, timeoutMs?: number, fetchImpl?: typeof fetch }} [config]
 */
export function createApiClient(config = {}) {
  const baseUrl = normalizeBaseUrl(config.baseUrl || DEFAULT_BACKEND_URL);
  const timeoutMs = config.timeoutMs ?? DEFAULT_FETCH_TIMEOUT_MS;
  const fetchImpl = config.fetchImpl || fetch;

  return {
    getHealth() {
      return fetchJsonWithTimeout(`${baseUrl}/health`, { method: "GET" }, timeoutMs, fetchImpl);
    },

    getModelInfo() {
      return fetchJsonWithTimeout(`${baseUrl}/model-info`, { method: "GET" }, timeoutMs, fetchImpl);
    },

    classifyReview(text) {
      return fetchJsonWithTimeout(
        `${baseUrl}/classify`,
        {
          method: "POST",
          body: JSON.stringify({ text }),
        },
        timeoutMs,
        fetchImpl,
      );
    },

    explainReview(text) {
      return fetchJsonWithTimeout(
        `${baseUrl}/explain`,
        {
          method: "POST",
          body: JSON.stringify({ text }),
        },
        timeoutMs,
        fetchImpl,
      );
    },

    contributeReview(text, sourcePlatform = "other") {
      return fetchJsonWithTimeout(
        `${baseUrl}/contribute`,
        {
          method: "POST",
          body: JSON.stringify({
            text,
            consent: true,
            source_platform: sourcePlatform,
          }),
        },
        timeoutMs,
        fetchImpl,
      );
    },
  };
}
