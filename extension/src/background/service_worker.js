/**
 * RevuLens Manifest V3 background service worker.
 * Routes content-script messages to the configured backend API.
 * Never stores review text and never performs any training.
 */

import {
  DEFAULT_BACKEND_URL,
  DEFAULT_FETCH_TIMEOUT_MS,
  createApiClient,
  normalizeBaseUrl,
} from "../lib/api.js";

const STORAGE_KEYS = ["backendUrl", "fetchTimeoutMs"];

async function loadClientConfig() {
  const stored = await chrome.storage.sync.get(STORAGE_KEYS);
  const backendUrl = normalizeBaseUrl(stored.backendUrl || DEFAULT_BACKEND_URL);
  const timeoutMs =
    typeof stored.fetchTimeoutMs === "number" && stored.fetchTimeoutMs > 0
      ? stored.fetchTimeoutMs
      : DEFAULT_FETCH_TIMEOUT_MS;
  return { baseUrl: backendUrl, timeoutMs };
}

function serializeError(err) {
  return {
    code: err && typeof err.code === "string" ? err.code : "NETWORK_ERROR",
    message:
      err && typeof err.message === "string"
        ? err.message
        : "Unable to reach the RevuLens backend.",
  };
}

chrome.runtime.onMessage.addListener((message, _sender, sendResponse) => {
  if (!message || typeof message.type !== "string") {
    return false;
  }

  (async () => {
    const config = await loadClientConfig();
    const client = createApiClient(config);

    if (message.type === "REVULENS_CLASSIFY") {
      const result = await client.classifyReview(message.text);
      sendResponse({ ok: true, data: result });
      return;
    }

    if (message.type === "REVULENS_EXPLAIN") {
      const result = await client.explainReview(message.text);
      sendResponse({ ok: true, data: result });
      return;
    }

    if (message.type === "REVULENS_CONTRIBUTE") {
      if (message.consent !== true) {
        sendResponse({
          ok: false,
          error: { code: "CONSENT_REQUIRED", message: "Explicit consent is required." },
        });
        return;
      }
      const result = await client.contributeReview(message.text, message.sourcePlatform || "other");
      sendResponse({ ok: true, data: result });
      return;
    }

    if (message.type === "REVULENS_HEALTH") {
      const result = await client.getHealth();
      sendResponse({ ok: true, data: result });
      return;
    }

    sendResponse({
      ok: false,
      error: { code: "UNKNOWN_MESSAGE", message: `Unsupported action: ${message.type}` },
    });
  })().catch((err) => {
    sendResponse({ ok: false, error: serializeError(err) });
  });

  // Keep message channel open for async sendResponse.
  return true;
});
