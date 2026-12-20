/**
 * RevuLens options page controller.
 * Persists backend URL and request timeout in chrome.storage.sync.
 */

import {
  DEFAULT_BACKEND_URL,
  DEFAULT_FETCH_TIMEOUT_MS,
  normalizeBaseUrl,
} from "../lib/api.js";

const urlInput = /** @type {HTMLInputElement} */ (document.getElementById("backend-url"));
const timeoutInput = /** @type {HTMLInputElement} */ (document.getElementById("fetch-timeout"));
const statusEl = /** @type {HTMLElement} */ (document.getElementById("status"));
const form = /** @type {HTMLFormElement} */ (document.getElementById("options-form"));
const resetBtn = /** @type {HTMLButtonElement} */ (document.getElementById("reset-btn"));

function setStatus(message, isError = false) {
  statusEl.textContent = message;
  statusEl.style.color = isError ? "#b91c1c" : "#15803d";
}

async function loadOptions() {
  const stored = await chrome.storage.sync.get(["backendUrl", "fetchTimeoutMs"]);
  urlInput.value = stored.backendUrl || DEFAULT_BACKEND_URL;
  timeoutInput.value = String(
    typeof stored.fetchTimeoutMs === "number" ? stored.fetchTimeoutMs : DEFAULT_FETCH_TIMEOUT_MS,
  );
}

form.addEventListener("submit", async (event) => {
  event.preventDefault();
  const normalizedUrl = normalizeBaseUrl(urlInput.value);
  const timeoutMs = Number.parseInt(timeoutInput.value, 10);

  if (!normalizedUrl.startsWith("http://") && !normalizedUrl.startsWith("https://")) {
    setStatus("Backend URL must start with http:// or https://.", true);
    return;
  }
  if (!Number.isFinite(timeoutMs) || timeoutMs < 1000 || timeoutMs > 60000) {
    setStatus("Timeout must be between 1000 and 60000 milliseconds.", true);
    return;
  }

  await chrome.storage.sync.set({
    backendUrl: normalizedUrl,
    fetchTimeoutMs: timeoutMs,
  });
  urlInput.value = normalizedUrl;
  setStatus("Settings saved.");
});

resetBtn.addEventListener("click", async () => {
  await chrome.storage.sync.set({
    backendUrl: DEFAULT_BACKEND_URL,
    fetchTimeoutMs: DEFAULT_FETCH_TIMEOUT_MS,
  });
  urlInput.value = DEFAULT_BACKEND_URL;
  timeoutInput.value = String(DEFAULT_FETCH_TIMEOUT_MS);
  setStatus("Defaults restored.");
});

loadOptions().catch(() => {
  setStatus("Could not load saved options.", true);
});
