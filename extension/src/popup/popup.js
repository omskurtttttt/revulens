/**
 * RevuLens popup controller.
 * Triggers the content script on the active tab and reports backend health.
 */

const checkBtn = /** @type {HTMLButtonElement} */ (document.getElementById("check-btn"));
const optionsBtn = /** @type {HTMLButtonElement} */ (document.getElementById("options-btn"));
const statusEl = /** @type {HTMLElement} */ (document.getElementById("status"));

function setStatus(text) {
  statusEl.textContent = text;
}

checkBtn.addEventListener("click", async () => {
  setStatus("Checking selection...");
  try {
    const [tab] = await chrome.tabs.query({ active: true, currentWindow: true });
    if (!tab || typeof tab.id !== "number") {
      setStatus("No active tab found.");
      return;
    }
    await chrome.tabs.sendMessage(tab.id, { type: "REVULENS_RUN_CHECK" });
    setStatus("Sent to page overlay.");
  } catch {
    setStatus("Open a supported Shopee, Lazada, or TikTok Shop page first.");
  }
});

optionsBtn.addEventListener("click", () => {
  if (chrome.runtime.openOptionsPage) {
    chrome.runtime.openOptionsPage();
  }
});

chrome.runtime
  .sendMessage({ type: "REVULENS_HEALTH" })
  .then((resp) => {
    if (resp && resp.ok && resp.data && resp.data.model_loaded) {
      setStatus("Backend connected.");
    } else {
      setStatus("Backend reachable, model not loaded.");
    }
  })
  .catch(() => {
    setStatus("Backend offline.");
  });
