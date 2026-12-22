/**
 * RevuLens content script (Manifest V3).
 * Captures user-selected review text, requests /classify then /explain via the service worker,
 * and renders a non-blocking overlay with directional SHAP highlights and text markers.
 */

(() => {
  const OVERLAY_ID = "revulens-overlay";
  const DEFAULT_MAX_WORDS = 256;
  const PREDICTION_DISCLAIMER = "This is a model prediction, not proof.";
  const SHAP_NOTE =
    "Word highlights explain how the model weighted this text, not proof of authenticity.";

  function detectPlatform(hostname) {
    const host = (hostname || "").toLowerCase();
    if (host.includes("shopee")) return "shopee";
    if (host.includes("lazada")) return "lazada";
    if (host.includes("tiktok")) return "tiktok";
    return "other";
  }

  function prepareSelectionText(rawText, maxWords = DEFAULT_MAX_WORDS) {
    const cleaned = (rawText || "").replace(/\s+/g, " ").trim();
    if (!cleaned) {
      return { text: "", truncated: false };
    }
    const words = cleaned.split(" ");
    if (words.length > maxWords) {
      return { text: words.slice(0, maxWords).join(" "), truncated: true };
    }
    return { text: cleaned, truncated: false };
  }

  function removeOverlay() {
    const existing = document.getElementById(OVERLAY_ID);
    if (existing) existing.remove();
  }

  function createOverlayShell(titleText) {
    removeOverlay();
    const container = document.createElement("aside");
    container.id = OVERLAY_ID;
    container.setAttribute("role", "dialog");
    container.setAttribute("aria-label", "RevuLens prediction");

    const header = document.createElement("div");
    header.className = "rvl-header";

    const title = document.createElement("span");
    title.className = "rvl-title";
    title.textContent = titleText;

    const closeBtn = document.createElement("button");
    closeBtn.className = "rvl-close";
    closeBtn.type = "button";
    closeBtn.setAttribute("aria-label", "Close RevuLens overlay");
    closeBtn.textContent = "×";
    closeBtn.addEventListener("click", removeOverlay);

    header.appendChild(title);
    header.appendChild(closeBtn);
    container.appendChild(header);
    document.body.appendChild(container);
    return container;
  }

  function appendDisclaimer(container) {
    const note = document.createElement("div");
    note.className = "rvl-disclaimer";
    note.textContent = PREDICTION_DISCLAIMER;
    container.appendChild(note);
  }

  function showMessage(message, isError = false) {
    const container = createOverlayShell("RevuLens");
    const box = document.createElement("div");
    box.className = isError ? "rvl-error" : "rvl-notice";
    box.textContent = message;
    container.appendChild(box);
    appendDisclaimer(container);
  }

  function renderTokens(container, tokens) {
    const section = document.createElement("div");
    const label = document.createElement("div");
    label.className = "rvl-meta";
    label.textContent = SHAP_NOTE;
    section.appendChild(label);

    const wrap = document.createElement("div");
    wrap.className = "rvl-tokens";

    const maxMag = tokens.reduce(
      (acc, item) => Math.max(acc, Math.abs(Number(item.contribution) || 0)),
      0,
    );

    for (const item of tokens) {
      const value = Number(item.contribution) || 0;
      const ratio = maxMag > 0 ? Math.min(1, Math.abs(value) / maxMag) : 0;
      const alpha = (0.12 + 0.45 * ratio).toFixed(2);

      const chip = document.createElement("span");
      chip.className = "rvl-token";

      const wordSpan = document.createElement("span");
      wordSpan.textContent = String(item.word || "");
      chip.appendChild(wordSpan);

      const marker = document.createElement("span");
      marker.className = "rvl-token-marker";

      if (value > 0) {
        chip.classList.add("rvl-token-cg");
        chip.style.backgroundColor = `rgba(248, 113, 113, ${alpha})`;
        marker.textContent = "(+CG)";
        chip.title = `Pushes toward Computer-Generated (${value.toFixed(4)})`;
      } else if (value < 0) {
        chip.classList.add("rvl-token-genuine");
        chip.style.backgroundColor = `rgba(74, 222, 128, ${alpha})`;
        marker.textContent = "(-Gen)";
        chip.title = `Pushes toward Likely Genuine (${value.toFixed(4)})`;
      } else {
        chip.classList.add("rvl-token-neutral");
        marker.textContent = "(0)";
      }

      chip.appendChild(marker);
      wrap.appendChild(chip);
    }

    section.appendChild(wrap);
    container.appendChild(section);
  }

  function renderContributeSection(container, text) {
    const box = document.createElement("div");
    box.className = "rvl-contribute";

    const label = document.createElement("label");
    const checkbox = document.createElement("input");
    checkbox.type = "checkbox";

    const consentText = document.createElement("span");
    consentText.textContent =
      "I consent to share only this review text to improve future evaluations (no personal info).";

    label.appendChild(checkbox);
    label.appendChild(consentText);

    const button = document.createElement("button");
    button.className = "rvl-contribute-btn";
    button.type = "button";
    button.textContent = "Contribute this review";
    button.disabled = true;

    const statusEl = document.createElement("div");
    statusEl.className = "rvl-status";

    checkbox.addEventListener("change", () => {
      button.disabled = !checkbox.checked;
    });

    button.addEventListener("click", async () => {
      button.disabled = true;
      statusEl.textContent = "Submitting...";
      try {
        const resp = await chrome.runtime.sendMessage({
          type: "REVULENS_CONTRIBUTE",
          text,
          consent: true,
          sourcePlatform: detectPlatform(window.location.hostname),
        });
        if (resp && resp.ok) {
          statusEl.textContent = "Thank you. Review sent for screening.";
        } else {
          statusEl.textContent =
            (resp && resp.error && resp.error.message) || "Could not submit review.";
          button.disabled = !checkbox.checked;
        }
      } catch {
        statusEl.textContent = "Could not reach the RevuLens backend.";
        button.disabled = !checkbox.checked;
      }
    });

    box.appendChild(label);
    box.appendChild(button);
    box.appendChild(statusEl);
    container.appendChild(box);
  }

  async function runCheck() {
    const rawSelection = window.getSelection ? window.getSelection().toString() : "";
    const prepared = prepareSelectionText(rawSelection);
    if (!prepared.text) {
      showMessage("Select a review text first before running RevuLens.", false);
      return;
    }

    const container = createOverlayShell("RevuLens");
    const loading = document.createElement("div");
    loading.className = "rvl-meta";
    loading.textContent = "Checking selected review...";
    container.appendChild(loading);

    if (prepared.truncated) {
      const notice = document.createElement("div");
      notice.className = "rvl-notice";
      notice.textContent = `Selected text exceeded ${DEFAULT_MAX_WORDS} words and was shortened.`;
      container.appendChild(notice);
    }

    let classifyResp;
    try {
      classifyResp = await chrome.runtime.sendMessage({
        type: "REVULENS_CLASSIFY",
        text: prepared.text,
      });
    } catch {
      showMessage("Could not reach the RevuLens backend. Check if it is running.", true);
      return;
    }

    if (!classifyResp || !classifyResp.ok) {
      const msg =
        (classifyResp && classifyResp.error && classifyResp.error.message) ||
        "Classification failed. Please try again.";
      showMessage(msg, true);
      return;
    }

    const data = classifyResp.data;
    loading.remove();

    const badge = document.createElement("div");
    badge.className = "rvl-badge";
    if (data.label === "Potentially Computer-Generated") {
      badge.classList.add("rvl-badge-cg");
    } else {
      badge.classList.add("rvl-badge-genuine");
    }
    badge.textContent = data.label;
    container.appendChild(badge);

    const meta = document.createElement("div");
    meta.className = "rvl-meta";
    const pct = (Number(data.confidence) * 100).toFixed(1);
    meta.textContent = `Confidence: ${pct}% | Model: ${data.model_version}`;
    container.appendChild(meta);

    if (data.truncated && !prepared.truncated) {
      const notice = document.createElement("div");
      notice.className = "rvl-notice";
      notice.textContent = "Selected text was shortened to the backend word limit.";
      container.appendChild(notice);
    }

    const explainStatus = document.createElement("div");
    explainStatus.className = "rvl-meta";
    explainStatus.textContent = "Loading word-level highlights...";
    container.appendChild(explainStatus);

    if (data.low_confidence) {
      renderContributeSection(container, prepared.text);
    }

    appendDisclaimer(container);

    try {
      const explainResp = await chrome.runtime.sendMessage({
        type: "REVULENS_EXPLAIN",
        text: prepared.text,
      });
      explainStatus.remove();
      if (explainResp && explainResp.ok && explainResp.data && Array.isArray(explainResp.data.tokens)) {
        const disclaimerNode = container.querySelector(".rvl-disclaimer");
        const tempHolder = document.createElement("div");
        renderTokens(tempHolder, explainResp.data.tokens);
        if (disclaimerNode) {
          container.insertBefore(tempHolder, disclaimerNode);
        } else {
          container.appendChild(tempHolder);
        }
      } else {
        const warn = document.createElement("div");
        warn.className = "rvl-notice";
        warn.textContent = "Word highlights are unavailable right now.";
        container.insertBefore(warn, container.querySelector(".rvl-disclaimer"));
      }
    } catch {
      explainStatus.textContent = "Word highlights timed out.";
    }
  }

  chrome.runtime.onMessage.addListener((message) => {
    if (message && message.type === "REVULENS_RUN_CHECK") {
      runCheck();
    }
  });
})();
