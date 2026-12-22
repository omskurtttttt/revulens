import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";
import { test } from "node:test";

import { createApiClient, fetchJsonWithTimeout } from "../src/lib/api.js";

const contentScriptSource = fs.readFileSync(
  path.resolve("extension/src/content/content_script.js"),
  "utf8",
);
const popupHtml = fs.readFileSync(path.resolve("extension/src/popup/popup.html"), "utf8");

test("content script includes thesis disclaimers, text markers, and no forbidden words", () => {
  assert.ok(contentScriptSource.includes("This is a model prediction, not proof."));
  assert.ok(contentScriptSource.includes("Likely Genuine"));
  assert.ok(contentScriptSource.includes("Potentially Computer-Generated"));
  assert.ok(contentScriptSource.includes("(+CG)"));
  assert.ok(contentScriptSource.includes("(-Gen)"));
  assert.ok(contentScriptSource.includes("Select a review text first"));
  assert.ok(contentScriptSource.includes("Contribute this review"));
  assert.equal(/\bfake\b/i.test(contentScriptSource), false);
  assert.equal(/\bconfirmed\b/i.test(contentScriptSource), false);
});

test("popup includes thesis disclaimer", () => {
  assert.ok(popupHtml.includes("This is a model prediction, not proof."));
});

test("empty selection and over-limit payloads are handled properly by api client", async () => {
  const failingFetch = async (_url, init) => {
    const body = JSON.parse(init.body);
    if (!body.text || !body.text.trim()) {
      return {
        ok: false,
        status: 422,
        async json() {
          return { error: { code: "VALIDATION_ERROR", message: "Review text must not be empty." } };
        },
      };
    }
    return {
      ok: true,
      status: 200,
      async json() {
        return {
          label: "Likely Genuine",
          probability_cg: 0.25,
          confidence: 0.75,
          low_confidence: false,
          model_version: "stub-v0001",
          truncated: body.text.split(/\s+/).length > 5,
          language: "tl",
        };
      },
    };
  };

  const client = createApiClient({ fetchImpl: failingFetch, timeoutMs: 1000 });

  await assert.rejects(
    () => client.classifyReview("   "),
    (err) => err.name === "ApiError" && err.status === 422,
  );

  const truncatedRes = await client.classifyReview("one two three four five six seven");
  assert.equal(truncatedRes.truncated, true);
});

test("backend down throws network error and timeout aborts cleanly", async () => {
  const downFetch = async () => {
    throw new TypeError("fetch failed");
  };
  await assert.rejects(
    () => fetchJsonWithTimeout("http://localhost:8000/classify", { method: "POST" }, 500, downFetch),
    (err) => err instanceof TypeError,
  );

  const slowFetch = (_url, init) =>
    new Promise((_resolve, reject) => {
      init.signal.addEventListener("abort", () => {
        const abortErr = new Error("Aborted");
        abortErr.name = "AbortError";
        reject(abortErr);
      });
    });

  await assert.rejects(
    () => fetchJsonWithTimeout("http://localhost:8000/classify", { method: "POST" }, 25, slowFetch),
    (err) => err.name === "TimeoutError",
  );
});
