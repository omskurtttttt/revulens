import assert from "node:assert/strict";
import { test } from "node:test";

import {
  createApiClient,
  extractApiError,
  fetchJsonWithTimeout,
  normalizeBaseUrl,
} from "../src/lib/api.js";

test("normalizeBaseUrl trims whitespace and trailing slashes", () => {
  assert.equal(normalizeBaseUrl("http://localhost:8000///  "), "http://localhost:8000");
  assert.equal(normalizeBaseUrl(""), "http://localhost:8000");
});

test("extractApiError reads unified backend error envelope", () => {
  const err = extractApiError(
    { error: { code: "VALIDATION_ERROR", message: "Review text must not be empty." } },
    422,
  );
  assert.deepEqual(err, {
    code: "VALIDATION_ERROR",
    message: "Review text must not be empty.",
  });

  const fallback = extractApiError(null, 503);
  assert.deepEqual(fallback, { code: "HTTP_503", message: "Request failed (503)." });
});

test("createApiClient posts classify, explain, and contribute payloads", async () => {
  const calls = [];
  const fakeFetch = async (url, init) => {
    calls.push({ url, method: init.method, body: init.body ? JSON.parse(init.body) : null });
    return {
      ok: true,
      status: 200,
      async json() {
        return { status: "ok" };
      },
    };
  };

  const client = createApiClient({
    baseUrl: "http://localhost:8000/",
    timeoutMs: 2000,
    fetchImpl: fakeFetch,
  });

  await client.classifyReview("Maganda ang item");
  await client.explainReview("Maganda ang item");
  await client.contributeReview("Maganda ang item", "shopee");

  assert.equal(calls.length, 3);
  assert.equal(calls[0].url, "http://localhost:8000/classify");
  assert.equal(calls[1].url, "http://localhost:8000/explain");
  assert.equal(calls[2].url, "http://localhost:8000/contribute");
  assert.equal(calls[2].body.consent, true);
  assert.equal(calls[2].body.source_platform, "shopee");
});

test("fetchJsonWithTimeout throws structured ApiError on HTTP failure", async () => {
  const failingFetch = async () => ({
    ok: false,
    status: 422,
    async json() {
      return { error: { code: "VALIDATION_ERROR", message: "Blank review text." } };
    },
  });

  await assert.rejects(
    () => fetchJsonWithTimeout("http://localhost:8000/classify", { method: "POST" }, 500, failingFetch),
    (err) => err.name === "ApiError" && err.code === "VALIDATION_ERROR" && err.status === 422,
  );
});

test("fetchJsonWithTimeout throws TimeoutError when request exceeds timeout", async () => {
  const hangingFetch = (_url, init) =>
    new Promise((_resolve, reject) => {
      init.signal.addEventListener("abort", () => {
        const abortErr = new Error("Aborted");
        abortErr.name = "AbortError";
        reject(abortErr);
      });
    });

  await assert.rejects(
    () => fetchJsonWithTimeout("http://localhost:8000/classify", { method: "POST" }, 30, hangingFetch),
    (err) => err.name === "TimeoutError" && err.code === "TIMEOUT",
  );
});
