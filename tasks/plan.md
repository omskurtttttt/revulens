# RevuLens Implementation Plan (Thesis 2)

> **Scope & sizing:** Each day is scoped as a **medium-effort** vertical slice (1–3 cohesive files + tests) so an agent running at medium effort can implement, verify (`ruff`, `mypy`, `pytest`), and `git commit` + `git push` cleanly in one session.
> **Collector boundary:** Per `GEMINI.md`, `revulens-collector` is a separate private repository and is **not** built or tested inside `revulens`. Its separate day-by-day plan is in [collector-plan.md](./collector-plan.md) and [collector-todo.md](./collector-todo.md) for use in that repository.

## Workflow Rules (from `GEMINI.md`)
1. **One task per day, then stop to push:** Complete the day's task, run all linters and tests, then `git commit` and `git push` before starting the next day.
2. **Commit messages:** Imperative mood, one logical change each, and **never** include `"day"` or `"task"` in any commit or push message.
3. **No fabricated claims:** Thresholds in `config/acceptance.yaml` (Table 3) are *proposed* until locked after preliminary validation. Never hardcode accuracy or metric claims.
4. **Strict wording:** Always use `"Likely Genuine"` and `"Potentially Computer-Generated"` in user-facing strings; never use `"fake"` or `"confirmed"`.
5. **Architecture boundaries:** `ml/` has no web code, `api/` has no ML logic, `retrain/` calls `ml/` and `eval/`. Test partitions are never read by `train.py` or `retrain/job.py`.
6. **CSV contract stability:** Keep the 6-column collector input contract (`text,rating,category,platform,language,product_id`) stable.

---

## Phase 1: Foundation & Stub End-to-End (Days 1–6)

### Day 1 — Clean prototype and scaffold Python repo layout
- **Goal:** Remove legacy prototype files (`backend/app/services/`, `backend/requirements.txt`, old `notebooks/01_...`–`09_...`, old `tests/`, old `extension/`, `docs/UAT_INSTRUMENT.md`, `demo.html`, `data/README.md`) and create the `GEMINI.md` directory skeleton, `pyproject.toml` (Python 3.11+, FastAPI, Uvicorn, Pydantic v2, PyTorch, Transformers, scikit-learn, SHAP, SQLAlchemy, joblib, pyyaml, pydantic-settings, pytest, ruff, mypy), `.gitignore`, `.env.example`, and `backend/tests/unit/test_smoke.py`.
- **Acceptance:** Directory structure matches `GEMINI.md`; `ruff check .`, `mypy backend`, and `pytest` pass (`test_smoke.py` ensures exit code 0); `.gitignore` excludes `.env`, `backend/models/`, `backend/data/`, `*.db`.
- **Push:** `chore: scaffold thesis repository layout and python toolchain`

### Day 2 — Add default configs, acceptance thresholds, Docker, and CI
- **Goal:** Create `config/default.yaml`, `config/acceptance.yaml` (Table 3 proposed thresholds with lock note), `Dockerfile`, `docker-compose.yml`, and `.github/workflows/ci.yml` (`ruff`, `mypy`, `pytest -m "not slow"`).
- **Acceptance:** YAML configs parse cleanly; CI workflow runs lint, typecheck, and fast tests without network access.
- **Push:** `chore: add default configs, docker setup, and ci workflow`

### Day 3 — Settings loader and privacy-safe logging
- **Goal:** Implement `backend/app/config.py` (pydantic-settings reading `config/default.yaml` + `.env`) and `backend/app/logging_config.py` (never logs request bodies or selected review text), plus `backend/tests/unit/test_config.py`.
- **Acceptance:** Paths, thresholds, `MAX_WORDS`, `USE_STUB`, `low_confidence` band, and model names come strictly from config.
- **Push:** `feat: add settings loader and privacy-safe logging config`

### Day 4 — API schemas and unified error response handler
- **Goal:** Implement `backend/app/api/schemas.py` for `/classify`, `/explain`, `/contribute`, `/health`, `/model-info` and global exception handlers in `backend/app/main.py` returning `{ "error": { "code": "string", "message": "string" } }`, plus `backend/tests/unit/test_schemas.py`.
- **Acceptance:** Empty/whitespace text returns 422; `consent: true` enforced on `/contribute`; labels restricted to `"Likely Genuine"` / `"Potentially Computer-Generated"`.
- **Push:** `feat: add api schemas and unified error response handler`

### Day 5 — Text preprocessing and dataset record schema
- **Goal:** Implement `backend/app/ml/preprocess.py` (lowercase, strip URLs/HTML, strip punctuation, collapse whitespace, `MAX_WORDS` truncation with `truncated` flag, lightweight language tagger) and `backend/app/data/schema.py` (9-column merged schema + 6-column collector input validation), plus unit tests.
- **Acceptance:** Preprocessing matches `GEMINI.md` pipeline order; truncation flag accurate; schema validates `rating`, `label`, `source`, `language`.
- **Push:** `feat: implement text preprocessing and dataset record schema`

### Day 6 — Deterministic stub model and core endpoints
- **Goal:** Implement `backend/app/ml/stub.py` (`USE_STUB=true` deterministic hash-based encoder + classifier), `backend/app/api/routes_health.py` (`GET /health`, `GET /model-info`), `backend/app/api/routes_classify.py` (`POST /classify`), and lifespan startup loading in `main.py`, plus unit and integration tests.
- **Acceptance:** `/health`, `/model-info`, and `/classify` work end to end on the stub without touching disk models or logging request text.
- **Push:** `feat: add stub inference model and classify health endpoints`

> **Checkpoint 1:** Foundation & stub API green (`ruff`, `mypy`, `pytest`).

---

## Phase 2: Frozen Encoder, Pipeline & Evaluation (Days 7–15)

### Day 7 — Frozen Transformer encoder with masked mean pooling
- **Goal:** Implement `backend/app/ml/encoder.py` (load frozen Hugging Face encoder once, `no_grad()`, attention-mask-aware mean pooling, config-driven encoder name defaulting to `distilbert-base-multilingual-cased`), plus fast unit tests (mocked tensors) and `@pytest.mark.slow` HF test.
- **Acceptance:** Padding tokens are excluded from mean pooling; encoder weights remain frozen; fast tests pass offline.
- **Push:** `feat: add frozen transformer encoder with masked mean pooling`

### Day 8 — Synthetic fixture generator
- **Goal:** Implement `backend/scripts/make_fixture.py` generating a small synthetic dataset (both classes, Filipino and Taglish templates for local + English rows for Salminen, all 9 merged schema fields, marked synthetic) and `backend/tests/unit/test_make_fixture.py`.
- **Acceptance:** Script generates deterministic synthetic CSV/parquet fixture in `backend/tests/fixtures/` or `backend/data/` with zero real-world claims.
- **Push:** `feat: add synthetic dataset fixture generator`

### Day 9 — Calibrated SVM pipeline with versioned metadata
- **Goal:** Implement `backend/app/ml/pipeline.py` (`StandardScaler` + `LinearSVC` + `CalibratedClassifierCV(method="sigmoid")`, `fit`/`predict_proba`/`save`/`load` via `joblib` + `metadata.json` storing encoder, `C`, cutoff, low-confidence band, data hash/counts, seeds, git commit, date) + unit/integration tests on the fixture.
- **Acceptance:** Scaler fits on training data only; probability cutoff 0.50 and configurable low-confidence band work end to end.
- **Push:** `feat: add calibrated svm pipeline with versioned metadata`

### Day 10 — TF-IDF baseline and training CLI
- **Goal:** Implement `backend/app/ml/baseline.py` (`TfidfVectorizer(ngram_range=(1, 2))` + `LinearSVC`) and `backend/scripts/train.py` (trains main pipeline or baseline on train split only, never reads test split, saves versioned artifact), plus tests verifying test-split isolation.
- **Acceptance:** `train.py` runs end to end on the synthetic fixture and produces loadable artifacts.
- **Push:** `feat: add tf-idf baseline and training cli script`

> **Checkpoint 2:** Stub and fixture-trained pipelines both train and classify end to end.

### Day 11 — Classification, calibration, and bootstrap CI metrics
- **Goal:** Implement `backend/app/eval/metrics.py` (per-class P/R/F1, macro-F1, language-specific macro-F1, accuracy, Brier score, ECE, and bootstrap 95% CIs) + unit tests verified against hand-computed cases.
- **Acceptance:** Every metric matches hand-calculated values within floating-point tolerance.
- **Push:** `feat: add classification, calibration, and bootstrap metrics`

### Day 12 — Latency benchmark and evaluation report script
- **Goal:** Implement `backend/app/eval/latency.py` (median and p95 latency), `backend/app/eval/report.py` (JSON + markdown report writer), and `backend/scripts/evaluate.py`, plus unit tests.
- **Acceptance:** Evaluation script runs on the fixture model and emits structured JSON/markdown reports without hardcoded thesis claims.
- **Push:** `feat: add latency benchmark and evaluation report script`

### Day 13 — English benchmark and local dataset loaders
- **Goal:** Implement `backend/app/data/loaders.py` for Salminen et al. (`category, rating, label, text_` -> `text`, `OR`->0, `CG`->1) and local researcher CSVs (`text,rating,category,platform,language,product_id` -> `label=0`, `source=collected`, plus generated rows with `label=1`, `source=generated`, `batch_id`, matching `product_id`, shuffled merged output), plus tiny-sample tests.
- **Acceptance:** Real CSV formats drop in without code changes; 6-column collector contract preserved; incomplete/truncated CG handling helper included.
- **Push:** `feat: add english benchmark and local dataset loaders`

### Day 14 — Dataset deduplication and quality checks
- **Goal:** Implement `backend/app/data/dedup.py` (exact + near-duplicate detection) and `backend/app/data/quality_checks.py` (language check, PII patterns, off-topic/empty checks), plus unit tests.
- **Acceptance:** Duplicates and PII-containing rows are flagged cleanly with explicit reasons.
- **Push:** `feat: add dataset deduplication and quality checks`

### Day 15 — Grouped stratified splitter and leakage tests
- **Goal:** Implement `backend/app/data/splits.py` (80:10:10 train/val/test stratified by class and language, grouped by `product_id` / source / near-duplicate cluster) and leakage tests proving no group spans two partitions.
- **Acceptance:** Group isolation and class/language stratification hold across all splits.
- **Push:** `feat: add grouped stratified splitter and leakage tests`

> **Checkpoint 3:** Full data pipeline, training, evaluation, and leakage tests pass.

---

## Phase 3: SHAP Explainability & MV3 Extension (Days 16–18)

### Day 16 — Word-level SHAP explainer and `/explain` endpoint
- **Goal:** Implement `backend/app/ml/explain.py` (SHAP with text masker over full text-to-probability function, works with stub and real pipeline) and `backend/app/api/routes_explain.py` (`POST /explain`), plus integration tests checking directionality and runtime.
- **Acceptance:** Positive contributions push toward Computer-Generated, negative toward Genuine; `direction_note` and `model_version` match `GEMINI.md`.
- **Push:** `feat: add word-level shap explainer and explain endpoint`

### Day 17 — MV3 extension scaffold, service worker, API client, and options
- **Goal:** Implement `extension/manifest.json` (MV3, minimal permissions: `activeTab`, `scripting`, `storage`, host permissions for Shopee, Lazada, TikTok Shop, backend), `extension/src/lib/api.js` (configurable timeout, `/classify`, `/explain`, `/contribute`), `extension/src/background/service_worker.js`, `extension/src/options/options.html` & `options.js`, plus unit tests.
- **Acceptance:** Backend URL is configurable; API client handles timeouts and HTTP errors cleanly.
- **Push:** `feat: scaffold mv3 extension service worker, api client, and options`

### Day 18 — Selection overlay, SHAP highlights, consent UI, and extension tests
- **Goal:** Implement `extension/src/content/content_script.js`, `extension/src/content/overlay.css`, and `extension/src/popup/popup.html` & `popup.js` showing label (`"Likely Genuine"` / `"Potentially Computer-Generated"`), confidence, word-level directional SHAP highlights with text markers, `"This is a model prediction, not proof."`, over-limit truncation notice, and optional low-confidence `"Contribute this review"` button; add extension tests (empty selection, over-limit text, backend down, timeout).
- **Acceptance:** Extension never freezes the page, never sends data without user click, and passes all extension tests against the stub backend.
- **Push:** `feat: add extension selection overlay, shap highlights, and tests`

> **Checkpoint 4:** End-to-end extension <-> backend `/classify` + `/explain` verified on stub.

---

## Phase 4: Contributions, Registry & Gated Retraining (Days 19–22)

### Day 19 — SQLAlchemy models, session, and pending-data store
- **Goal:** Implement `backend/app/db/models.py` (`contributions`, `model_versions`, `retrain_runs`), `backend/app/db/session.py`, and `backend/app/retrain/pending_store.py` (stores pending contributions with no IP, username, profile, or image fields), plus unit tests.
- **Acceptance:** SQLite persistence works cleanly; no PII/IP metadata columns exist in `contributions`.
- **Push:** `feat: add sqlite persistence models and pending review store`

### Day 20 — Automated screening and `POST /contribute`
- **Goal:** Implement `backend/app/retrain/screening.py` (quality, language, PII, duplicate, provenance checks marking rejected items with reasons) and `backend/app/api/routes_contribute.py` (`POST /contribute`, rejects unless `consent=true`, never trains directly), plus integration tests.
- **Acceptance:** Unconsented requests fail; screened contributions land in pending store with status and reason.
- **Push:** `feat: add contribution screening and consent-gated endpoint`

### Day 21 — Model version registry and Table 3 acceptance gate
- **Goal:** Implement `backend/app/ml/registry.py` (register versions, switch active pointer, rollback) and `backend/app/retrain/gate.py` (reads `config/acceptance.yaml`, evaluates candidate vs previous model with per-metric breakdown and CI drop check), plus unit tests.
- **Acceptance:** Gate passes/fails deterministically on synthetic metric inputs; rollback restores previous active pointer.
- **Push:** `feat: add model version registry and acceptance gate evaluator`

### Day 22 — Retrain trigger, gated retrain job, and rollback tests
- **Goal:** Implement `backend/app/retrain/trigger.py`, `backend/app/retrain/job.py` (merges eligible Genuine-only contributions with existing train data, refits scaler/SVC/calibrator/SHAP with frozen encoder, gates on independent labeled set, logs to `retrain_runs`), and `backend/scripts/retrain.py`, plus pass/fail/rollback integration tests.
- **Acceptance:** Candidate deploys only when gate passes; failed runs keep previous active model and record reasons; test partition is never touched.
- **Push:** `feat: add gated retraining job, trigger, and rollback tests`

> **Checkpoint 5:** Contribution, screening, gating, retraining, and rollback verified end to end.

---

## Phase 5: Documentation, Validation & System Verification (Days 23–25)

### Day 23 — API, retraining, evaluation, and test case documentation
- **Goal:** Write `README.md`, `docs/api.md`, `docs/retraining.md` (explicitly documenting Genuine-only class-balance limitation), `docs/evaluation.md` (SHAP & Table 3 limitations), and `docs/testcases.md` (mapping TC-01 to TC-13 to automated tests or manual steps).
- **Acceptance:** Plain English throughout, zero invented claims, all `GEMINI.md` limitations and open items documented.
- **Push:** `docs: add api, retraining, evaluation, and test case docs`

### Day 24 — Encoder validation comparison and threshold lock helper
- **Goal:** Add validation comparison script/runner comparing `distilbert-base-multilingual-cased`, XLM-RoBERTa, and Tagalog-RoBERTa on the validation split, plus Table 3 lock helper/template for when real datasets arrive.
- **Acceptance:** Runs on the synthetic fixture without touching the test split; outputs side-by-side validation comparison table.
- **Push:** `feat: add validation encoder comparison and threshold lock helper`

### Day 25 — Final system verification (TC-01 to TC-13) and UAT checklist
- **Goal:** Run full fast test suite, latency benchmark check, TC-01–TC-13 traceability verification, and prepare ISO/IEC 25010:2023 & 5-point Likert UAT evaluation checklist in `docs/testcases.md`.
- **Acceptance:** All automated tests, `ruff check .`, and `mypy backend` pass; manual/UAT steps clearly marked pending real data/deployment.
- **Push:** `test: verify system test cases and finalize uat checklist`

---

## Open Items from `GEMINI.md` (ask the researchers before deciding)
1. **Final encoder choice** (decided on validation results).
2. **Word limit (`MAX_WORDS`)** for selected text and **low-confidence band width** around `0.50`.
3. **Minimum eligible data size** that triggers retraining.
4. **Backend hosting** for the final demo.
5. **LLM and prompt set** used to generate the local computer-generated reviews.
