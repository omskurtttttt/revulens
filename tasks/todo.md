# RevuLens Daily Build Checklist

Workflow: Complete **one** task per day (sized for **medium** agent effort), verify with `ruff check .`, `mypy backend`, and `pytest`, then stop to `git commit` and `git push` using an imperative message with **no** `"day"` or `"task"` text. See [plan.md](./plan.md) for full details.

---

## Phase 1: Foundation & Stub End-to-End

- [x] **Day 1** — Clean prototype files and scaffold Thesis 2 layout, `pyproject.toml`, `.gitignore`, `.env.example`, `test_smoke.py`
  - Push: `chore: scaffold thesis repository layout and python toolchain`
- [x] **Day 2** — Add `config/default.yaml`, `config/acceptance.yaml`, `Dockerfile`, `docker-compose.yml`, `.github/workflows/ci.yml`
  - Push: `chore: add default configs, docker setup, and ci workflow`
- [x] **Day 3** — Implement `backend/app/config.py`, `backend/app/logging_config.py`, and unit tests
  - Push: `feat: add settings loader and privacy-safe logging config`
- [ ] **Day 4** — Implement `backend/app/api/schemas.py`, unified error handler in `main.py`, and unit tests
  - Push: `feat: add api schemas and unified error response handler`
- [ ] **Day 5** — Implement `backend/app/ml/preprocess.py`, `backend/app/data/schema.py`, and unit tests
  - Push: `feat: implement text preprocessing and dataset record schema`
- [ ] **Day 6** — Implement `backend/app/ml/stub.py`, `routes_health.py`, `routes_classify.py`, and integration tests
  - Push: `feat: add stub inference model and classify health endpoints`

### Checkpoint 1
- [ ] Foundation & stub API green (`ruff`, `mypy`, `pytest`)

---

## Phase 2: Frozen Encoder, Pipeline & Evaluation

- [ ] **Day 7** — Implement `backend/app/ml/encoder.py` (frozen Transformer + masked mean pooling) and tests
  - Push: `feat: add frozen transformer encoder with masked mean pooling`
- [ ] **Day 8** — Implement `backend/scripts/make_fixture.py` (synthetic dataset) and tests
  - Push: `feat: add synthetic dataset fixture generator`
- [ ] **Day 9** — Implement `backend/app/ml/pipeline.py` (StandardScaler + LinearSVC + Platt calibration + metadata) and tests
  - Push: `feat: add calibrated svm pipeline with versioned metadata`
- [ ] **Day 10** — Implement `backend/app/ml/baseline.py` (TF-IDF + LinearSVC) and `backend/scripts/train.py` with tests
  - Push: `feat: add tf-idf baseline and training cli script`

### Checkpoint 2
- [ ] Stub and fixture-trained pipelines both train and classify end to end

- [ ] **Day 11** — Implement `backend/app/eval/metrics.py` (P/R/F1, macro-F1, Brier, ECE, bootstrap CIs) and unit tests
  - Push: `feat: add classification, calibration, and bootstrap metrics`
- [ ] **Day 12** — Implement `backend/app/eval/latency.py`, `report.py`, `scripts/evaluate.py`, and tests
  - Push: `feat: add latency benchmark and evaluation report script`
- [ ] **Day 13** — Implement `backend/app/data/loaders.py` (Salminen + local 6-column CSV contract) and tests
  - Push: `feat: add english benchmark and local dataset loaders`
- [ ] **Day 14** — Implement `backend/app/data/dedup.py`, `quality_checks.py`, and unit tests
  - Push: `feat: add dataset deduplication and quality checks`
- [ ] **Day 15** — Implement `backend/app/data/splits.py` (grouped stratified 80:10:10) and leakage tests
  - Push: `feat: add grouped stratified splitter and leakage tests`

### Checkpoint 3
- [ ] Full data pipeline, training, evaluation, and leakage tests pass

---

## Phase 3: SHAP Explainability & MV3 Extension

- [ ] **Day 16** — Implement `backend/app/ml/explain.py`, `routes_explain.py`, and integration tests
  - Push: `feat: add word-level shap explainer and explain endpoint`
- [ ] **Day 17** — Scaffold MV3 extension (`manifest.json`, `lib/api.js`, `service_worker.js`, `options/`) and unit tests
  - Push: `feat: scaffold mv3 extension service worker, api client, and options`
- [ ] **Day 18** — Implement selection overlay, SHAP highlights, consent UI (`content/`, `popup/`), and extension tests
  - Push: `feat: add extension selection overlay, shap highlights, and tests`

### Checkpoint 4
- [ ] End-to-end extension <-> backend `/classify` + `/explain` verified on stub

---

## Phase 4: Contributions, Registry & Gated Retraining

- [ ] **Day 19** — Implement `db/models.py`, `db/session.py`, `retrain/pending_store.py`, and tests
  - Push: `feat: add sqlite persistence models and pending review store`
- [ ] **Day 20** — Implement `retrain/screening.py`, `routes_contribute.py`, and integration tests
  - Push: `feat: add contribution screening and consent-gated endpoint`
- [ ] **Day 21** — Implement `ml/registry.py`, `retrain/gate.py` (Table 3 evaluator), and unit tests
  - Push: `feat: add model version registry and acceptance gate evaluator`
- [ ] **Day 22** — Implement `retrain/trigger.py`, `retrain/job.py`, `scripts/retrain.py`, and pass/fail/rollback tests
  - Push: `feat: add gated retraining job, trigger, and rollback tests`

### Checkpoint 5
- [ ] Contribution, screening, gating, retraining, and rollback verified end to end

---

## Phase 5: Documentation, Validation & System Verification

- [ ] **Day 23** — Write `README.md`, `docs/api.md`, `docs/retraining.md`, `docs/evaluation.md`, `docs/testcases.md`
  - Push: `docs: add api, retraining, evaluation, and test case docs`
- [ ] **Day 24** — Add validation encoder comparison script and Table 3 threshold lock helper
  - Push: `feat: add validation encoder comparison and threshold lock helper`
- [ ] **Day 25** — Verify TC-01 to TC-13 traceability and finalize ISO/IEC 25010:2023 & UAT checklist
  - Push: `test: verify system test cases and finalize uat checklist`
