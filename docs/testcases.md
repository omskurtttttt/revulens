# RevuLens System Test Cases (TC-01 to TC-13)

Maps Thesis Chapter 3 Table 7 test cases (`TC-01` to `TC-13`) to automated tests or manual verification steps.

| ID | Description | Automated Test / Manual Step | Status |
|---|---|---|---|
| TC-01 | Service health and active model metadata endpoints respond accurately | `backend/tests/integration/test_classify_api.py::test_health_and_model_info_with_stub` | Automated (stub) |
| TC-02 | Valid review text returns approved label, calibrated probability, confidence, language, and model version | `backend/tests/integration/test_classify_api.py::test_classify_end_to_end_on_stub` | Automated (stub) |
| TC-03 | Empty or whitespace-only review text returns HTTP 422 with unified error envelope | `backend/tests/integration/test_classify_api.py::test_classify_rejects_blank_text_with_unified_error`, `extension/tests/overlay.test.js` | Automated |
| TC-04 | Text exceeding `MAX_WORDS` is truncated and sets `truncated=true` with notice | `backend/tests/integration/test_classify_api.py::test_classify_truncates_over_max_words`, `extension/tests/overlay.test.js` | Automated |
| TC-05 | Preprocessing preserves fixed order (lowercase, HTML/URL removal, punctuation strip, whitespace collapse) | `backend/tests/unit/test_preprocess.py` | Automated |
| TC-06 | Frozen encoder excludes padding tokens during mean pooling and never updates weights | `backend/tests/unit/test_encoder.py` (`@pytest.mark.slow` for live HF check) | Automated (offline + slow HF) |
| TC-07 | Pipeline fits scaler/SVM/Platt calibrator, persists `metadata.json`, and reloads identically | `backend/tests/unit/test_pipeline.py`, `backend/tests/integration/test_train_script.py` | Automated |
| TC-08 | Grouped stratified 80:10:10 split prevents product and near-duplicate leakage across partitions | `backend/tests/unit/test_splits.py` | Automated |
| TC-09 | `POST /explain` returns word-level SHAP contributions with direction note and model version | `backend/tests/unit/test_explain.py`, `backend/tests/integration/test_explain_api.py` | Automated (stub) |
| TC-10 | Extension renders overlay with label, confidence, directional markers (`+CG`/`-Gen`), disclaimer, and handles offline/timeout errors | `extension/tests/api.test.js`, `extension/tests/overlay.test.js` + manual Chrome load on Shopee/Lazada/TikTok Shop | Automated + Manual pending |
| TC-11 | `POST /contribute` requires `consent=true`, screens quality/PII/duplicates/provenance, and stores no IP or user profile | `backend/tests/integration/test_contribute_api.py`, `backend/tests/unit/test_pending_store.py`, `backend/tests/unit/test_screening.py` | Automated |
| TC-12 | Gated retraining deploys passing candidates, keeps previous model on gate failure, logs `retrain_runs`, and supports rollback | `backend/tests/unit/test_registry_gate.py`, `backend/tests/integration/test_retrain_job.py` | Automated |
| TC-13 | Training and retraining never read the test partition; evaluation meets latency targets and reports metrics/CIs | `backend/tests/integration/test_train_script.py::test_train_script_refuses_test_partition_paths_and_rows`, `backend/tests/integration/test_retrain_job.py::test_retrain_job_refuses_test_partition`, `backend/tests/unit/test_latency_report.py` | Automated |

## ISO/IEC 25010:2023 & User Evaluation (Pending Real Deployment)

Manual UAT checklist items to run after final encoder selection, dataset completion, and live deployment:

### ISO/IEC 25010:2023 Quality Characteristics
- [ ] **Functional Suitability:** Verify `/classify`, `/explain`, and `/contribute` end-to-end on real Shopee, Lazada, and TikTok Shop review pages.
- [ ] **Performance Efficiency:** Confirm response time stays within proposed Table 3 targets (`median <= 3 s`, `p95 <= 5 s`) on the deployed backend.
- [ ] **Compatibility:** Confirm Manifest V3 extension loads and renders cleanly on current Chrome/Chromium desktop versions without breaking page layouts.
- [ ] **Usability & Explainability:** Collect 5-point Likert feedback from target users covering label clarity, confidence understanding, directional SHAP markers (`+CG` / `-Gen`), and disclaimer visibility.
- [ ] **Reliability:** Verify graceful messages for empty selection, over-limit text, backend offline, and request timeout.
- [ ] **Security & Privacy:** Confirm selected text is not retained without explicit consent and no IP address, username, profile, or image fields are stored.
- [ ] **Maintainability:** Confirm `ruff check .`, `mypy backend`, `pytest`, and `node --test` pass in CI before merging changes.
- [ ] **Portability:** Confirm backend runs via `Dockerfile` and `docker-compose.yml` with environment-only configuration overrides.

### Pre-Defense Sign-Off (Open Items from `GEMINI.md`)
- [ ] Final encoder chosen using validation-split results (`compare_encoders.py`).
- [ ] `MAX_WORDS` and `low_confidence_half_width` confirmed by researchers.
- [ ] `RETRAIN_MIN_ELIGIBLE` confirmed from learning curve analysis.
- [ ] `config/acceptance.yaml` locked with written rationale before test-set reporting.
- [ ] Final demo backend hosting location selected and verified.
