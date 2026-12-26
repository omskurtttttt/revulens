# Evaluation Methodology and Acceptance Criteria

## Metrics (`backend/app/eval/metrics.py`)

- **Per-class Precision, Recall, and F1** for Computer-Generated (`1`) and Genuine (`0`).
- **Macro-F1** and **Accuracy**.
- **Language-specific macro-F1** computed separately for English (`en`), `Filipino`, and `Taglish`.
- **Calibration:** Brier score and Expected Calibration Error (ECE).
- **Uncertainty:** Deterministic bootstrap 95% confidence intervals for `macro_f1`, `cg_f1`, `genuine_f1`, `accuracy`, and `brier_score`.
- **Latency (`latency.py`):** Median and p95 single-review response times across repeated runs.

English benchmark results (Salminen et al., 2022) and local Filipino-Taglish results are always reported separately.

## Data Splitting and Leakage Prevention

- Deduplicate before splitting (`backend/app/data/dedup.py`).
- Split **80:10:10** (train / validation / test), stratified by class and language, and grouped so records sharing a `product_id`, prompt pair, or near-duplicate text stay in one partition (`backend/app/data/splits.py`).
- Train fits the scaler and SVM. Validation tunes `C` and selects the encoder. Test is used strictly for final reporting.

## Proposed Table 3 Thresholds (`config/acceptance.yaml`)

All thresholds below are **proposed targets**, not observed results. They are locked after preliminary validation and before evaluating on the test set.

| Metric | Proposed Threshold |
|---|---|
| CG F1 | >= 0.85 |
| CG precision | >= 0.85 |
| CG recall | >= 0.80 |
| Genuine F1, precision, recall | >= 0.80 each |
| Macro-F1 | >= 0.82 |
| Accuracy | reported (threshold to be set after validation) |
| Language-specific macro-F1 | >= 0.75 |
| Brier score | <= 0.15 |
| ECE | <= 0.10 |
| Response time | median <= 3 s, p95 <= 5 s |
| Allowed drop vs previous model | 0.03 (checked against 95% CI width) |

## Limitations

- Table 3 thresholds are proposed and partly unsourced until locked after preliminary validation.
- SHAP highlights explain model behavior on a specific input; they are not proof of authenticity or authorship.
- Local collected reviews are presumed genuine by provenance, not verified.
- Local computer-generated reviews come from one LLM and may differ from other deceptive reviews.
- Metrics from `backend/tests/fixtures/synthetic_reviews.csv` only test code paths and are never reported as thesis results.
