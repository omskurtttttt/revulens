# Automated Gated Retraining

Retraining in RevuLens is an **offline batch process** in the backend (`backend/app/retrain/` and `backend/scripts/retrain.py`). The browser extension never trains anything.

## Step-by-Step Flow

1. **Collection:** Consented, low-confidence reviews arrive via `POST /contribute` and enter the `contributions` table.
2. **Screening (`screening.py`):** Automated checks inspect quality, language, PII, duplicates, and provenance (`shopee`, `lazada`, `tiktok`). Failed items are marked `rejected` with explicit reasons; passing items are marked `eligible` with `provenance_label = 0` (`Genuine`, presumed authentic).
3. **Trigger (`trigger.py`):** A retraining run starts when:
   - eligible data count reaches `RETRAIN_MIN_ELIGIBLE` (config value), or
   - monitoring metrics on the independent labeled set drop below Table 3 acceptance thresholds.
4. **Monitoring Set:** Evaluation compares candidate and active models on an independent labeled set (target: at least 200 per class) that is never used for training.
5. **Refit (`job.py`):** Eligible Genuine-only contributions are appended to the existing training set (old data is kept). The pipeline refits `StandardScaler`, `LinearSVC`, and the Platt sigmoid calibrator. **The Transformer encoder stays frozen and is never fine-tuned.**
6. **Gate (`gate.py`):** Both the candidate and previous active model are evaluated on the same independent monitoring set against `config/acceptance.yaml`.
7. **Decision & Audit:**
   - If the gate passes: `ModelRegistry` registers and switches the active pointer to the new version, marks used contributions as `used`, and writes a `"deployed"` row to `retrain_runs`.
   - If the gate fails: the previous active model remains live, and a `"kept_previous"` row is written to `retrain_runs` with failure reasons.
8. **Test Set Isolation:** Test partitions are never read by `train.py` or `retrain/job.py`.
9. **Rollback:** `ModelRegistry.rollback()` moves the active pointer back to the previous version recorded in `active.json` history.

## Running One Cycle

```bash
python -m backend.scripts.retrain \
  --train-csv backend/data/splits/train.csv \
  --monitoring-csv backend/data/monitoring.csv \
  --trigger-reason manual \
  --use-stub
```

Remove `--use-stub` when running with a real frozen Transformer encoder.

## Known Limitation: Genuine-Only Class Balance Shift

After deployment, only provenance-labeled **Genuine** reviews are added; there is no post-deployment computer-generated pairing or generation. Over time, Genuine-only additions can shift class balance toward the Genuine class. The acceptance gate guards against degradation through **CG recall** and **macro-F1** checks against both Table 3 thresholds and the allowed regression drop (`0.03`).
