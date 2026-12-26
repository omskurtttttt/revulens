# RevuLens

**RevuLens: An Explainable Browser Extension for Detecting Potentially Computer-Generated E-Commerce Text Reviews Using Transformer-SVM Models and SHAP**

A BSCS Thesis 2 project at Bicol University College of Science (Kurt Nivlha L. Lumibao, Rhadz B. Borsigue, Karl Steven P. Yaldua).

> **Important:** RevuLens produces a model prediction, not proof. User-facing labels are **"Likely Genuine"** and **"Potentially Computer-Generated"**.

## Pipeline Overview

```text
review text
  -> preprocess (lowercase, strip URLs/HTML, strip punctuation, collapse whitespace)
  -> tokenizer of the chosen encoder
  -> frozen Transformer encoder (no weight updates)
  -> mean pooling over token embeddings (attention-mask aware)
  -> StandardScaler (fit on training data only)
  -> LinearSVC
  -> Platt sigmoid calibration -> probability of Computer-Generated
  -> label + confidence (+ optional word-level SHAP explanation)
```

- Labels: `0` = Genuine, `1` = Computer-Generated.
- Cutoff: probability `0.50`.
- Proposed default encoder: `distilbert-base-multilingual-cased` (compared on the validation set against XLM-RoBERTa and Tagalog-RoBERTa).
- Baseline for comparison: TF-IDF (word unigrams and bigrams) + `LinearSVC`.

## Repository Layout

- `config/` — `default.yaml` (runtime defaults) and `acceptance.yaml` (proposed Table 3 thresholds).
- `backend/app/api/` — FastAPI routes (`/health`, `/model-info`, `/classify`, `/explain`, `/contribute`) and Pydantic v2 schemas.
- `backend/app/ml/` — preprocessing, stub model, frozen Transformer encoder, calibrated SVM pipeline, TF-IDF baseline, SHAP explainer, version registry.
- `backend/app/data/` — schemas, dataset loaders (Salminen benchmark + local 6-column collector CSV contract), deduplication, quality/PII checks, grouped stratified 80:10:10 splitter.
- `backend/app/retrain/` — pending store, automated screening, trigger rules, acceptance gate, offline gated retrain job.
- `backend/app/eval/` — classification/calibration/bootstrap CI metrics, latency benchmark, JSON + Markdown report writer.
- `backend/app/db/` — SQLAlchemy models (`contributions`, `model_versions`, `retrain_runs`) and session setup.
- `backend/scripts/` — `make_fixture.py`, `train.py`, `evaluate.py`, `retrain.py`.
- `extension/` — Manifest V3 browser extension (plain JavaScript, no framework).
- `docs/` — [API Reference](docs/api.md), [Retraining](docs/retraining.md), [Evaluation](docs/evaluation.md), [Test Cases](docs/testcases.md).

## Quickstart (Development with Stub Model)

1. Copy `.env.example` to `.env` (defaults to `USE_STUB=true`).
2. Start the backend:
   ```bash
   uvicorn backend.app.main:app --reload --port 8000
   ```
3. Run checks and tests:
   ```bash
   ruff check .
   mypy backend
   pytest
   node --test extension/tests/api.test.js extension/tests/overlay.test.js
   ```
4. Load `extension/` as an unpacked extension in Chrome (`chrome://extensions`).

## Synthetic Fixture Workflow

The final datasets are not included in this repository. Code paths can be exercised end to end on the synthetic fixture:

```bash
python -m backend.scripts.make_fixture
python -m backend.scripts.train --mode transformer_svm --output-dir backend/models/v0001 --use-stub
python -m backend.scripts.evaluate --model-dir backend/models/v0001 --output-dir backend/data/eval --use-stub --synthetic
```

Never report metrics computed on `synthetic_reviews.csv` as thesis results.

## Limitations

- Collected local reviews are presumed genuine by provenance, not independently verified.
- Local computer-generated reviews come from one LLM and may differ from real deceptive reviews.
- Genuine-only additions after deployment can shift class balance (guarded by CG recall and macro-F1 gates).
- SHAP explains model behavior on a given input, not ground truth.
- Table 3 acceptance thresholds in `config/acceptance.yaml` are proposed targets until locked after preliminary validation.

## Open Items

- Final encoder choice (decided on validation results).
- Word limit (`MAX_WORDS`) for selected text and `low_confidence` band width.
- Minimum eligible data size that triggers retraining.
- Hosting location for the final demo backend.
- LLM and prompt set used to generate local computer-generated reviews.

## Separate Collection Tool

`revulens-collector` lives in its own private repository and is not built or tested in this repo. It exports the stable 6-column CSV contract (`text,rating,category,platform,language,product_id`) consumed by `backend/app/data/loaders.py`.
