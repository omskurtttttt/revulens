# RevuLens

RevuLens is a browser extension that checks whether a selected e-commerce review is likely genuine or potentially computer-generated. It returns a label, a calibrated confidence, and word-level SHAP highlights that show which words pushed the prediction. It is a BSCS thesis project at Bicol University College of Science (Kurt Nivlha L. Lumibao, Rhadz B. Borsigue, Karl Steven P. Yaldua). The system is built in Thesis 2.

Full title: "RevuLens: An Explainable Browser Extension for Detecting Potentially Computer-Generated E-Commerce Text Reviews Using Transformer-SVM Models and SHAP".

## How to work in this repo

- Build the backend first. The dataset does not exist yet, so every ML component must run end to end on a tiny synthetic fixture and on a stub model (see "Working without the dataset").
- Make small, tested steps. After each step, run the tests and the linter before moving on.
- Do not invent facts about the thesis. Numbers marked "proposed" below are targets, not results. Never hardcode a claim such as "accuracy is 0.95".
- Wording matters. The model gives a prediction, not a verdict. Use "Likely Genuine" and "Potentially Computer-Generated" in every user-facing string. Never write "fake" or "confirmed".
- Plain English in code comments and docs. No marketing language.
- Ask before adding a heavy dependency or changing the pipeline design.

## Pipeline (fixed by the thesis)

```
review text
  -> preprocess (lowercase, strip URLs/HTML, strip punctuation, collapse whitespace)
  -> tokenizer of the chosen encoder
  -> frozen Transformer encoder (no weight updates)
  -> mean pooling over token embeddings (attention-mask aware)
  -> StandardScaler (fit on training data only)
  -> LinearSVC
  -> Platt sigmoid calibration -> probability of Computer-Generated
  -> label + confidence
```

- Labels: Genuine = 0, Computer-Generated = 1.
- Cutoff: probability 0.50.
- Encoder candidates, compared on the validation set: multilingual DistilBERT (`distilbert-base-multilingual-cased`, the proposed default), XLM-RoBERTa, Tagalog-RoBERTa. Make the encoder name a config value. Check on Hugging Face that a model exists before using its name.
- Baseline for comparison: TF-IDF (word unigrams and bigrams) + LinearSVC.
- "Frozen" means the encoder is only a feature extractor. Retraining refits the scaler, LinearSVC, calibrator and SHAP config. It never fine-tunes the encoder.
- SHAP is word-level and is applied to the full text-to-probability pipeline. It is a post-hoc explanation of model behavior, not proof that a word makes a review generated. Say this in the UI.

## Datasets (for later, design the code now)

- English benchmark: Salminen et al. (2022), about 40,000 Amazon reviews, split evenly between original (OR) and GPT-2 computer-generated (CG). Verify the real column names after loading.
- Local Filipino-Taglish dataset, built by the researchers the same way Salminen built theirs: collect genuine reviews, then generate the computer-generated counterpart. Target is 10,000 collected plus 10,000 computer-generated reviews. Final counts are reported after cleaning and deduplication.
  - Collected reviews come from public Shopee, Lazada and TikTok Shop pages. Only Filipino and Taglish reviews are collected. Reviews written fully in English are not collected (English coverage comes from the Salminen benchmark). They are labeled Genuine by provenance and are only presumed genuine.
  - Language values for the local data are `Filipino` and `Taglish` only. Filipino means mostly Filipino words. Taglish means Filipino and English mixed inside one review.
  - Computer-generated reviews come from an LLM prompted with the same product categories, star ratings and language (Filipino or Taglish) as a collected review. Record the prompt, model name and version, settings and date for every batch.
  - Generated text must be complete. Salminen's CG rows often end mid-sentence ("...and have not been"), which lets a model learn "truncated ending means CG" instead of a real difference. Cap generation length, cut at the last full sentence or regenerate, and report how many outputs were rejected for truncation.
  - Collection files are CSVs exported from the researchers' Excel template (UTF-8, one file per researcher, e.g. `RB-reviews.csv`). Columns: `text,rating,category,platform,language,product_id`. No usernames, profiles or images.
  - The loader adds `label` (Genuine = 0) and `source` (collected) from provenance. Generated rows get `label` = 1, `source` = generated, and the `product_id` of the collected row used as their prompt template so grouped splits keep them together. Also store `batch_id` for generated rows.
  - Final merged schema: `text, rating, category, platform, language, product_id, label, source, batch_id`. Shuffle before splitting because the source files are ordered by class.
- Collection tool: the researchers may use a small separate browser extension (`revulens-collector`, its own private repository with its own `GEMINI.md`) to record reviews they highlight themselves, one click per review. It is not part of RevuLens, is not built or tested in this repository, and exports the six-column CSV described above. Keep that column contract stable. Do not add collector code here.
- Salminen's file uses columns `category, rating, label, text_` with labels `OR` and `CG`. Verify the real names after loading, then map `text_` to `text`, `OR` to 0 and `CG` to 1.
- FiReCS (Cosme & De Leon, 2024) has sentiment labels only. It is reference material, never a source of Genuine or CG labels.
- Star rating and product category are metadata only. Use them to match generated reviews to collected ones, to prevent shortcut learning, and for error analysis. They are never classifier inputs. The extension sends only the selected text.
- Splits: 80:10:10 train/validation/test, stratified by class (and by language for local data), grouped so related reviews (same product, source, prompt, or near-duplicates) stay in one partition. Deduplicate before splitting.
  - Train fits the scaler and SVM. Validation tunes C and chooses the encoder. Test is for final reporting only. Report English and local results separately.
- Manual annotation: two researchers independently review a stratified sample, blind to class. It is a quality check, not an authenticity determination. Agreement is measured (Artstein & Poesio, 2008; McHugh, 2012).

## Repository layout

```
revulens/
  GEMINI.md
  README.md
  pyproject.toml
  .env.example
  docker-compose.yml
  config/
    acceptance.yaml           # Table 3 thresholds
    default.yaml
  backend/
    app/
      main.py                 # FastAPI app factory, CORS, lifespan (load model once)
      config.py               # pydantic-settings, reads env
      api/
        routes_classify.py    # POST /classify
        routes_explain.py     # POST /explain
        routes_contribute.py  # POST /contribute
        routes_health.py      # GET /health, GET /model-info
        schemas.py            # request/response models
      ml/
        preprocess.py
        encoder.py            # load frozen encoder, embed(), mean pooling
        pipeline.py           # scaler + LinearSVC + calibrator, fit/predict/save/load
        explain.py            # SHAP wrapper
        baseline.py           # TF-IDF + LinearSVC
        stub.py               # deterministic stub encoder/model for dev and tests
        registry.py           # model versions, active pointer, metadata
      data/
        schema.py             # dataset record definition
        loaders.py            # english benchmark + local dataset loaders
        splits.py             # grouped, stratified 80:10:10
        dedup.py
        quality_checks.py     # language, PII, duplicates, off-topic
      retrain/
        pending_store.py      # pending-data repository
        screening.py          # automated screening
        trigger.py            # decides when to retrain
        job.py                # retrain job (refit, compare, gate, deploy or keep)
        gate.py               # Table 3 acceptance check
      eval/
        metrics.py            # P/R/F1, macro-F1, accuracy, Brier, ECE, CIs
        report.py             # writes metrics json + markdown
        latency.py            # median and p95 response time
      db/
        models.py             # SQLAlchemy: contributions, model_versions, retrain_runs
        session.py
      logging_config.py
    scripts/
      train.py
      evaluate.py
      retrain.py              # run one retrain cycle
      make_fixture.py         # builds the tiny synthetic dataset
    tests/
      unit/  integration/  fixtures/
    models/                   # versioned artifacts (gitignored)
    data/                     # raw/processed datasets (gitignored)
  extension/
    manifest.json             # Manifest V3
    src/
      background/service_worker.js
      content/content_script.js
      content/overlay.css
      popup/popup.html  popup.js
      options/options.html  options.js
      lib/api.js
    tests/
  notebooks/                  # exploration only, nothing imported from here
  docs/
    api.md  retraining.md  evaluation.md  testcases.md
```

Names can change, but keep the separation: `ml` has no web code, `api` has no ML logic, `retrain` calls `ml` and `eval`.

## Tech stack (defaults, change with a reason)

- Python 3.11+, FastAPI, Uvicorn, Pydantic v2.
- PyTorch and Hugging Face Transformers for the frozen encoder.
- scikit-learn: `StandardScaler`, `LinearSVC`, `CalibratedClassifierCV(method="sigmoid")`, `TfidfVectorizer`.
- SHAP with a text masker over the full text-to-probability function.
- SQLite via SQLAlchemy for the pending-data repository and the model registry (Postgres later if needed).
- pytest, ruff, mypy. Extension: plain JavaScript, Manifest V3, no framework.
- Model artifacts saved with joblib plus a `metadata.json` per version.

## Backend API contract

Base URL in dev: `http://localhost:8000`.

`POST /classify`
```json
// request
{ "text": "string" }
// response 200
{
  "label": "Likely Genuine" | "Potentially Computer-Generated",
  "probability_cg": 0.0,
  "confidence": 0.0,
  "low_confidence": false,
  "model_version": "v0001",
  "truncated": false,
  "language": "en" | "tl" | "taglish" | "unknown"
}
```
- `confidence` is the probability of the predicted class. `low_confidence` is true when `probability_cg` is inside a band around 0.50 (width from config, set later on the validation set).
- Empty or whitespace text returns 422 with a clear message.
- Text over `MAX_WORDS` (config) is truncated to the limit and `truncated` is true so the extension can show a notice.

`POST /explain`
```json
// request
{ "text": "string" }
// response 200
{
  "tokens": [{ "word": "string", "contribution": 0.0 }],
  "base_value": 0.0,
  "direction_note": "positive contribution pushes toward Computer-Generated",
  "model_version": "v0001"
}
```
- Positive contribution pushes toward Computer-Generated, negative toward Genuine.
- `/explain` is separate from `/classify` because SHAP is slower. The extension calls `/classify` first and `/explain` after.

`POST /contribute`
```json
{ "text": "string", "consent": true, "source_platform": "shopee|lazada|tiktok|other" }
```
- Reject unless `consent` is true. Store in the pending-data repository only. Never train on it directly.
- The extension offers contribution only for low-confidence reviews.
- Store nothing else about the user. No IP logging in the contribution table.

`GET /health` returns status and whether the model is loaded. `GET /model-info` returns the active version, encoder name, training date and the metrics summary from `metadata.json`.

Errors use one shape: `{ "error": { "code": "string", "message": "string" } }`. `/classify` and `/explain` do not store the selected text, and request bodies are not logged.

## Extension behavior (Manifest V3)

1. The user selects review text on a Shopee, Lazada or TikTok Shop page.
2. The content script captures the selection. Empty selection shows a message. Text over the word limit is shortened and the user sees a notice.
3. The content script messages the service worker, which POSTs to `/classify` and then `/explain`.
4. The overlay shows the label, the confidence, and the highlighted words. Highlight by direction (toward CG or toward Genuine) with intensity by magnitude. Add a text marker so color is not the only signal.
5. If `low_confidence` is true, show an optional "Contribute this review" button with a consent line. Nothing is sent until the user clicks.
6. Errors and timeouts show a short message and never freeze the page. Use a fetch timeout from config.
7. The backend URL is set in the options page. Permissions stay minimal: `activeTab`, `scripting`, `storage`, and host permissions for the three platforms plus the backend.
8. The extension never trains anything.

The overlay carries this line: "This is a model prediction, not proof."

## Retraining (automated and gated)

It is an offline batch process in the backend. The steps run on their own, but a new model goes live only if it passes the gate.

1. Contributions arrive through `/contribute` and sit in the pending-data repository.
2. Automated screening checks quality, language, personal information, duplicates and provenance. Failed items are marked rejected with a reason.
3. Labels follow provenance. After deployment only Genuine (provenance-labeled, presumed authentic) reviews are added. There is no CG pairing and no CG generation after deployment.
4. A run starts when enough eligible data have accumulated (size comes from a learning curve after the first evaluation, keep it as a config value) or when monitoring shows performance below Table 3.
5. Monitoring uses an independent labeled set, at least 200 per class, never used for training. The system owner keeps the backend running and supplies this set.
6. Retrain: add the new training portion to the existing training data (old data is kept). Refit scaler, LinearSVC, calibrator and SHAP config. The encoder stays frozen.
7. Gate: compare the candidate with the previous model on the same independent set. If it passes Table 3, register it as a new version and switch the active pointer. If not, keep the previous model and log the run with reasons.
8. Test sets are never used for training, tuning or acceptance.
9. Known limitation, state it in docs: Genuine-only additions can shift class balance. The gate guards this through CG recall and macro-F1.
10. Every run writes a row to `retrain_runs` (inputs, metrics, decision, versions, timestamp). Rollback means moving the active pointer back.

## Acceptance criteria, Table 3 (all proposed)

Store these in `config/acceptance.yaml`. They are locked after preliminary validation and before the test set, and updated only with a written rationale.

| Metric | Threshold |
|---|---|
| CG F1 | >= 0.85 |
| CG precision | >= 0.85 |
| CG recall | >= 0.80 |
| Genuine F1, precision, recall | >= 0.80 each |
| Macro-F1 | >= 0.82 |
| Accuracy | reported, threshold to be set later |
| Language-specific macro-F1 | >= 0.75 |
| Brier score | <= 0.15 |
| ECE | <= 0.10 |
| Response time | median <= 3 s, p95 <= 5 s |
| Allowed drop versus previous model | 0.03 (checked against the width of the 95% CI) |

`gate.py` reads this file and returns pass or fail with a per-metric breakdown. Report bootstrap confidence intervals for the main metrics.

## Working without the dataset

The first milestones must not wait for data.

1. `stub.py` has a deterministic stub encoder (hash text to a fixed-size vector) and a stub classifier, selected with `USE_STUB=true`. The API, SHAP wrapper and extension all work against it.
2. `make_fixture.py` generates a small synthetic dataset (a few hundred rows, both classes, Filipino and Taglish templates for the local path plus a few English rows for the Salminen path, all final schema fields). Mark it as synthetic. It exists to test code paths. Never report metrics from it as results.
3. The training script, evaluation script, grouped splitter, dedup, gate and retrain job must all run end to end on the fixture.
4. Real loaders for the Salminen benchmark and the local dataset are written against the schema and tested with tiny samples, so real files drop in later without code changes.
5. Tests that need the real Hugging Face model carry `@pytest.mark.slow` and are skipped by default.

## Build order

1. Scaffold: repo layout, `pyproject.toml`, ruff, mypy, pytest, `.env.example`, Dockerfile and compose, CI file.
2. Config and schemas: settings, Pydantic models, error shape.
3. Preprocess and data schema with tests.
4. Stub model with `/health`, `/classify`, `/model-info` working end to end.
5. Real encoder wrapper with mean pooling (attention-mask aware), loaded once at startup. Test shapes and determinism.
6. Pipeline: scaler, LinearSVC, Platt calibration, save and load with versioned metadata. Train on the fixture.
7. TF-IDF baseline and the comparison script.
8. Metrics: P/R/F1, macro-F1, Brier, ECE, bootstrap CIs, latency. Unit-test each against hand-computed cases.
9. Grouped stratified splitter, dedup, and a leakage test (no group appears in two partitions).
10. SHAP wrapper and `/explain`. Check that contributions are sensible and that runtime is acceptable.
11. Extension: manifest, content script, service worker, overlay, options page. Test against the local backend with the stub.
12. Contribution flow: `/contribute`, pending store, screening.
13. Registry, gate, retrain job and trigger. Test the pass, fail and rollback paths on the fixture.
14. Evaluation on real data once available: encoder comparison on validation, final test report, language-specific results, Table 3 lock.
15. Final system testing against TC-01 to TC-13 and ISO/IEC 25010:2023, then the 5-point Likert user evaluation.

## Testing

- Unit tests for preprocess, pooling, metrics, splitter, gate, screening.
- Integration tests for each endpoint with the stub and with a tiny real pipeline trained on the fixture.
- A leakage test on the splitter, and a test that `train.py` and `retrain/job.py` never read the test partition.
- A latency test that records median and p95 over repeated calls.
- Extension tests for empty selection, over-limit text, backend down, and timeout.
- Thesis test cases are TC-01 to TC-13 (Table 7, Chapter 3). Keep `docs/testcases.md` mapping each one to an automated test or a manual step.

## Methodology

CRISP-DM covers the model work and RAD covers the application work. Phases: Requirements Planning, User Design, Construction, Testing, then Final System Testing, Deployment and Continuous Improvement.

## Code conventions

- Type hints everywhere. Ruff and mypy stay clean.
- Load the encoder and the active pipeline once at startup, not per request.
- Paths, thresholds, limits and model names come from config, not literals.
- Fix random seeds and record them in `metadata.json`.
- Each model version stores: encoder name, hyperparameters (C, cutoff, low-confidence band), training data hash and counts, seeds, validation metrics, git commit, date.
- Never train, tune or choose thresholds on the test partition.
- No secrets in the repo. Use `.env`.
- Commit messages in imperative mood, one logical change each.

## Privacy and ethics

- The selected text is not stored unless the user contributes it with consent.
- No usernames, profiles, images or IP addresses are kept with contributions or collected data.
- Data collection follows each platform's terms. Collect manually where the terms forbid automation.
- Screening removes personal information before any review enters the training pool.

## Limitations to keep visible in docs and UI

- Collected reviews are presumed genuine, not verified.
- Local computer-generated reviews come from one LLM and may differ from what real fake-review writers produce.
- Genuine-only additions after deployment can shift class balance.
- SHAP explains the model, not the truth.
- Table 3 thresholds are proposed and partly unsourced. Lock them after preliminary validation.

## Open items (ask the researchers before deciding)

- Final encoder choice (decided on validation results).
- Word limit for selected text (`MAX_WORDS`) and the low-confidence band width.
- Minimum eligible data size that triggers retraining.
- Where the backend is hosted for the final demo.
- Which LLM and prompt set generate the local computer-generated reviews.
