# RevuLens Fix Plan

One change per day. Verify with `ruff check .`, `mypy backend`, `pytest`, and `node --test extension/tests/*.test.js` before each commit. Commit messages are imperative and never include "day" or "task".

## Day 1 — Serve the trained model
- **Goal:** `USE_STUB=false` leaves the API with no model. Add `backend/app/ml/serving.py` to load the active registry version, reload it when the pointer changes, and add `train.py --activate`.
- **Acceptance:** A trained version is served by `/classify`, `/explain`, and `/model-info`; switching the active pointer needs no restart.
- **Push:** `fix: load the active registry model in the api when stub mode is off`

## Day 2 — Separate the word limit from the token limit
- **Goal:** The 256 word limit was also used as the tokenizer limit. Give the encoder its own token limit and report `truncated` when tokens are cut.
- **Acceptance:** Long Taglish text is not silently cut at 256 tokens.
- **Push:** `fix: align encoder token limit with the word limit and report truncation`

## Day 3 — Keep earlier contributions
- **Goal:** Contributions marked `used` were left out of the next retraining set.
- **Acceptance:** Every later cycle trains on the base data plus all earlier accepted contributions.
- **Push:** `fix: keep previously used contributions in later retraining sets`

## Day 4 — Protect the monitoring set
- **Goal:** Require the minimum monitoring rows per class, refuse a monitoring set that overlaps the training set, and reject contributions already present in either.
- **Acceptance:** An undersized or overlapping monitoring set stops the run.
- **Push:** `fix: enforce monitoring set size and block overlapping data in retraining`

## Day 5 — Automate the retraining trigger
- **Goal:** Nothing called `should_trigger_retrain`. Add `--auto` and `--watch-hours` to `retrain.py`.
- **Acceptance:** The script screens, checks the trigger rules, and runs a cycle only when one fires.
- **Push:** `feat: add automated trigger loop to the retraining script`

## Day 6 — Match the acceptance rule in Chapter 3
- **Goal:** Check the allowed drop for CG F1, Genuine F1, and macro-F1, and report the 95% confidence interval width beside each.
- **Acceptance:** A drop above 0.03 in any of the three keeps the previous model.
- **Push:** `fix: check per-class f1 drop against the previous model`

## Day 7 — Prepare the dataset splits
- **Goal:** Add `backend/scripts/prepare_data.py` for the Salminen, collected, and generated CSVs, and make near-duplicate grouping fast enough for the full data.
- **Acceptance:** One command writes `train.csv`, `validation.csv`, and `test.csv`; grouping results match the full pairwise comparison.
- **Push:** `feat: add dataset preparation script with faster near-duplicate grouping`

## Day 8 — Run on other review pages
- **Goal:** Chapter 1 describes selection on any shopping page, including Amazon. Inject the content script from the popup when the page is not in the listed sites.
- **Acceptance:** The check works on a page outside Shopee, Lazada, and TikTok Shop.
- **Push:** `fix: run the extension on any page the user opens it on`

## Day 9 — Update the documents
- **Goal:** Describe serving, data preparation, and automated retraining.
- **Acceptance:** A new user can follow the commands from raw CSV files to a served model.
- **Push:** `docs: update usage docs for model serving, data preparation, and retraining`
