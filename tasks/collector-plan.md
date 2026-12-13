# revulens-collector Implementation Plan

> **Important:** Per [GEMINI.md](../GEMINI.md) and [GEMINI-COLLECTOR.md](../GEMINI-COLLECTOR.md), `revulens-collector` lives in its **own private repository** (where `GEMINI-COLLECTOR.md` becomes `GEMINI.md`). Do **not** build or test collector code inside the main `revulens` repository.
> **Sizing:** Each day is scoped as a **medium-effort** vertical slice following `GEMINI-COLLECTOR.md`'s 9-step Build Order.
> **Commit rules:** Imperative mood, one logical change each, **no** `"day"` or `"task"` in commit/push messages.

---

## Day 1 — Scaffold extension manifest, storage wrapper, and README
- **Goal:** Create `README.md` (explicitly noting researchers must review Shopee, Lazada, and TikTok Shop terms and get adviser approval before use), `manifest.json` (MV3, plain JS, minimal permissions: `activeTab`, `storage`, `scripting`, host permissions for the three platforms only — no `<all_urls>`, `cookies`, or `webRequest`), `src/lib/store.js`, and `src/background/service_worker.js`.
- **Acceptance:** Manifest loads cleanly in Chrome MV3; storage wrapper uses `chrome.storage.local` with zero network calls.
- **Push:** `chore: scaffold collector extension manifest and storage wrapper`

## Day 2 — Implement popup and options configuration pages
- **Goal:** Create `src/popup/popup.html`, `src/popup/popup.js`, `src/options/options.html`, and `src/options/options.js` with persistent category/sub-category defaults (Gadgets, Beauty, Fashion, Home, Food, Baby), read-only product ID & platform display, researcher initials, `MIN_WORDS` (default 5), hostname-to-platform map, and configurable language heuristic lists/thresholds.
- **Acceptance:** Options persist cleanly in storage; popup reflects stored category/sub-category selections.
- **Push:** `feat: add collector popup and options configuration pages`

## Day 3 — Implement CSV export/import with tests
- **Goal:** Implement `src/lib/csv.js` and `tests/csv.test.js`. Support UTF-8 with BOM (`\uFEFF`), exact 6-column reviews schema (`text,rating,category,platform,language,product_id`), `products.csv` (`product_id,platform,category,sub_category,url`), `dailylog.csv` (`date,platform,product_id,kept,skipped,skip_reasons`), RFC-4180 quoting/doubled quotes, line breaks, Filipino characters, and importing a previous reviews CSV.
- **Acceptance:** All `csv.test.js` cases pass (quoting, BOM, line breaks, Filipino letters, round-trip import).
- **Push:** `feat: add utf-8 bom csv exporter and importer with tests`

## Day 4 — Implement URL canonicalization and product ID mapping with tests
- **Goal:** Implement `src/lib/product.js` and `tests/product.test.js`. Strip query strings and fragments to canonicalize product URLs, detect platform from configurable hostname map, and generate/reuse `<INITIALS>-P<3 digits>` IDs (e.g., `RB-P007`) per canonical URL.
- **Acceptance:** Same canonical URL always reuses the same ID; IDs increment cleanly per researcher initials; unknown hosts prompt platform selection.
- **Push:** `feat: add product url canonicalizer and id mapper with tests`

## Day 5 — Implement Filipino/Taglish language heuristic with tests
- **Goal:** Implement `src/lib/language.js` and `tests/language.test.js` using lowercase word tokenization, configurable Filipino & English function-word lists, `"English, hindi kukunin"` warning + save block (with override), `Filipino` vs `Taglish` classification, and hand-written Filipino/Taglish/English test sentences kept in the repo.
- **Acceptance:** All `language.test.js` cases pass; heuristic thresholds come from config.
- **Push:** `feat: add filipino taglish language heuristic with tests`

## Day 6 — Implement on-page selection bar, rating save, skip, and undo
- **Goal:** Implement `src/content/content_script.js` and `src/content/bar.css`. Listen for `mouseup`/`keyup` selections >= `MIN_WORDS`, render a non-intrusive bar with rating buttons 1–5, clickable language toggle (`Filipino`/`Taglish`), Skip button with reason list (`too short`, `emoji only`, `seller template`, `has incentive`, `personal info`, `duplicate`, `English only`), immediate save + confirmation, Undo last saved row, and zero DOM changes when idle.
- **Acceptance:** No crawling/pagination/auto-reading; user-initiated single-selection save and Undo work cleanly.
- **Push:** `feat: add selection bar, rating save, skip, and undo controls`

## Day 7 — Implement PII & duplicate pre-save warnings with tests
- **Goal:** Implement `src/lib/pii.js` and `tests/pii.test.js` (simple phone, email, long-digit patterns) and integrate duplicate check (normalized lowercase + collapsed whitespace), PII warning (save anyway / edit / skip), and required platform/category guard into `content_script.js`.
- **Acceptance:** All `pii.test.js` cases pass; missing platform/category blocks saving with a clear message.
- **Push:** `feat: add duplicate and personal info pre-save warnings`

## Day 8 — Wire counters, daily log, CSV exports/import, and Clear-All
- **Goal:** Connect `popup.js` and `store.js` for live counters (saved today, total, by platform/category/rating/language), `<INITIALS>-reviews-<yyyy-mm-dd>.csv`, `<INITIALS>-products-<yyyy-mm-dd>.csv`, `<INITIALS>-dailylog-<yyyy-mm-dd>.csv` downloads, previous reviews CSV import, and Clear-All with confirmation.
- **Acceptance:** Imported CSV restores duplicate checks and counters across sessions; exported files open cleanly in Excel.
- **Push:** `feat: wire session counters, daily log, and csv export import`

## Day 9 — Write collection protocol and run manual platform pass
- **Goal:** Write `docs/protocol.md` (step-by-step researcher workflow and hard limits) and perform a manual test pass on one real product page per platform (Shopee, Lazada, TikTok Shop), recording only verified behavior.
- **Acceptance:** Only tested platforms are reported as working; `docs/protocol.md` and `README.md` are complete and plain English.
- **Push:** `docs: add collection protocol and manual platform test notes`
