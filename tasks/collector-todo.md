# revulens-collector Daily Build Checklist

> **Separate repository:** Use this checklist inside the private `revulens-collector` repo (never add collector code to `revulens`). Complete one **medium-effort** task per day, verify tests, then `git commit` and `git push` with **no** `"day"` or `"task"` in the message. See [collector-plan.md](./collector-plan.md) for details.

- [ ] **Day 1** — Scaffold `README.md` (terms/adviser note), `manifest.json` (MV3), `src/lib/store.js`, `src/background/service_worker.js`
  - Push: `chore: scaffold collector extension manifest and storage wrapper`
- [ ] **Day 2** — Implement `src/popup/popup.html`, `popup.js`, `src/options/options.html`, `options.js`
  - Push: `feat: add collector popup and options configuration pages`
- [ ] **Day 3** — Implement `src/lib/csv.js` and `tests/csv.test.js` (UTF-8 BOM, quoting, import/export)
  - Push: `feat: add utf-8 bom csv exporter and importer with tests`
- [ ] **Day 4** — Implement `src/lib/product.js` and `tests/product.test.js` (URL canonicalization, `<INITIALS>-P<3 digits>`)
  - Push: `feat: add product url canonicalizer and id mapper with tests`
- [ ] **Day 5** — Implement `src/lib/language.js` and `tests/language.test.js` (Filipino/Taglish/English heuristic)
  - Push: `feat: add filipino taglish language heuristic with tests`
- [ ] **Day 6** — Implement `src/content/content_script.js` and `bar.css` (selection bar, ratings 1–5, Skip, Undo)
  - Push: `feat: add selection bar, rating save, skip, and undo controls`
- [ ] **Day 7** — Implement `src/lib/pii.js`, `tests/pii.test.js`, and duplicate/PII/platform/category pre-save checks
  - Push: `feat: add duplicate and personal info pre-save warnings`
- [ ] **Day 8** — Wire counters, daily log, CSV exports/import, and Clear-All confirmation in `popup.js`
  - Push: `feat: wire session counters, daily log, and csv export import`
- [ ] **Day 9** — Write `docs/protocol.md` and run manual test pass on Shopee, Lazada, and TikTok Shop
  - Push: `docs: add collection protocol and manual platform test notes`
