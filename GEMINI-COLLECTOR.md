# revulens-collector

A small browser extension for the RevuLens researchers. It helps them record genuine Filipino and Taglish e-commerce reviews into a CSV that matches the RevuLens dataset schema. It lives in its own private repository and is not part of the RevuLens system, its evaluation, or its test cases.

Put this file at the root of the `revulens-collector` repository as `GEMINI.md`.

## Purpose and hard limits

The researcher opens a product page in their own browser, highlights one review, and saves it with one click. The tool saves the highlighted text and a few fields that the researcher or the page URL supplies. That is all.

The tool must never:
- crawl, paginate, scroll or open pages by itself
- read or save more than the one highlighted review per click
- log in, bypass a login wall, captcha or rate limit, or call a platform's private API
- save usernames, profile names, profile links, avatars, review images or videos
- send any data to a server. Everything stays in the browser until the researcher exports a CSV

The team has not confirmed that the Shopee, Lazada and TikTok Shop terms allow this kind of use. Do not assume they do. Keep the tool strictly user-initiated and low volume, and keep a note in the README that the researchers must read each platform's terms and get their advisers' approval before use.

## Fields

The CSV has exactly these columns, in this order, with these header names (lowercase):

```
text,rating,category,platform,language,product_id
```

| Field | How the tool gets it |
|---|---|
| text | The highlighted selection. Normalize whitespace to single spaces and remove line breaks. Do not edit spelling or grammar |
| rating | One-click buttons 1 to 5 in the on-page bar after highlighting. The tool does not read the page's star display in v1 |
| category | A dropdown in the popup. It persists until the researcher changes it |
| platform | Detected from the page hostname using a configurable map (Shopee, Lazada, TikTok Shop). If the host is unknown, ask the researcher to pick |
| language | A guess from the text, shown on the bar, which the researcher can change. Values are `Filipino` or `Taglish` only |
| product_id | Created by the tool. Format is `<INITIALS>-P<3 digits>`, for example `RB-P007`. The tool maps each canonical product URL (query string and fragment removed) to one id and reuses it on the same product |

Researcher initials are set once in the options page.

A second export, `products.csv`, has: `product_id,platform,category,sub_category,url`. The researcher picks `sub_category` from a dropdown in the popup (default lists below, editable). `products.csv` never goes into the training data. It exists so the team can see sub-category coverage and find a product again.

## Language guess

English-only reviews are not collected. Implement a small, transparent heuristic and expose the thresholds in config:

1. Lowercase and tokenize on word characters.
2. Count tokens found in a short list of common Filipino function words (for example: ang, ng, sa, na, ay, mga, ko, ako, po, naman, yung, hindi, pero, kasi, sobra, lang, din, at) and tokens found in a short list of common English function words.
3. If there are no Filipino hits, guess English. Show a warning "English, hindi kukunin" and block saving unless the researcher overrides.
4. If Filipino words dominate and English hits are few, guess `Filipino`.
5. If both appear in meaningful amounts, guess `Taglish`.

These word lists and thresholds are engineering defaults. Tune them on the pilot sample. Always show the guess and let the researcher change it. Do not treat the guess as ground truth.

## On-page behavior

1. The content script listens for a text selection (mouseup, keyup).
2. When the selection is at least `MIN_WORDS` words (default 5), a small bar appears next to it with: rating buttons 1 to 5, the language guess (click to switch), and a Skip button.
3. Clicking a rating saves the row immediately and shows a short confirmation. Clicking Skip opens a short reason list (too short, emoji only, seller template, has incentive, personal info, duplicate, English only) and adds one to the daily skip counter. The skipped text is not saved.
4. Before saving, check:
   - duplicate: compare normalized text (lowercase, collapsed whitespace) with saved rows and warn if it already exists
   - possible personal information: warn if the text matches simple phone, email or long digit patterns. The researcher can save anyway, edit the text in the bar, or skip
   - platform and category must be set, otherwise show a message and do not save
5. An Undo button removes the last saved row.
6. The tool shows no overlay, button or change on pages when it is idle.

## Popup and options

Popup:
- Category dropdown (Gadgets, Beauty, Fashion, Home, Food, Baby by default)
- Sub-category dropdown (defaults below)
- Current product id and platform (read only)
- Counters: saved today, saved in total, by platform, by category, by rating, by language
- Export reviews CSV, export products CSV, export daily log CSV
- Clear all (with a confirmation)

Options:
- Researcher initials
- `MIN_WORDS`
- Hostname to platform map
- Language heuristic thresholds and word lists
- Category and sub-category lists

Default sub-categories:
- Gadgets: earphones, powerbank, phone case, charger, keyboard o mouse
- Beauty: lip tint, sunscreen, facial wash, serum, shampoo
- Fashion: t-shirt, sapatos, bag, pantalon, relo
- Home: lalagyan, ilaw, bedsheet, gamit sa kusina, organizer
- Food: meryenda, kape, noodles, supplement, sauce
- Baby: diaper, bote, damit, laruan, wipes

## Storage and export

- Use `chrome.storage.local` or IndexedDB. Nothing leaves the browser.
- CSV export is UTF-8 with a BOM so Excel opens Filipino letters correctly. Quote fields that contain commas, quotes or line breaks, and escape quotes by doubling them.
- File names: `<INITIALS>-reviews-<yyyy-mm-dd>.csv`, `<INITIALS>-products-<yyyy-mm-dd>.csv`, `<INITIALS>-dailylog-<yyyy-mm-dd>.csv`.
- Daily log columns: `date,platform,product_id,kept,skipped,skip_reasons`.
- Provide an import for a previous reviews CSV so the duplicate check and counters continue across sessions.

## Tech and layout

- Plain JavaScript, Manifest V3, no framework, no build step unless needed.
- Permissions: `activeTab`, `storage`, `scripting`, and host permissions for the three platforms only. No `<all_urls>`, no `cookies`, no `webRequest`.

```
revulens-collector/
  GEMINI.md
  README.md
  manifest.json
  src/
    content/content_script.js   # selection, bar, save
    content/bar.css
    background/service_worker.js
    popup/popup.html  popup.js
    options/options.html  options.js
    lib/language.js             # heuristic
    lib/product.js              # URL canonicalization, id mapping
    lib/csv.js                  # export and import
    lib/store.js                # storage wrapper
    lib/pii.js                  # simple warnings
  tests/
    language.test.js  product.test.js  csv.test.js  pii.test.js
  docs/
    protocol.md                 # how the researchers use it
```

## Build order

1. Scaffold the extension with manifest, popup, options, storage wrapper.
2. `csv.js` with tests (quoting, BOM, line breaks, Filipino characters).
3. `product.js` with tests (URL canonicalization, id increments per researcher, reuse on the same URL).
4. `language.js` with tests on hand-written Filipino, Taglish and English sentences. Keep the test sentences in the repo.
5. Selection bar, rating buttons, save, undo.
6. Duplicate and personal-information warnings.
7. Counters, daily log, exports and import.
8. Manual test pass on one real product page per platform. Report what works. Do not claim a platform works until it has been tried.
9. Write `docs/protocol.md` and the README.

## Out of scope for v1

- Reading the star rating from the page. A later optional step may add a per-platform adapter. Selectors differ per site and break when the site changes, so verify them by hand on the live page and keep the manual rating buttons as the fallback.
- Reading all visible reviews with one click. That is closer to scraping. Do not build it unless the advisers approve it and the platform terms allow it.
- Anything that sends data over the network.

## Relationship to RevuLens

The CSV from this tool is the input for the RevuLens loader in the main repository. The loader adds `label` (Genuine = 0) and `source` (collected). Keep the six column names above stable. The main thesis chapters do not need to change for this tool. Chapter 3 already says collection is manual or by script depending on each platform's terms. Add one sentence about the tool when the Thesis 2 chapters are updated.

## Conventions

- Short functions, clear names, no unused code.
- No analytics, no remote code, no external requests.
- Comments in plain English.
- Commit messages in imperative mood, one change each.
