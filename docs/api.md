# RevuLens Backend API Reference

Base URL (development): `http://localhost:8000`

All error responses share one shape:

```json
{
  "error": {
    "code": "STRING_CODE",
    "message": "Plain-English error description."
  }
}
```

Privacy notes:
- `/classify` and `/explain` do not store selected review text.
- Request bodies and selected text are never logged.
- `/contribute` stores no IP address, username, profile, or image data.

---

## `GET /health`

Returns service health and whether a model is loaded.

```json
{
  "status": "ok",
  "model_loaded": true,
  "use_stub": true
}
```

When no model is loaded, `status` is `"degraded"` and `model_loaded` is `false`.

---

## `GET /model-info`

Returns metadata for the active model version.

```json
{
  "model_version": "stub-v0001",
  "encoder_name": "stub-hash-encoder",
  "training_date": null,
  "metrics_summary": { "stub": true }
}
```

Returns `503 MODEL_NOT_LOADED` if no model is loaded.

---

## `POST /classify`

Request:
```json
{ "text": "Selected review text." }
```

Response (`200`):
```json
{
  "label": "Likely Genuine",
  "probability_cg": 0.21,
  "confidence": 0.79,
  "low_confidence": false,
  "model_version": "v0001",
  "truncated": false,
  "language": "tl"
}
```

Notes:
- `label` is always either `"Likely Genuine"` or `"Potentially Computer-Generated"`.
- `confidence` is the probability of the predicted class.
- `low_confidence` is `true` when `|probability_cg - cutoff| <= low_confidence_half_width`.
- Empty or whitespace-only text returns `422 VALIDATION_ERROR`.
- Text longer than `MAX_WORDS` is shortened and `truncated` is set to `true`.

---

## `POST /explain`

Separate from `/classify` because SHAP takes longer to compute. The extension calls `/classify` first and `/explain` second.

Request:
```json
{ "text": "Selected review text." }
```

Response (`200`):
```json
{
  "tokens": [
    { "word": "maganda", "contribution": -0.08 }
  ],
  "base_value": 0.50,
  "direction_note": "positive contribution pushes toward Computer-Generated",
  "model_version": "v0001"
}
```

SHAP values are post-hoc explanations of model behavior, not proof that a word makes a review computer-generated.

---

## `POST /contribute`

Accepts a user-submitted review only when `consent` is `true` and stores it in the pending-data repository (`contributions` table).

Request:
```json
{
  "text": "Selected review text.",
  "consent": true,
  "source_platform": "shopee"
}
```

Allowed `source_platform` values: `"shopee"`, `"lazada"`, `"tiktok"`, `"other"`.

Response (`200`):
```json
{
  "status": "accepted",
  "reason": null,
  "contribution_id": 1
}
```

Notes:
- `consent: false` is rejected with `422 VALIDATION_ERROR`.
- Automated screening runs before eligibility; failed items are marked `rejected` with a reason.
- Any detected PII spans in rejected entries are redacted prior to storage.
- Submitted reviews are never trained on directly from this endpoint.
