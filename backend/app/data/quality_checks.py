"""Automated quality, language, duplicate, and PII checks for review records."""

import re
from dataclasses import dataclass, field

from backend.app.data.dedup import normalize_for_dedup
from backend.app.ml.preprocess import detect_language

_EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
_PH_PHONE_RE = re.compile(r"(?:\+?63[\s-]?|0)9\d{2}[\s-]?\d{3}[\s-]?\d{4}\b")
_LONG_DIGITS_RE = re.compile(r"\b\d{9,}\b")
_LETTER_RE = re.compile(r"[A-Za-z]")


@dataclass(frozen=True)
class QualityCheckResult:
    """Result of running automated screening checks on a single review text."""

    passed: bool
    reasons: list[str] = field(default_factory=list)
    detected_language: str = "unknown"
    pii_types: list[str] = field(default_factory=list)


def detect_pii(text: str) -> list[str]:
    """Detect simple email, phone number, and long-digit PII patterns."""
    found: list[str] = []
    if _EMAIL_RE.search(text):
        found.append("email")
    if _PH_PHONE_RE.search(text):
        found.append("phone")
    elif _LONG_DIGITS_RE.search(text):
        found.append("long_digits")
    return found


def redact_pii(text: str) -> str:
    """Replace matched PII spans with neutral placeholders."""
    redacted = _EMAIL_RE.sub("[EMAIL]", text)
    redacted = _PH_PHONE_RE.sub("[PHONE]", redacted)
    redacted = _LONG_DIGITS_RE.sub("[DIGITS]", redacted)
    return redacted


def check_review_quality(
    text: str,
    *,
    min_words: int = 3,
    allowed_languages: set[str] | None = None,
    existing_normalized: set[str] | None = None,
    reject_pii: bool = True,
) -> QualityCheckResult:
    """Run empty/short, non-alpha, PII, duplicate, and language checks on a review."""
    reasons: list[str] = []
    stripped = text.strip()
    if not stripped:
        return QualityCheckResult(
            passed=False,
            reasons=["empty_text"],
            detected_language="unknown",
            pii_types=[],
        )

    if not _LETTER_RE.search(stripped):
        reasons.append("no_alphabetic_content")

    normalized = normalize_for_dedup(stripped)
    words = normalized.split() if normalized else []
    if len(words) < min_words:
        reasons.append("too_short")

    pii_types = detect_pii(stripped)
    if reject_pii and pii_types:
        reasons.append(f"contains_pii:{','.join(pii_types)}")

    if existing_normalized is not None and normalized in existing_normalized:
        reasons.append("duplicate")

    lang = detect_language(stripped)
    if allowed_languages is not None and lang not in allowed_languages:
        reasons.append(f"disallowed_language:{lang}")

    return QualityCheckResult(
        passed=len(reasons) == 0,
        reasons=reasons,
        detected_language=lang,
        pii_types=pii_types,
    )
