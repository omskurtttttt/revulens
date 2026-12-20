"""Unit tests for deduplication and automated review quality checks."""

import pytest

from backend.app.data.dedup import (
    deduplicate_exact,
    deduplicate_near,
    find_near_duplicate_clusters,
    token_jaccard_similarity,
)
from backend.app.data.quality_checks import check_review_quality, detect_pii, redact_pii
from backend.app.data.schema import LABEL_GENUINE, DatasetRecord


def _make_record(text: str, product_id: str) -> DatasetRecord:
    return DatasetRecord(
        text=text,
        rating=5,
        category="Gadgets",
        platform="shopee",
        language="Filipino",
        product_id=product_id,
        label=LABEL_GENUINE,
        source="collected",
        batch_id=None,
    )


def test_exact_and_near_deduplication() -> None:
    """Verify exact normalization dedup and Jaccard near-duplicate clustering."""
    r1 = _make_record("Maganda ang item at mabilis dumating!", "P1")
    r2 = _make_record("  maganda   ang item at mabilis dumating  ", "P2")
    r3 = _make_record("Maganda ang item at mabilis dumating po", "P3")
    r4 = _make_record("Hindi maayos ang packaging pagbukas ko ng box", "P4")

    kept_exact, dup_exact = deduplicate_exact([r1, r2, r3, r4])
    assert len(kept_exact) == 3
    assert len(dup_exact) == 1

    assert token_jaccard_similarity(r1.text, r3.text) >= 0.80
    clusters = find_near_duplicate_clusters([r1.text, r3.text, r4.text], threshold=0.80)
    assert clusters[0] == clusters[1]
    assert clusters[0] != clusters[2]

    kept_near, dup_near = deduplicate_near([r1, r3, r4], threshold=0.80)
    assert len(kept_near) == 2
    assert len(dup_near) == 1


def test_pii_detection_and_redaction() -> None:
    """Verify email, PH phone number, and long-digit PII detection and redaction."""
    email_text = "Contact me at buyer@example.com for details."
    assert detect_pii(email_text) == ["email"]
    assert "[EMAIL]" in redact_pii(email_text)

    phone_text = "Text me at 0917-123-4567 about the order."
    assert detect_pii(phone_text) == ["phone"]
    assert "[PHONE]" in redact_pii(phone_text)

    digits_text = "My tracking reference is 123456789012 please check."
    assert detect_pii(digits_text) == ["long_digits"]
    assert "[DIGITS]" in redact_pii(digits_text)


def test_quality_checks_flag_reasons() -> None:
    """Verify empty, short, non-alpha, PII, duplicate, and disallowed language flags."""
    assert not check_review_quality("   ").passed
    assert "empty_text" in check_review_quality("   ").reasons

    emoji_res = check_review_quality("12345 !!!")
    assert not emoji_res.passed
    assert "no_alphabetic_content" in emoji_res.reasons

    short_res = check_review_quality("Ok po", min_words=3)
    assert not short_res.passed
    assert "too_short" in short_res.reasons

    pii_res = check_review_quality("Email me at test@example.com please")
    assert not pii_res.passed
    assert any(r.startswith("contains_pii:") for r in pii_res.reasons)

    dup_res = check_review_quality(
        "Maganda ang quality ng item",
        existing_normalized={"maganda ang quality ng item"},
    )
    assert not dup_res.passed
    assert "duplicate" in dup_res.reasons

    lang_res = check_review_quality(
        "The product is very good and fast.",
        allowed_languages={"tl", "taglish"},
    )
    assert not lang_res.passed
    assert "disallowed_language:en" in lang_res.reasons

    ok_res = check_review_quality(
        "Maayos naman ang item at mabilis dumating.",
        allowed_languages={"tl", "taglish"},
    )
    assert ok_res.passed
    assert ok_res.reasons == []
    assert ok_res.detected_language == "tl"


def test_near_dup_rejects_invalid_threshold() -> None:
    """Verify threshold out of (0, 1] raises ValueError."""
    with pytest.raises(ValueError):
        find_near_duplicate_clusters(["a"], threshold=0.0)
