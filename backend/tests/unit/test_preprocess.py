"""Unit tests for text preprocessing and language detection."""

import pytest

from backend.app.ml.preprocess import clean_text, detect_language, preprocess_text


def test_clean_text_pipeline_order() -> None:
    """Verify lowercase, HTML/URL stripping, punctuation removal, and whitespace collapse."""
    raw = "  <p>Maganda!! Check https://shopee.ph/item/123 &amp; www.example.com now...</p>\n"
    cleaned = clean_text(raw)
    assert cleaned == "maganda check amp now"


def test_preprocess_text_truncation() -> None:
    """Verify max_words truncates cleanly and sets truncated=True."""
    text = "one two three four five"
    res = preprocess_text(text, max_words=3)
    assert res.text == "one two three"
    assert res.truncated is True
    assert res.original_word_count == 5
    assert res.final_word_count == 3


def test_preprocess_text_no_truncation_within_limit() -> None:
    """Verify truncated=False when word count is within max_words."""
    res = preprocess_text("mabilis ang delivery!", max_words=10)
    assert res.text == "mabilis ang delivery"
    assert res.truncated is False
    assert res.original_word_count == 3


def test_preprocess_rejects_non_positive_max_words() -> None:
    """Verify max_words <= 0 raises ValueError."""
    with pytest.raises(ValueError):
        preprocess_text("test text", max_words=0)


def test_detect_language_categories() -> None:
    """Verify en, tl, taglish, and unknown detection."""
    assert detect_language("The product quality is very good and fast delivery.") == "en"
    assert detect_language("Maganda ang item na ito at mabilis ang pagdating po.") == "tl"
    assert detect_language("Super nice quality ng item pero medyo maliit lang.") == "taglish"
    assert detect_language("12345 !!!") == "unknown"
