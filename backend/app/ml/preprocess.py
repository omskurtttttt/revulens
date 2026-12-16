"""Text preprocessing and lightweight language detection for RevuLens."""

import re
import unicodedata
from dataclasses import dataclass
from typing import Literal

LanguageCode = Literal["en", "tl", "taglish", "unknown"]

_HTML_TAG_RE = re.compile(r"<[^>]+>")
_URL_RE = re.compile(r"(?:https?://|www\.)\S+", re.IGNORECASE)
_WHITESPACE_RE = re.compile(r"\s+")
_WORD_RE = re.compile(r"[a-z]+")

_FILIPINO_FUNCTION_WORDS = frozenset(
    {
        "ang",
        "ng",
        "sa",
        "na",
        "ay",
        "mga",
        "ko",
        "ako",
        "po",
        "naman",
        "yung",
        "hindi",
        "pero",
        "kasi",
        "sobra",
        "lang",
        "din",
        "rin",
        "at",
        "ito",
        "yan",
        "yong",
        "maganda",
        "maayos",
        "mabilis",
        "salamat",
        "sulit",
        "talaga",
        "grabe",
        "nung",
        "kaya",
        "wala",
        "meron",
    }
)

_ENGLISH_FUNCTION_WORDS = frozenset(
    {
        "the",
        "is",
        "are",
        "was",
        "were",
        "and",
        "but",
        "for",
        "with",
        "this",
        "that",
        "very",
        "good",
        "great",
        "nice",
        "fast",
        "not",
        "have",
        "has",
        "would",
        "recommend",
        "it",
        "of",
        "to",
        "in",
        "my",
    }
)


@dataclass(frozen=True)
class PreprocessResult:
    """Result of preprocessing a review text."""

    text: str
    truncated: bool
    original_word_count: int
    final_word_count: int


def _strip_punctuation(text: str) -> str:
    """Replace punctuation and symbol characters with spaces while keeping letters/digits."""
    chars: list[str] = []
    for ch in text:
        category = unicodedata.category(ch)
        if category.startswith(("P", "S")):
            chars.append(" ")
        else:
            chars.append(ch)
    return "".join(chars)


def clean_text(text: str) -> str:
    """Lowercase, strip HTML and URLs, strip punctuation, and collapse whitespace."""
    lowered = text.lower()
    no_html = _HTML_TAG_RE.sub(" ", lowered)
    no_urls = _URL_RE.sub(" ", no_html)
    no_punct = _strip_punctuation(no_urls)
    return _WHITESPACE_RE.sub(" ", no_punct).strip()


def preprocess_text(text: str, max_words: int | None = None) -> PreprocessResult:
    """Clean review text and optionally truncate to max_words."""
    if max_words is not None and max_words <= 0:
        raise ValueError("max_words must be a positive integer.")

    cleaned = clean_text(text)
    words = cleaned.split() if cleaned else []
    original_count = len(words)

    if max_words is not None and original_count > max_words:
        kept_words = words[:max_words]
        return PreprocessResult(
            text=" ".join(kept_words),
            truncated=True,
            original_word_count=original_count,
            final_word_count=len(kept_words),
        )

    return PreprocessResult(
        text=cleaned,
        truncated=False,
        original_word_count=original_count,
        final_word_count=original_count,
    )


def detect_language(text: str) -> LanguageCode:
    """Classify text as 'en', 'tl', 'taglish', or 'unknown' using function-word hits."""
    cleaned = clean_text(text)
    if not cleaned:
        return "unknown"

    tokens = _WORD_RE.findall(cleaned)
    if not tokens:
        return "unknown"

    tl_hits = sum(1 for tok in tokens if tok in _FILIPINO_FUNCTION_WORDS)
    en_hits = sum(1 for tok in tokens if tok in _ENGLISH_FUNCTION_WORDS)

    if tl_hits == 0 and en_hits == 0:
        return "unknown"
    if tl_hits > 0 and en_hits == 0:
        return "tl"
    if en_hits > 0 and tl_hits == 0:
        return "en"
    return "taglish"
