"""Unit tests for the deterministic stub encoder and classifier."""

import math

import pytest

from backend.app.ml.stub import StubClassifier, StubEncoder


def test_stub_encoder_is_deterministic_and_normalized() -> None:
    """Verify StubEncoder returns identical unit-norm vectors for the same input."""
    enc = StubEncoder(dim=32)
    v1 = enc.embed_one("Maganda ang item at mabilis ang delivery.")
    v2 = enc.embed_one("Maganda ang item at mabilis ang delivery.")
    assert v1 == v2
    assert len(v1) == 32
    assert math.isclose(math.sqrt(sum(x * x for x in v1)), 1.0, rel_tol=1e-6)


def test_stub_encoder_rejects_non_positive_dim() -> None:
    """Verify invalid embedding dimension raises ValueError."""
    with pytest.raises(ValueError):
        StubEncoder(dim=0)


def test_stub_classifier_is_deterministic_and_separates_cues() -> None:
    """Verify stub probabilities are deterministic and respond to cue tokens."""
    clf = StubClassifier()
    cg_pred = clf.classify(
        "This product exceeded expectations with flawless craftsmanship and outstanding results."
    )
    gen_pred = clf.classify("Okay naman yung item, mabilis dumating at sulit po salamat.")

    assert cg_pred.label == "Potentially Computer-Generated"
    assert gen_pred.label == "Likely Genuine"
    assert cg_pred.probability_cg > gen_pred.probability_cg
    assert cg_pred.confidence == pytest.approx(cg_pred.probability_cg)
    assert gen_pred.confidence == pytest.approx(1.0 - gen_pred.probability_cg)


def test_stub_classifier_truncation_and_low_confidence() -> None:
    """Verify max_words sets truncated=True and band checks low_confidence."""
    clf = StubClassifier()
    long_text = " ".join(["maganda"] * 10)
    pred = clf.classify(long_text, max_words=5, low_confidence_half_width=0.50)
    assert pred.truncated is True
    assert pred.low_confidence is True
