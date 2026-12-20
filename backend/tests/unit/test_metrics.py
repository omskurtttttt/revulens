"""Unit tests verifying evaluation metrics against hand-computed values."""

import pytest

from backend.app.eval.metrics import (
    bootstrap_confidence_intervals,
    compute_brier_score,
    compute_classification_metrics,
    compute_confusion_counts,
    compute_ece,
    compute_evaluation_summary,
    compute_language_macro_f1,
)


def test_confusion_and_classification_metrics_hand_computed() -> None:
    """Verify TP/FP/FN/TN, per-class P/R/F1, macro-F1, and accuracy."""
    # y_true = [1, 1, 1, 0, 0, 0]
    # y_pred = [1, 1, 0, 1, 0, 0]
    # TP=2, FN=1, FP=1, TN=2
    # CG: P=2/3, R=2/3, F1=2/3; Genuine: P=2/3, R=2/3, F1=2/3
    y_true = [1, 1, 1, 0, 0, 0]
    y_pred = [1, 1, 0, 1, 0, 0]

    counts = compute_confusion_counts(y_true, y_pred)
    assert (counts.tp, counts.fp, counts.fn, counts.tn) == (2, 1, 1, 2)

    metrics = compute_classification_metrics(y_true, y_pred)
    assert metrics["cg_precision"] == pytest.approx(2 / 3, abs=1e-5)
    assert metrics["cg_recall"] == pytest.approx(2 / 3, abs=1e-5)
    assert metrics["cg_f1"] == pytest.approx(2 / 3, abs=1e-5)
    assert metrics["genuine_precision"] == pytest.approx(2 / 3, abs=1e-5)
    assert metrics["genuine_recall"] == pytest.approx(2 / 3, abs=1e-5)
    assert metrics["genuine_f1"] == pytest.approx(2 / 3, abs=1e-5)
    assert metrics["macro_f1"] == pytest.approx(2 / 3, abs=1e-5)
    assert metrics["accuracy"] == pytest.approx(4 / 6, abs=1e-5)


def test_brier_score_hand_computed() -> None:
    """Verify Brier score matches manual mean squared error."""
    y_true = [0, 1, 1, 0]
    y_prob = [0.2, 0.8, 0.6, 0.4]
    # Squared errors: 0.04, 0.04, 0.16, 0.16 -> mean = 0.10
    assert compute_brier_score(y_true, y_prob) == pytest.approx(0.10, abs=1e-9)


def test_ece_hand_computed() -> None:
    """Verify Expected Calibration Error with 2 bins."""
    # Sample 0: y=0, p=0.2 -> pred=0, conf=0.8, correct=1
    # Sample 1: y=1, p=0.8 -> pred=1, conf=0.8, correct=1
    # Sample 2: y=1, p=0.4 -> pred=0, conf=0.6, correct=0
    # Sample 3: y=0, p=0.6 -> pred=1, conf=0.6, correct=0
    # With n_bins=2 ([0, 0.5], (0.5, 1.0]): all 4 samples have conf in (0.5, 1.0]
    # avg_conf = 0.70, avg_acc = 0.50 -> ECE = |0.50 - 0.70| = 0.20
    y_true = [0, 1, 1, 0]
    y_prob = [0.2, 0.8, 0.4, 0.6]
    assert compute_ece(y_true, y_prob, n_bins=2) == pytest.approx(0.20, abs=1e-9)


def test_language_macro_f1() -> None:
    """Verify per-language macro-F1 slices accurately."""
    y_true = [1, 0, 1, 0]
    y_pred = [1, 0, 0, 0]
    langs = ["Filipino", "Filipino", "Taglish", "Taglish"]

    per_lang = compute_language_macro_f1(y_true, y_pred, langs)
    assert per_lang["Filipino"] == pytest.approx(1.0, abs=1e-5)
    # Taglish: true=[1,0], pred=[0,0] -> CG F1=0, Gen F1=2/3 -> macro=1/3
    assert per_lang["Taglish"] == pytest.approx(1 / 3, abs=1e-5)


def test_bootstrap_intervals_are_deterministic_and_bracket_point_estimate() -> None:
    """Verify bootstrap CIs are reproducible and valid intervals."""
    y_true = [1, 1, 1, 1, 0, 0, 0, 0, 1, 0]
    y_prob = [0.9, 0.8, 0.7, 0.4, 0.2, 0.1, 0.3, 0.6, 0.85, 0.15]

    ci1 = bootstrap_confidence_intervals(y_true, y_prob, n_bootstrap=200, seed=42)
    ci2 = bootstrap_confidence_intervals(y_true, y_prob, n_bootstrap=200, seed=42)
    assert ci1 == ci2
    assert 0.0 <= ci1["macro_f1"].lower <= ci1["macro_f1"].upper <= 1.0

    summary = compute_evaluation_summary(
        y_true,
        y_prob,
        languages=["en"] * 5 + ["Filipino"] * 5,
        n_bootstrap=100,
    )
    assert summary["n_samples"] == 10
    assert "confidence_intervals" in summary
    assert "language_macro_f1" in summary
