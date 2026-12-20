"""Classification, calibration, per-language, and bootstrap confidence-interval metrics."""

from dataclasses import asdict, dataclass
from typing import Any

import numpy as np
from numpy.typing import NDArray

from backend.app.data.schema import LABEL_COMPUTER_GENERATED, LABEL_GENUINE


@dataclass(frozen=True)
class BinaryCounts:
    """Confusion-matrix counts for binary classification (CG=1 positive)."""

    tp: int
    fp: int
    fn: int
    tn: int


@dataclass(frozen=True)
class ConfidenceInterval:
    """Bootstrap confidence interval summary."""

    lower: float
    upper: float
    confidence_level: float = 0.95


def _safe_div(num: float, denom: float) -> float:
    return num / denom if denom > 0.0 else 0.0


def _validate_inputs(
    y_true: NDArray[np.int64],
    y_pred: NDArray[np.int64],
    y_prob_cg: NDArray[np.float64] | None = None,
) -> None:
    if y_true.ndim != 1 or y_pred.ndim != 1:
        raise ValueError("y_true and y_pred must be 1D arrays.")
    if len(y_true) == 0:
        raise ValueError("Input arrays must not be empty.")
    if len(y_true) != len(y_pred):
        raise ValueError("y_true and y_pred must have the same length.")
    if y_prob_cg is not None:
        if y_prob_cg.ndim != 1 or len(y_prob_cg) != len(y_true):
            raise ValueError("y_prob_cg must be a 1D array matching y_true length.")


def compute_confusion_counts(
    y_true: list[int] | NDArray[np.int64],
    y_pred: list[int] | NDArray[np.int64],
) -> BinaryCounts:
    """Compute TP, FP, FN, TN with Computer-Generated (1) as the positive class."""
    yt = np.asarray(y_true, dtype=np.int64)
    yp = np.asarray(y_pred, dtype=np.int64)
    _validate_inputs(yt, yp)

    tp = int(np.sum((yt == LABEL_COMPUTER_GENERATED) & (yp == LABEL_COMPUTER_GENERATED)))
    fp = int(np.sum((yt == LABEL_GENUINE) & (yp == LABEL_COMPUTER_GENERATED)))
    fn = int(np.sum((yt == LABEL_COMPUTER_GENERATED) & (yp == LABEL_GENUINE)))
    tn = int(np.sum((yt == LABEL_GENUINE) & (yp == LABEL_GENUINE)))
    return BinaryCounts(tp=tp, fp=fp, fn=fn, tn=tn)


def precision_recall_f1(tp: int, fp: int, fn: int) -> tuple[float, float, float]:
    """Return (precision, recall, f1) from binary confusion counts."""
    precision = _safe_div(float(tp), float(tp + fp))
    recall = _safe_div(float(tp), float(tp + fn))
    f1 = _safe_div(2.0 * precision * recall, precision + recall)
    return precision, recall, f1


def compute_classification_metrics(
    y_true: list[int] | NDArray[np.int64],
    y_pred: list[int] | NDArray[np.int64],
) -> dict[str, float]:
    """Compute per-class P/R/F1, macro-F1, and accuracy."""
    yt = np.asarray(y_true, dtype=np.int64)
    yp = np.asarray(y_pred, dtype=np.int64)
    counts = compute_confusion_counts(yt, yp)

    cg_p, cg_r, cg_f1 = precision_recall_f1(counts.tp, counts.fp, counts.fn)
    gen_p, gen_r, gen_f1 = precision_recall_f1(counts.tn, counts.fn, counts.fp)
    macro_f1 = 0.5 * (cg_f1 + gen_f1)
    accuracy = _safe_div(float(counts.tp + counts.tn), float(len(yt)))

    return {
        "cg_precision": round(cg_p, 6),
        "cg_recall": round(cg_r, 6),
        "cg_f1": round(cg_f1, 6),
        "genuine_precision": round(gen_p, 6),
        "genuine_recall": round(gen_r, 6),
        "genuine_f1": round(gen_f1, 6),
        "macro_f1": round(macro_f1, 6),
        "accuracy": round(accuracy, 6),
    }


def compute_brier_score(
    y_true: list[int] | NDArray[np.int64],
    y_prob_cg: list[float] | NDArray[np.float64],
) -> float:
    """Compute Brier score: mean squared error between predicted P(CG) and binary labels."""
    yt = np.asarray(y_true, dtype=np.float64)
    yp = np.asarray(y_prob_cg, dtype=np.float64)
    if yt.ndim != 1 or yp.ndim != 1 or len(yt) == 0 or len(yt) != len(yp):
        raise ValueError("y_true and y_prob_cg must be non-empty 1D arrays of equal length.")
    return float(np.mean((yp - yt) ** 2))


def compute_ece(
    y_true: list[int] | NDArray[np.int64],
    y_prob_cg: list[float] | NDArray[np.float64],
    n_bins: int = 10,
) -> float:
    """Compute Expected Calibration Error (ECE) over equal-width confidence bins."""
    if n_bins <= 0:
        raise ValueError("n_bins must be positive.")

    yt = np.asarray(y_true, dtype=np.int64)
    yp = np.asarray(y_prob_cg, dtype=np.float64)
    if yt.ndim != 1 or yp.ndim != 1 or len(yt) == 0 or len(yt) != len(yp):
        raise ValueError("y_true and y_prob_cg must be non-empty 1D arrays of equal length.")

    predicted = (yp >= 0.5).astype(np.int64)
    confidences = np.where(predicted == 1, yp, 1.0 - yp)
    correct = (predicted == yt).astype(np.float64)

    bin_edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    total = float(len(yt))

    for i in range(n_bins):
        low, high = bin_edges[i], bin_edges[i + 1]
        if i == 0:
            in_bin = (confidences >= low) & (confidences <= high)
        else:
            in_bin = (confidences > low) & (confidences <= high)
        count = int(np.sum(in_bin))
        if count == 0:
            continue
        avg_conf = float(np.mean(confidences[in_bin]))
        avg_acc = float(np.mean(correct[in_bin]))
        ece += (count / total) * abs(avg_acc - avg_conf)

    return float(ece)


def compute_language_macro_f1(
    y_true: list[int] | NDArray[np.int64],
    y_pred: list[int] | NDArray[np.int64],
    languages: list[str],
) -> dict[str, float]:
    """Compute macro-F1 separately for each language present in languages."""
    yt = np.asarray(y_true, dtype=np.int64)
    yp = np.asarray(y_pred, dtype=np.int64)
    _validate_inputs(yt, yp)
    if len(languages) != len(yt):
        raise ValueError("languages must match the length of y_true and y_pred.")

    results: dict[str, float] = {}
    unique_langs = sorted(set(languages))
    for lang in unique_langs:
        mask = np.array([item == lang for item in languages], dtype=bool)
        lang_metrics = compute_classification_metrics(yt[mask], yp[mask])
        results[lang] = lang_metrics["macro_f1"]
    return results


def bootstrap_confidence_intervals(
    y_true: list[int] | NDArray[np.int64],
    y_prob_cg: list[float] | NDArray[np.float64],
    *,
    cutoff: float = 0.50,
    n_bootstrap: int = 500,
    confidence_level: float = 0.95,
    seed: int = 42,
) -> dict[str, ConfidenceInterval]:
    """Compute deterministic bootstrap confidence intervals for main evaluation metrics."""
    if n_bootstrap <= 0:
        raise ValueError("n_bootstrap must be positive.")
    if not (0.0 < confidence_level < 1.0):
        raise ValueError("confidence_level must be strictly between 0 and 1.")

    yt = np.asarray(y_true, dtype=np.int64)
    yp = np.asarray(y_prob_cg, dtype=np.float64)
    if yt.ndim != 1 or yp.ndim != 1 or len(yt) == 0 or len(yt) != len(yp):
        raise ValueError("y_true and y_prob_cg must be non-empty 1D arrays of equal length.")

    rng = np.random.default_rng(seed)
    n = len(yt)
    samples: dict[str, list[float]] = {
        "macro_f1": [],
        "cg_f1": [],
        "genuine_f1": [],
        "accuracy": [],
        "brier_score": [],
    }

    for _ in range(n_bootstrap):
        idx = rng.integers(0, n, size=n)
        yt_b = yt[idx]
        yp_b = yp[idx]
        pred_b = (yp_b >= cutoff).astype(np.int64)
        cls_m = compute_classification_metrics(yt_b, pred_b)
        samples["macro_f1"].append(cls_m["macro_f1"])
        samples["cg_f1"].append(cls_m["cg_f1"])
        samples["genuine_f1"].append(cls_m["genuine_f1"])
        samples["accuracy"].append(cls_m["accuracy"])
        samples["brier_score"].append(compute_brier_score(yt_b, yp_b))

    alpha = 1.0 - confidence_level
    lower_q = (alpha / 2.0) * 100.0
    upper_q = (1.0 - alpha / 2.0) * 100.0

    intervals: dict[str, ConfidenceInterval] = {}
    for metric_name, values in samples.items():
        arr = np.asarray(values, dtype=np.float64)
        intervals[metric_name] = ConfidenceInterval(
            lower=round(float(np.percentile(arr, lower_q)), 6),
            upper=round(float(np.percentile(arr, upper_q)), 6),
            confidence_level=confidence_level,
        )
    return intervals


def compute_evaluation_summary(
    y_true: list[int] | NDArray[np.int64],
    y_prob_cg: list[float] | NDArray[np.float64],
    *,
    languages: list[str] | None = None,
    cutoff: float = 0.50,
    n_bins: int = 10,
    n_bootstrap: int = 500,
    seed: int = 42,
) -> dict[str, Any]:
    """Compute full classification, calibration, per-language, and bootstrap CI summary."""
    yt = np.asarray(y_true, dtype=np.int64)
    yp = np.asarray(y_prob_cg, dtype=np.float64)
    preds = (yp >= cutoff).astype(np.int64)

    summary: dict[str, Any] = dict(compute_classification_metrics(yt, preds))
    summary["brier_score"] = round(compute_brier_score(yt, yp), 6)
    summary["ece"] = round(compute_ece(yt, yp, n_bins=n_bins), 6)
    summary["n_samples"] = int(len(yt))
    summary["cutoff"] = cutoff

    if languages is not None:
        summary["language_macro_f1"] = compute_language_macro_f1(yt, preds, languages)

    intervals = bootstrap_confidence_intervals(
        yt,
        yp,
        cutoff=cutoff,
        n_bootstrap=n_bootstrap,
        seed=seed,
    )
    summary["confidence_intervals"] = {k: asdict(v) for k, v in intervals.items()}
    return summary
