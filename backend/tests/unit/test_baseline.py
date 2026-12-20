"""Unit tests for the TF-IDF (unigram + bigram) + LinearSVC baseline."""

import csv
import json
from pathlib import Path

import numpy as np
import pytest

from backend.app.ml.baseline import (
    BASELINE_ARTIFACT_NAME,
    BASELINE_METADATA_NAME,
    TfidfBaseline,
)

FIXTURE_PATH = Path("backend/tests/fixtures/synthetic_reviews.csv")


def _load_fixture_rows(limit: int = 80) -> tuple[list[str], list[int]]:
    with FIXTURE_PATH.open("r", encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))[:limit]
    return [r["text"] for r in rows], [int(r["label"]) for r in rows]


def test_tfidf_baseline_fit_predict_save_load(tmp_path: Path) -> None:
    """Verify TF-IDF baseline fits, predicts, saves, and reloads identically."""
    texts, labels = _load_fixture_rows(limit=80)
    baseline = TfidfBaseline(
        model_version="baseline-v0001",
        svm_c=1.0,
        ngram_range=(1, 2),
        random_seed=42,
    )
    baseline.fit(texts, labels)
    assert baseline.is_fitted

    preds_before = baseline.predict(texts[:10])
    scores_before = baseline.decision_function(texts[:10])
    assert set(preds_before.tolist()).issubset({0, 1})

    out_dir = tmp_path / "baseline-v0001"
    baseline.save(out_dir)
    assert (out_dir / BASELINE_ARTIFACT_NAME).exists()
    meta = json.loads((out_dir / BASELINE_METADATA_NAME).read_text(encoding="utf-8"))
    assert meta["model_type"] == "tfidf_linear_svc"
    assert meta["ngram_range"] == [1, 2]
    assert meta["training_counts"]["total"] == len(texts)

    loaded = TfidfBaseline.load(out_dir)
    assert np.array_equal(preds_before, loaded.predict(texts[:10]))
    assert np.allclose(scores_before, loaded.decision_function(texts[:10]))


def test_tfidf_baseline_rejects_unfitted_and_single_class(tmp_path: Path) -> None:
    """Verify error handling for unfitted predict/save and single-class training."""
    baseline = TfidfBaseline()
    with pytest.raises(RuntimeError):
        baseline.predict(["hello"])
    with pytest.raises(RuntimeError):
        baseline.save(tmp_path / "unfitted")
    with pytest.raises(ValueError, match="both Genuine"):
        baseline.fit(["a", "b"], [0, 0])
