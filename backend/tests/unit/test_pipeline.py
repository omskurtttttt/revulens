"""Unit and fixture tests for the calibrated SVM pipeline and metadata persistence."""

import csv
import json
from pathlib import Path

import numpy as np
import pytest

from backend.app.ml.pipeline import (
    LABEL_TEXT_CG,
    LABEL_TEXT_GENUINE,
    METADATA_FILE_NAME,
    PIPELINE_ARTIFACT_NAME,
    CalibratedSVMPipeline,
)
from backend.app.ml.stub import StubEncoder

FIXTURE_PATH = Path("backend/tests/fixtures/synthetic_reviews.csv")


def _load_fixture_texts_and_labels(limit: int = 80) -> tuple[list[str], list[int]]:
    with FIXTURE_PATH.open("r", encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))[:limit]
    return [r["text"] for r in rows], [int(r["label"]) for r in rows]


def test_pipeline_fit_predict_save_load_on_fixture(tmp_path: Path) -> None:
    """Verify fit, calibrated probabilities, save, and load round-trip on the fixture."""
    texts, labels = _load_fixture_texts_and_labels(limit=100)
    encoder = StubEncoder(dim=32)
    embeddings = np.asarray(encoder.embed(texts), dtype=np.float32)

    pipeline = CalibratedSVMPipeline(
        model_version="v0001-fixture",
        encoder_name="stub-hash-encoder",
        svm_c=0.5,
        cutoff=0.50,
        low_confidence_half_width=0.10,
        random_seed=42,
        calibration_cv=3,
    )
    pipeline.fit(
        embeddings,
        labels,
        training_texts=texts,
        validation_metrics={"macro_f1": None},
    )

    assert pipeline.is_fitted
    probs_before = pipeline.predict_proba(embeddings)
    assert probs_before.shape == (len(texts), 2)
    assert np.all((probs_before >= 0.0) & (probs_before <= 1.0))
    assert np.allclose(probs_before.sum(axis=1), 1.0)

    single = pipeline.predict_single(embeddings[0])
    assert single.label in {LABEL_TEXT_GENUINE, LABEL_TEXT_CG}
    assert single.model_version == "v0001-fixture"

    version_dir = tmp_path / "v0001-fixture"
    pipeline.save(version_dir)

    assert (version_dir / PIPELINE_ARTIFACT_NAME).exists()
    meta_path = version_dir / METADATA_FILE_NAME
    assert meta_path.exists()

    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    assert meta["model_version"] == "v0001-fixture"
    assert meta["encoder_name"] == "stub-hash-encoder"
    assert meta["svm_c"] == 0.5
    assert meta["cutoff"] == 0.50
    assert meta["low_confidence_half_width"] == 0.10
    assert meta["random_seed"] == 42
    assert meta["training_counts"]["total"] == len(texts)
    assert len(meta["training_data_hash"]) == 64
    assert meta["training_date"]

    loaded = CalibratedSVMPipeline.load(version_dir)
    probs_after = loaded.predict_proba(embeddings)
    assert np.allclose(probs_before, probs_after)
    assert loaded.metadata is not None
    assert loaded.metadata.training_data_hash == meta["training_data_hash"]


def test_pipeline_unfitted_errors(tmp_path: Path) -> None:
    """Verify unfitted pipeline rejects predict and save calls."""
    pipeline = CalibratedSVMPipeline()
    with pytest.raises(RuntimeError):
        pipeline.predict_proba(np.zeros((2, 4), dtype=np.float32))
    with pytest.raises(RuntimeError):
        pipeline.save(tmp_path / "unfitted")


def test_pipeline_requires_both_classes() -> None:
    """Verify fitting with a single class raises ValueError."""
    pipeline = CalibratedSVMPipeline()
    x = np.ones((6, 4), dtype=np.float32)
    y = [0, 0, 0, 0, 0, 0]
    with pytest.raises(ValueError, match="both Genuine"):
        pipeline.fit(x, y)
