"""Integration tests for backend/scripts/train.py CLI and test-partition isolation."""

import csv
import json
from pathlib import Path

import pytest

from backend.app.ml.baseline import BASELINE_ARTIFACT_NAME, BASELINE_METADATA_NAME
from backend.app.ml.pipeline import METADATA_FILE_NAME, PIPELINE_ARTIFACT_NAME
from backend.scripts.train import load_training_csv, main

FIXTURE_PATH = Path("backend/tests/fixtures/synthetic_reviews.csv")


def test_train_script_transformer_svm_with_stub(tmp_path: Path) -> None:
    """Verify train.py trains and saves a calibrated SVM pipeline using the stub encoder."""
    out_dir = tmp_path / "svm-v0001"
    exit_code = main(
        [
            "--mode",
            "transformer_svm",
            "--train-csv",
            str(FIXTURE_PATH),
            "--val-csv",
            str(FIXTURE_PATH),
            "--output-dir",
            str(out_dir),
            "--model-version",
            "v0001-test",
            "--use-stub",
        ]
    )
    assert exit_code == 0
    assert (out_dir / PIPELINE_ARTIFACT_NAME).exists()
    meta = json.loads((out_dir / METADATA_FILE_NAME).read_text(encoding="utf-8"))
    assert meta["model_version"] == "v0001-test"
    assert meta["encoder_name"] == "stub-hash-encoder"
    assert "macro_f1" in meta["validation_metrics"]


def test_train_script_tfidf_baseline(tmp_path: Path) -> None:
    """Verify train.py trains and saves a TF-IDF + LinearSVC baseline."""
    out_dir = tmp_path / "baseline-v0001"
    exit_code = main(
        [
            "--mode",
            "tfidf_baseline",
            "--train-csv",
            str(FIXTURE_PATH),
            "--val-csv",
            str(FIXTURE_PATH),
            "--output-dir",
            str(out_dir),
            "--model-version",
            "baseline-v0001",
        ]
    )
    assert exit_code == 0
    assert (out_dir / BASELINE_ARTIFACT_NAME).exists()
    meta = json.loads((out_dir / BASELINE_METADATA_NAME).read_text(encoding="utf-8"))
    assert meta["model_type"] == "tfidf_linear_svc"
    assert "accuracy" in meta["validation_metrics"]


def test_train_script_refuses_test_partition_paths_and_rows(tmp_path: Path) -> None:
    """Verify train.py refuses both test filenames and rows labeled split='test'."""
    test_file = tmp_path / "local_test.csv"
    test_file.write_text("text,label\nhello,0\n", encoding="utf-8")
    with pytest.raises(ValueError, match="test partition"):
        load_training_csv(test_file)

    mixed_file = tmp_path / "train_with_leak.csv"
    with mixed_file.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["text", "label", "split"])
        writer.writeheader()
        writer.writerow({"text": "ok", "label": "0", "split": "train"})
        writer.writerow({"text": "leak", "label": "1", "split": "test"})
    with pytest.raises(ValueError, match="split='test'"):
        load_training_csv(mixed_file)
