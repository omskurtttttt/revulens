"""Unit tests for validation encoder comparison and Table 3 threshold locking."""

import json
from pathlib import Path

import pytest
import yaml

from backend.scripts.compare_encoders import (
    compare_encoders,
    lock_acceptance_config,
)

FIXTURE_PATH = Path("backend/tests/fixtures/synthetic_reviews.csv")


def test_compare_encoders_on_fixture_writes_reports(tmp_path: Path) -> None:
    """Verify compare_encoders runs in stub mode and emits JSON and Markdown tables."""
    out_dir = tmp_path / "comparison"
    payload = compare_encoders(
        train_csv=FIXTURE_PATH,
        val_csv=FIXTURE_PATH,
        encoders=["distilbert-base-multilingual-cased", "xlm-roberta-base"],
        output_dir=out_dir,
        n_bootstrap=30,
        use_stub=True,
        is_synthetic=True,
    )
    assert len(payload["candidates"]) == 2
    assert (out_dir / "encoder_comparison.json").exists()
    md_text = (out_dir / "encoder_comparison.md").read_text(encoding="utf-8")
    assert "Synthetic fixture run" in md_text
    assert "distilbert-base-multilingual-cased" in md_text
    assert "xlm-roberta-base" in md_text

    loaded = json.loads((out_dir / "encoder_comparison.json").read_text(encoding="utf-8"))
    assert loaded["is_synthetic"] is True


def test_compare_encoders_refuses_test_partition(tmp_path: Path) -> None:
    """Verify test partition paths are rejected."""
    test_csv = tmp_path / "local_test.csv"
    test_csv.write_text("text,label\nhello,0\n", encoding="utf-8")
    with pytest.raises(ValueError, match="test partition"):
        compare_encoders(
            train_csv=FIXTURE_PATH,
            val_csv=test_csv,
            encoders=["distilbert-base-multilingual-cased"],
            output_dir=tmp_path / "out",
            use_stub=True,
        )


def test_lock_acceptance_config_requires_rationale_and_locks(tmp_path: Path) -> None:
    """Verify threshold lock writes status='locked', timestamp, and rationale."""
    src = tmp_path / "acceptance.yaml"
    src.write_text(
        "status: proposed\nlocked_at: null\nrationale: initial\nmetrics:\n  macro_f1_min: 0.82\n",
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="rationale"):
        lock_acceptance_config(src, rationale="   ")

    locked_path = lock_acceptance_config(
        src,
        rationale="Locked after preliminary validation before test evaluation.",
        output_path=tmp_path / "acceptance.locked.yaml",
    )
    data = yaml.safe_load(locked_path.read_text(encoding="utf-8"))
    assert data["status"] == "locked"
    assert data["locked_at"] is not None
    assert "preliminary validation" in data["rationale"]
    assert data["metrics"]["macro_f1_min"] == 0.82
