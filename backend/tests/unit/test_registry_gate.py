"""Unit tests for ModelRegistry and Table 3 acceptance gate evaluation."""

import json
from pathlib import Path
from typing import Any

import pytest

from backend.app.ml.pipeline import METADATA_FILE_NAME
from backend.app.ml.registry import ModelRegistry
from backend.app.retrain.gate import evaluate_gate


def _write_fake_version(models_dir: Path, version: str, encoder: str = "stub") -> Path:
    vdir = models_dir / version
    vdir.mkdir(parents=True, exist_ok=True)
    meta = {
        "model_version": version,
        "encoder_name": encoder,
        "training_date": "2026-12-25T00:00:00+00:00",
    }
    (vdir / METADATA_FILE_NAME).write_text(json.dumps(meta), encoding="utf-8")
    return vdir


def _strong_metrics() -> dict[str, Any]:
    return {
        "cg_f1": 0.90,
        "cg_precision": 0.91,
        "cg_recall": 0.89,
        "genuine_f1": 0.88,
        "genuine_precision": 0.87,
        "genuine_recall": 0.89,
        "macro_f1": 0.89,
        "accuracy": 0.89,
        "brier_score": 0.08,
        "ece": 0.05,
        "language_macro_f1": {"Filipino": 0.86, "Taglish": 0.87, "en": 0.91},
    }


def test_registry_versioning_active_pointer_and_rollback(tmp_path: Path) -> None:
    """Verify sequential naming, active pointer switching, and rollback."""
    registry = ModelRegistry(tmp_path / "models")
    assert registry.get_active() is None
    assert registry.next_version_name() == "v0001"

    _write_fake_version(registry.models_dir, "v0001")
    registry.set_active("v0001")
    active = registry.get_active()
    assert active is not None and active.version == "v0001"
    assert registry.next_version_name() == "v0002"

    _write_fake_version(registry.models_dir, "v0002")
    registry.set_active("v0002")
    active = registry.get_active()
    assert active is not None and active.version == "v0002"
    assert registry.list_versions() == ["v0001", "v0002"]

    rolled = registry.rollback()
    assert rolled.version == "v0001"
    active_after = registry.get_active()
    assert active_after is not None and active_after.version == "v0001"

    with pytest.raises(RuntimeError, match="No previous model"):
        registry.rollback()


def test_gate_passes_when_all_table_3_thresholds_met() -> None:
    """Verify gate returns passed=True when candidate clears every Table 3 threshold."""
    result = evaluate_gate(
        _strong_metrics(),
        previous_metrics=_strong_metrics(),
        latency={"median_seconds": 0.5, "p95_seconds": 1.2},
    )
    assert result.passed is True
    assert result.failed_reasons == []
    assert result.acceptance_status == "proposed"


def test_gate_fails_with_clear_breakdown_on_threshold_and_regression_violations() -> None:
    """Verify gate fails and reports specific metrics below threshold or regressed."""
    weak = _strong_metrics()
    weak["cg_recall"] = 0.72
    weak["brier_score"] = 0.22
    weak["macro_f1"] = 0.84
    weak["language_macro_f1"]["Taglish"] = 0.70

    prev = _strong_metrics()
    prev["macro_f1"] = 0.90  # drop = 0.06 > allowed 0.03

    result = evaluate_gate(
        weak,
        previous_metrics=prev,
        latency={"median_seconds": 3.5, "p95_seconds": 6.0},
    )
    assert result.passed is False
    failed_names = {c.name for c in result.checks if not c.passed}
    assert "cg_recall" in failed_names
    assert "brier_score" in failed_names
    assert "language_macro_f1[Taglish]" in failed_names
    assert "latency_median_seconds" in failed_names
    assert "latency_p95_seconds" in failed_names
    assert "macro_f1_drop_vs_previous" in failed_names
