"""Tests verifying default and acceptance YAML configuration files parse cleanly."""

from pathlib import Path
from typing import Any

import yaml

ROOT_DIR = Path(__file__).resolve().parents[3]


def test_default_yaml_parses() -> None:
    """Verify config/default.yaml parses and contains expected top-level sections."""
    raw: Any = yaml.safe_load((ROOT_DIR / "config" / "default.yaml").read_text(encoding="utf-8"))
    assert isinstance(raw, dict)
    assert set(raw.keys()) >= {"app", "model", "paths", "retrain", "extension"}
    assert raw["model"]["encoder_name"] == "distilbert-base-multilingual-cased"
    assert raw["model"]["cutoff"] == 0.50


def test_acceptance_yaml_parses_proposed_thresholds() -> None:
    """Verify config/acceptance.yaml parses and preserves proposed Table 3 thresholds."""
    raw: Any = yaml.safe_load((ROOT_DIR / "config" / "acceptance.yaml").read_text(encoding="utf-8"))
    assert isinstance(raw, dict)
    assert raw["status"] == "proposed"
    assert raw["metrics"]["cg_f1_min"] == 0.85
    assert raw["metrics"]["cg_precision_min"] == 0.85
    assert raw["metrics"]["cg_recall_min"] == 0.80
    assert raw["metrics"]["macro_f1_min"] == 0.82
    assert raw["metrics"]["brier_score_max"] == 0.15
    assert raw["metrics"]["ece_max"] == 0.10
    assert raw["latency"]["median_seconds_max"] == 3.0
    assert raw["latency"]["p95_seconds_max"] == 5.0
    assert raw["regression"]["allowed_drop_vs_previous"] == 0.03
