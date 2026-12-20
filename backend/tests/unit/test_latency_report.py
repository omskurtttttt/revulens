"""Unit and end-to-end tests for latency benchmarking, report writing, and evaluate CLI."""

import json
from pathlib import Path

import pytest

from backend.app.eval.latency import benchmark_callable, summarize_durations
from backend.app.eval.report import (
    build_report_payload,
    render_markdown_report,
    write_evaluation_reports,
)
from backend.scripts.evaluate import main as evaluate_main
from backend.scripts.train import main as train_main

FIXTURE_PATH = Path("backend/tests/fixtures/synthetic_reviews.csv")


def test_summarize_durations_hand_computed() -> None:
    """Verify median, p95, mean, min, and max calculations."""
    summary = summarize_durations([0.1, 0.2, 0.3, 0.4, 0.5])
    assert summary.n_runs == 5
    assert summary.median_seconds == pytest.approx(0.3)
    assert summary.mean_seconds == pytest.approx(0.3)
    assert summary.min_seconds == pytest.approx(0.1)
    assert summary.max_seconds == pytest.approx(0.5)
    assert summary.p95_seconds == pytest.approx(0.48)


def test_benchmark_callable_runs_expected_repeats() -> None:
    """Verify warmup and measured repeat counts execute accurately."""
    calls = 0

    def _work() -> int:
        nonlocal calls
        calls += 1
        return calls

    summary = benchmark_callable(_work, repeats=5, warmup=2)
    assert calls == 7
    assert summary.n_runs == 5
    assert summary.median_seconds >= 0.0


def test_report_writer_flags_synthetic_runs(tmp_path: Path) -> None:
    """Verify JSON and Markdown reports include synthetic disclaimer when flagged."""
    payload = build_report_payload(
        model_version="v0001-syn",
        encoder_name="stub-hash-encoder",
        split_name="synthetic",
        is_synthetic=True,
        metrics={
            "n_samples": 20,
            "macro_f1": 0.75,
            "accuracy": 0.75,
            "cg_f1": 0.75,
            "cg_precision": 0.75,
            "cg_recall": 0.75,
            "genuine_f1": 0.75,
            "genuine_precision": 0.75,
            "genuine_recall": 0.75,
            "brier_score": 0.14,
            "ece": 0.09,
            "language_macro_f1": {"Filipino": 0.70, "Taglish": 0.80},
            "confidence_intervals": {"macro_f1": {"lower": 0.60, "upper": 0.90}},
        },
        latency={
            "n_runs": 10,
            "median_seconds": 0.01,
            "p95_seconds": 0.02,
            "mean_seconds": 0.011,
        },
    )
    md = render_markdown_report(payload)
    assert "Synthetic fixture run" in md
    assert "## Language-Specific Macro-F1" in md
    assert "## Latency" in md

    json_path, md_path = write_evaluation_reports(payload, tmp_path / "reports")
    assert json_path.exists()
    assert md_path.exists()
    loaded = json.loads(json_path.read_text(encoding="utf-8"))
    assert loaded["is_synthetic"] is True


def test_evaluate_cli_end_to_end_on_fixture(tmp_path: Path) -> None:
    """Verify evaluate.py runs on a fixture-trained stub model and writes reports."""
    model_dir = tmp_path / "model-v0001"
    report_dir = tmp_path / "eval-out"

    assert (
        train_main(
            [
                "--mode",
                "transformer_svm",
                "--train-csv",
                str(FIXTURE_PATH),
                "--output-dir",
                str(model_dir),
                "--model-version",
                "v0001-syn",
                "--use-stub",
            ]
        )
        == 0
    )

    assert (
        evaluate_main(
            [
                "--model-dir",
                str(model_dir),
                "--eval-csv",
                str(FIXTURE_PATH),
                "--output-dir",
                str(report_dir),
                "--split-name",
                "synthetic",
                "--n-bootstrap",
                "50",
                "--latency-repeats",
                "5",
                "--use-stub",
                "--synthetic",
            ]
        )
        == 0
    )

    json_report = json.loads((report_dir / "evaluation_report.json").read_text(encoding="utf-8"))
    assert json_report["model_version"] == "v0001-syn"
    assert json_report["is_synthetic"] is True
    assert json_report["latency"]["n_runs"] == 5
    assert "language_macro_f1" in json_report["metrics"]
    assert (report_dir / "evaluation_report.md").exists()
