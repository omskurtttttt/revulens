"""Writers for JSON and plain-English Markdown evaluation reports."""

import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any


def build_report_payload(
    *,
    model_version: str,
    encoder_name: str,
    metrics: dict[str, Any],
    latency: dict[str, Any] | None = None,
    split_name: str = "validation",
    is_synthetic: bool = False,
    generated_at: str | None = None,
) -> dict[str, Any]:
    """Assemble a structured evaluation report payload."""
    return {
        "model_version": model_version,
        "encoder_name": encoder_name,
        "split_name": split_name,
        "is_synthetic": is_synthetic,
        "generated_at": generated_at or datetime.now(UTC).isoformat(),
        "metrics": metrics,
        "latency": latency,
    }


def render_markdown_report(payload: dict[str, Any]) -> str:
    """Render an evaluation report payload as plain-English Markdown."""
    metrics = payload["metrics"]
    latency = payload.get("latency")

    lines = [
        f"# Evaluation Report: {payload['model_version']}",
        "",
        f"- **Encoder:** `{payload['encoder_name']}`",
        f"- **Split:** `{payload['split_name']}`",
        f"- **Samples:** {metrics.get('n_samples', 'n/a')}",
        f"- **Generated at:** `{payload['generated_at']}`",
    ]
    if payload.get("is_synthetic"):
        lines.extend(
            [
                "",
                "> **Synthetic fixture run:** Metrics below come from synthetic test data "
                "and must not be reported as thesis results.",
            ]
        )

    lines.extend(
        [
            "",
            "## Summary Metrics",
            "",
            "| Metric | Value |",
            "|---|---:|",
            f"| Macro-F1 | {metrics['macro_f1']:.4f} |",
            f"| Accuracy | {metrics['accuracy']:.4f} |",
            f"| CG F1 | {metrics['cg_f1']:.4f} |",
            f"| CG Precision | {metrics['cg_precision']:.4f} |",
            f"| CG Recall | {metrics['cg_recall']:.4f} |",
            f"| Genuine F1 | {metrics['genuine_f1']:.4f} |",
            f"| Genuine Precision | {metrics['genuine_precision']:.4f} |",
            f"| Genuine Recall | {metrics['genuine_recall']:.4f} |",
            f"| Brier score | {metrics['brier_score']:.4f} |",
            f"| ECE | {metrics['ece']:.4f} |",
        ]
    )

    per_lang = metrics.get("language_macro_f1") or {}
    if per_lang:
        lines.extend(
            [
                "",
                "## Language-Specific Macro-F1",
                "",
                "| Language | Macro-F1 |",
                "|---|---:|",
            ]
        )
        for lang, score in per_lang.items():
            lines.append(f"| {lang} | {score:.4f} |")

    cis = metrics.get("confidence_intervals") or {}
    if cis:
        lines.extend(
            [
                "",
                "## Bootstrap 95% Confidence Intervals",
                "",
                "| Metric | Lower | Upper |",
                "|---|---:|---:|",
            ]
        )
        for metric_name, ci in cis.items():
            lines.append(f"| {metric_name} | {ci['lower']:.4f} | {ci['upper']:.4f} |")

    if latency:
        lines.extend(
            [
                "",
                "## Latency",
                "",
                "| Statistic | Seconds |",
                "|---|---:|",
                f"| Median | {latency['median_seconds']:.6f} |",
                f"| p95 | {latency['p95_seconds']:.6f} |",
                f"| Mean | {latency['mean_seconds']:.6f} |",
                f"| Runs | {latency['n_runs']} |",
            ]
        )

    lines.append("")
    return "\n".join(lines)


def write_evaluation_reports(
    payload: dict[str, Any],
    output_dir: Path,
    *,
    basename: str = "evaluation_report",
) -> tuple[Path, Path]:
    """Write both JSON and Markdown evaluation reports into output_dir."""
    output_dir.mkdir(parents=True, exist_ok=True)
    json_path = output_dir / f"{basename}.json"
    md_path = output_dir / f"{basename}.md"

    json_path.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")
    md_path.write_text(render_markdown_report(payload), encoding="utf-8")
    return json_path, md_path
