"""Compare candidate encoders on the validation split and lock Table 3 acceptance thresholds.

Never reads or tunes on the test partition.
"""

import argparse
import csv
import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from backend.app.config import get_settings
from backend.app.eval.metrics import compute_evaluation_summary
from backend.app.ml.encoder import FrozenTransformerEncoder
from backend.app.ml.pipeline import CalibratedSVMPipeline
from backend.app.ml.stub import StubEncoder
from backend.app.retrain.gate import DEFAULT_ACCEPTANCE_PATH, evaluate_gate

DEFAULT_CANDIDATES: tuple[str, ...] = (
    "distilbert-base-multilingual-cased",
    "xlm-roberta-base",
)


def _reject_test_partition_path(csv_path: Path) -> None:
    stem = csv_path.stem.lower()
    if stem == "test" or stem.endswith("_test") or stem.startswith("test_"):
        raise ValueError(
            f"Refusing to read test partition '{csv_path}'. "
            "Encoder selection and threshold locking use validation data only."
        )


def _load_split(csv_path: Path) -> tuple[list[str], list[int], list[str] | None]:
    _reject_test_partition_path(csv_path)
    if not csv_path.exists():
        raise FileNotFoundError(f"Split CSV not found: {csv_path}")

    texts: list[str] = []
    labels: list[int] = []
    languages: list[str] = []
    has_lang = False

    with csv_path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        if not reader.fieldnames or "text" not in reader.fieldnames or "label" not in (
            reader.fieldnames
        ):
            raise ValueError(f"CSV must contain 'text' and 'label' columns: {csv_path}")
        has_lang = "language" in reader.fieldnames
        for row in reader:
            if (row.get("split") or "").strip().lower() == "test":
                raise ValueError(f"Refusing to load split='test' rows from '{csv_path}'.")
            texts.append(row["text"])
            labels.append(int(row["label"]))
            if has_lang:
                languages.append(row["language"])

    return texts, labels, (languages if has_lang else None)


def _embed(texts: list[str], encoder_name: str, max_words: int, use_stub: bool) -> Any:
    if use_stub:
        dim = 32 if "distilbert" in encoder_name else 24
        return np.asarray(StubEncoder(dim=dim).embed(texts), dtype=np.float32)
    encoder = FrozenTransformerEncoder(encoder_name=encoder_name, max_length=max_words)
    return encoder.embed(texts)


def compare_encoders(
    *,
    train_csv: Path,
    val_csv: Path,
    encoders: list[str],
    output_dir: Path,
    svm_c: float = 1.0,
    cutoff: float = 0.50,
    max_words: int = 256,
    seed: int = 42,
    n_bootstrap: int = 100,
    use_stub: bool = False,
    is_synthetic: bool = False,
    acceptance_config_path: Path = DEFAULT_ACCEPTANCE_PATH,
) -> dict[str, Any]:
    """Train and compare each candidate encoder on train/validation splits."""
    if not encoders:
        raise ValueError("Provide at least one encoder name to compare.")

    train_texts, train_labels, _ = _load_split(train_csv)
    val_texts, val_labels, val_langs = _load_split(val_csv)

    results: list[dict[str, Any]] = []
    for idx, encoder_name in enumerate(encoders, start=1):
        x_train = _embed(train_texts, encoder_name, max_words, use_stub)
        x_val = _embed(val_texts, encoder_name, max_words, use_stub)

        pipeline = CalibratedSVMPipeline(
            model_version=f"val-cand-{idx:02d}",
            encoder_name=encoder_name,
            svm_c=svm_c,
            cutoff=cutoff,
            random_seed=seed,
        )
        pipeline.fit(x_train, train_labels, training_texts=train_texts)
        val_probs = pipeline.predict_proba_cg(x_val)

        metrics = compute_evaluation_summary(
            val_labels,
            val_probs,
            languages=val_langs,
            cutoff=cutoff,
            n_bootstrap=n_bootstrap,
            seed=seed,
        )
        gate = evaluate_gate(metrics, acceptance_config_path=acceptance_config_path)
        results.append(
            {
                "encoder_name": encoder_name,
                "macro_f1": metrics["macro_f1"],
                "cg_f1": metrics["cg_f1"],
                "genuine_f1": metrics["genuine_f1"],
                "brier_score": metrics["brier_score"],
                "ece": metrics["ece"],
                "gate_passed": gate.passed,
                "metrics": metrics,
            }
        )

    results.sort(key=lambda item: float(item["macro_f1"]), reverse=True)
    payload: dict[str, Any] = {
        "generated_at": datetime.now(UTC).isoformat(),
        "is_synthetic": is_synthetic,
        "train_csv": str(train_csv),
        "val_csv": str(val_csv),
        "candidates": results,
    }

    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "encoder_comparison.json").write_text(
        json.dumps(payload, indent=2, sort_keys=True),
        encoding="utf-8",
    )
    (output_dir / "encoder_comparison.md").write_text(
        render_comparison_markdown(payload),
        encoding="utf-8",
    )
    return payload


def render_comparison_markdown(payload: dict[str, Any]) -> str:
    """Render side-by-side encoder validation comparison as Markdown."""
    lines = ["# Encoder Validation Comparison", ""]
    if payload.get("is_synthetic"):
        lines.extend(
            [
                "> **Synthetic fixture run:** Do not use these numbers to choose the final "
                "thesis encoder or report thesis results.",
                "",
            ]
        )
    lines.extend(
        [
            "| Encoder | Macro-F1 | CG F1 | Genuine F1 | Brier | ECE | Gate |",
            "|---|---:|---:|---:|---:|---:|---|",
        ]
    )
    for row in payload["candidates"]:
        status = "PASS" if row["gate_passed"] else "FAIL"
        lines.append(
            f"| `{row['encoder_name']}` | {row['macro_f1']:.4f} | {row['cg_f1']:.4f} "
            f"| {row['genuine_f1']:.4f} | {row['brier_score']:.4f} | {row['ece']:.4f} | {status} |"
        )
    lines.append("")
    return "\n".join(lines)


def lock_acceptance_config(
    config_path: Path,
    *,
    rationale: str,
    output_path: Path | None = None,
) -> Path:
    """Mark an acceptance YAML as locked with timestamp and written rationale."""
    cleaned_rationale = rationale.strip()
    if not cleaned_rationale:
        raise ValueError("A non-empty written rationale is required to lock acceptance thresholds.")
    if not config_path.exists():
        raise FileNotFoundError(f"Acceptance config not found: {config_path}")

    raw: Any = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError(f"Acceptance config must be a YAML mapping: {config_path}")

    raw["status"] = "locked"
    raw["locked_at"] = datetime.now(UTC).isoformat()
    raw["rationale"] = cleaned_rationale

    destination = output_path or config_path
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(yaml.safe_dump(raw, sort_keys=False), encoding="utf-8")
    return destination


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments for validation encoder comparison."""
    settings = get_settings()
    parser = argparse.ArgumentParser(
        description="Compare candidate Transformer encoders on the validation split."
    )
    parser.add_argument("--train-csv", type=Path, required=True, help="Training split CSV.")
    parser.add_argument("--val-csv", type=Path, required=True, help="Validation split CSV.")
    parser.add_argument(
        "--output-dir",
        type=Path,
        required=True,
        help="Directory where comparison JSON and Markdown are written.",
    )
    parser.add_argument(
        "--encoders",
        nargs="+",
        default=list(DEFAULT_CANDIDATES),
        help="Candidate encoder identifiers to compare.",
    )
    parser.add_argument("--svm-c", type=float, default=settings.svm_c)
    parser.add_argument("--seed", type=int, default=settings.random_seed)
    parser.add_argument("--n-bootstrap", type=int, default=100)
    parser.add_argument("--use-stub", action="store_true")
    parser.add_argument("--synthetic", action="store_true")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint for validation encoder comparison."""
    args = parse_args(argv)
    settings = get_settings()
    compare_encoders(
        train_csv=args.train_csv,
        val_csv=args.val_csv,
        encoders=args.encoders,
        output_dir=args.output_dir,
        svm_c=args.svm_c,
        cutoff=settings.cutoff,
        max_words=settings.max_words,
        seed=args.seed,
        n_bootstrap=args.n_bootstrap,
        use_stub=args.use_stub,
        is_synthetic=args.synthetic,
        acceptance_config_path=settings.acceptance_config_path,
    )
    print(f"Wrote encoder comparison reports to {args.output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
