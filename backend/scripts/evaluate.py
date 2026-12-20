"""Evaluation CLI computing classification, calibration, bootstrap CIs, and latency reports."""

import argparse
import csv
from pathlib import Path
from typing import Any

import numpy as np

from backend.app.config import get_settings
from backend.app.eval.latency import benchmark_callable
from backend.app.eval.metrics import compute_evaluation_summary
from backend.app.eval.report import build_report_payload, write_evaluation_reports
from backend.app.ml.encoder import FrozenTransformerEncoder
from backend.app.ml.pipeline import CalibratedSVMPipeline
from backend.app.ml.stub import StubEncoder

DEFAULT_FIXTURE_PATH = Path("backend/tests/fixtures/synthetic_reviews.csv")


def load_eval_csv(csv_path: Path) -> tuple[list[str], list[int], list[str] | None]:
    """Load texts, binary labels, and optional language tags from an evaluation CSV."""
    if not csv_path.exists():
        raise FileNotFoundError(f"Evaluation CSV not found: {csv_path}")

    texts: list[str] = []
    labels: list[int] = []
    languages: list[str] = []
    has_language = False

    with csv_path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        if not reader.fieldnames or "text" not in reader.fieldnames or "label" not in (
            reader.fieldnames
        ):
            raise ValueError(f"CSV must contain 'text' and 'label' columns: {csv_path}")
        has_language = "language" in reader.fieldnames
        for row in reader:
            texts.append(row["text"])
            labels.append(int(row["label"]))
            if has_language:
                languages.append(row["language"])

    return texts, labels, (languages if has_language else None)


def _embed_texts(
    texts: list[str],
    encoder_name: str,
    max_words: int,
    use_stub: bool,
) -> Any:
    if use_stub:
        return np.asarray(StubEncoder(dim=32).embed(texts), dtype=np.float32)
    encoder = FrozenTransformerEncoder(encoder_name=encoder_name, max_length=max_words)
    return encoder.embed(texts)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments for model evaluation."""
    parser = argparse.ArgumentParser(
        description="Evaluate a saved RevuLens calibrated SVM pipeline."
    )
    parser.add_argument(
        "--model-dir",
        type=Path,
        required=True,
        help="Directory containing pipeline.joblib and metadata.json.",
    )
    parser.add_argument(
        "--eval-csv",
        type=Path,
        default=DEFAULT_FIXTURE_PATH,
        help="Evaluation split CSV containing text, label, and optional language columns.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        required=True,
        help="Directory where JSON and Markdown reports are written.",
    )
    parser.add_argument(
        "--split-name",
        type=str,
        default="validation",
        help="Label recorded in the report (for example: validation, test, synthetic).",
    )
    parser.add_argument(
        "--n-bootstrap",
        type=int,
        default=200,
        help="Number of bootstrap resamples for 95% confidence intervals.",
    )
    parser.add_argument(
        "--latency-repeats",
        type=int,
        default=20,
        help="Number of single-review latency benchmark repetitions.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for bootstrap sampling.",
    )
    parser.add_argument(
        "--use-stub",
        action="store_true",
        help="Use the deterministic stub encoder instead of downloading a Hugging Face model.",
    )
    parser.add_argument(
        "--synthetic",
        action="store_true",
        help="Mark the generated report as a synthetic fixture run.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint for evaluating a saved model version."""
    args = parse_args(argv)
    settings = get_settings()

    pipeline = CalibratedSVMPipeline.load(args.model_dir)
    texts, labels, languages = load_eval_csv(args.eval_csv)
    embeddings = _embed_texts(texts, pipeline.encoder_name, settings.max_words, args.use_stub)
    probs_cg = pipeline.predict_proba_cg(embeddings)

    metrics = compute_evaluation_summary(
        labels,
        probs_cg,
        languages=languages,
        cutoff=pipeline.cutoff,
        n_bootstrap=args.n_bootstrap,
        seed=args.seed,
    )

    sample_embedding = embeddings[0]
    latency_summary = benchmark_callable(
        lambda: pipeline.predict_single(sample_embedding),
        repeats=args.latency_repeats,
        warmup=2,
    )

    payload = build_report_payload(
        model_version=pipeline.model_version,
        encoder_name=pipeline.encoder_name,
        metrics=metrics,
        latency=latency_summary.to_dict(),
        split_name=args.split_name,
        is_synthetic=args.synthetic,
    )
    json_path, md_path = write_evaluation_reports(payload, args.output_dir)
    print(f"Wrote evaluation reports: {json_path} and {md_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
