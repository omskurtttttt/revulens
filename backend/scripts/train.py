"""Training CLI for the calibrated Transformer-SVM pipeline and TF-IDF baseline.

This script trains strictly on the provided training CSV and never reads a test partition.
"""

import argparse
import csv
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.metrics import accuracy_score, f1_score

from backend.app.config import get_settings
from backend.app.ml.baseline import TfidfBaseline
from backend.app.ml.encoder import FrozenTransformerEncoder
from backend.app.ml.pipeline import CalibratedSVMPipeline
from backend.app.ml.registry import ModelRegistry
from backend.app.ml.stub import StubEncoder

DEFAULT_FIXTURE_PATH = Path("backend/tests/fixtures/synthetic_reviews.csv")


def _reject_test_partition_path(csv_path: Path) -> None:
    """Prevent training or tuning scripts from ever reading a test partition file."""
    stem = csv_path.stem.lower()
    if stem == "test" or stem.endswith("_test") or stem.startswith("test_"):
        raise ValueError(
            f"Refusing to read test partition '{csv_path}'. "
            "Test data is reserved strictly for final reporting."
        )


def load_training_csv(csv_path: Path) -> tuple[list[str], list[int]]:
    """Load texts and binary labels from a non-test CSV file."""
    _reject_test_partition_path(csv_path)
    if not csv_path.exists():
        raise FileNotFoundError(f"Dataset CSV not found: {csv_path}")

    texts: list[str] = []
    labels: list[int] = []
    with csv_path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        if not reader.fieldnames or "text" not in reader.fieldnames or "label" not in (
            reader.fieldnames
        ):
            raise ValueError(f"CSV must contain 'text' and 'label' columns: {csv_path}")
        for row in reader:
            split_value = (row.get("split") or "").strip().lower()
            if split_value == "test":
                raise ValueError(
                    f"Refusing to load rows with split='test' from '{csv_path}'."
                )
            texts.append(row["text"])
            labels.append(int(row["label"]))
    return texts, labels


def _compute_quick_val_metrics(y_true: list[int], y_pred: list[int]) -> dict[str, float]:
    """Compute summary validation metrics for metadata logging."""
    return {
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 6),
        "macro_f1": round(float(f1_score(y_true, y_pred, average="macro")), 6),
    }


def _embed_texts(
    texts: list[str],
    encoder_name: str,
    max_words: int,
    use_stub: bool,
) -> Any:
    """Embed texts using either the deterministic stub encoder or a frozen HF encoder."""
    if use_stub:
        stub = StubEncoder(dim=32)
        return np.asarray(stub.embed(texts), dtype=np.float32)
    encoder = FrozenTransformerEncoder(encoder_name=encoder_name, max_length=max_words)
    return encoder.embed(texts)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments for model training."""
    settings = get_settings()
    parser = argparse.ArgumentParser(
        description="Train RevuLens Transformer-SVM pipeline or TF-IDF baseline."
    )
    parser.add_argument(
        "--mode",
        choices=("transformer_svm", "tfidf_baseline"),
        default="transformer_svm",
        help="Model type to train.",
    )
    parser.add_argument(
        "--train-csv",
        type=Path,
        default=DEFAULT_FIXTURE_PATH,
        help="Training split CSV (never a test partition).",
    )
    parser.add_argument(
        "--val-csv",
        type=Path,
        default=None,
        help="Optional validation split CSV for metadata metrics (never a test partition).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        required=True,
        help="Directory where the versioned artifact and metadata.json are saved.",
    )
    parser.add_argument(
        "--model-version",
        type=str,
        default="v0001",
        help="Version label stored in metadata.json.",
    )
    parser.add_argument(
        "--encoder-name",
        type=str,
        default=settings.encoder_name,
        help="Hugging Face encoder identifier (ignored when --use-stub is set).",
    )
    parser.add_argument(
        "--svm-c",
        type=float,
        default=settings.svm_c,
        help="Regularization parameter C for LinearSVC.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=settings.random_seed,
        help="Random seed recorded in metadata.json.",
    )
    parser.add_argument(
        "--use-stub",
        action="store_true",
        help="Use the deterministic stub encoder instead of downloading a Hugging Face model.",
    )
    parser.add_argument(
        "--activate",
        action="store_true",
        help="Make this the served model (the output folder name must equal --model-version).",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint for training a single model version."""
    args = parse_args(argv)
    settings = get_settings()
    if args.activate and (
        args.mode != "transformer_svm" or args.output_dir.name != args.model_version
    ):
        raise ValueError(
            "--activate needs transformer_svm mode and an output folder named after the version."
        )

    train_texts, train_labels = load_training_csv(args.train_csv)
    val_texts: list[str] = []
    val_labels: list[int] = []
    if args.val_csv is not None:
        val_texts, val_labels = load_training_csv(args.val_csv)

    if args.mode == "tfidf_baseline":
        baseline = TfidfBaseline(
            model_version=args.model_version,
            svm_c=args.svm_c,
            random_seed=args.seed,
        )
        baseline.fit(train_texts, train_labels)
        if val_texts:
            preds = baseline.predict(val_texts).tolist()
            if baseline.metadata is not None:
                baseline.metadata.validation_metrics = _compute_quick_val_metrics(
                    val_labels, preds
                )
        baseline.save(args.output_dir)
        print(f"Saved TF-IDF baseline '{args.model_version}' to {args.output_dir}")
        return 0

    encoder_label = "stub-hash-encoder" if args.use_stub else args.encoder_name
    x_train = _embed_texts(train_texts, args.encoder_name, settings.max_words, args.use_stub)
    pipeline = CalibratedSVMPipeline(
        model_version=args.model_version,
        encoder_name=encoder_label,
        svm_c=args.svm_c,
        cutoff=settings.cutoff,
        low_confidence_half_width=settings.low_confidence_half_width,
        random_seed=args.seed,
    )
    pipeline.fit(x_train, train_labels, training_texts=train_texts)

    if val_texts:
        x_val = _embed_texts(val_texts, args.encoder_name, settings.max_words, args.use_stub)
        probs = pipeline.predict_proba_cg(x_val)
        preds = [1 if float(p) >= settings.cutoff else 0 for p in probs]
        if pipeline.metadata is not None:
            pipeline.metadata.validation_metrics = _compute_quick_val_metrics(val_labels, preds)

    pipeline.save(args.output_dir)
    if args.activate:
        ModelRegistry(args.output_dir.parent).set_active(args.model_version)
    print(f"Saved calibrated SVM pipeline '{args.model_version}' to {args.output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
