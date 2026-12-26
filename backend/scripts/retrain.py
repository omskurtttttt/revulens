"""CLI to run one gated RevuLens retraining cycle."""

import argparse
from pathlib import Path

from backend.app.config import get_settings
from backend.app.db.session import create_db_engine, create_session_factory, init_db
from backend.app.ml.registry import ModelRegistry
from backend.app.retrain.job import run_retrain_job


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments for a single retraining cycle."""
    settings = get_settings()
    parser = argparse.ArgumentParser(description="Run one gated RevuLens retraining cycle.")
    parser.add_argument("--train-csv", type=Path, required=True, help="Existing training CSV.")
    parser.add_argument(
        "--monitoring-csv",
        type=Path,
        required=True,
        help="Independent labeled monitoring CSV (never train or test).",
    )
    parser.add_argument(
        "--models-dir",
        type=Path,
        default=settings.models_dir,
        help="Directory managed by ModelRegistry.",
    )
    parser.add_argument(
        "--database-url",
        type=str,
        default=settings.database_url,
        help="SQLAlchemy database URL for contributions and retrain_runs.",
    )
    parser.add_argument(
        "--trigger-reason",
        type=str,
        default="manual",
        help="Reason recorded in retrain_runs.",
    )
    parser.add_argument(
        "--acceptance-config",
        type=Path,
        default=settings.acceptance_config_path,
        help="Path to Table 3 acceptance YAML.",
    )
    parser.add_argument(
        "--use-stub",
        action="store_true",
        help="Use the deterministic stub encoder instead of a Hugging Face model.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint for running one retrain cycle."""
    args = parse_args(argv)
    settings = get_settings()
    engine = create_db_engine(args.database_url)
    init_db(engine)
    session_factory = create_session_factory(engine)
    registry = ModelRegistry(args.models_dir)

    with session_factory() as session:
        result = run_retrain_job(
            session=session,
            registry=registry,
            base_train_csv=args.train_csv,
            monitoring_csv=args.monitoring_csv,
            trigger_reason=args.trigger_reason,
            encoder_name=settings.encoder_name,
            svm_c=settings.svm_c,
            cutoff=settings.cutoff,
            low_confidence_half_width=settings.low_confidence_half_width,
            random_seed=settings.random_seed,
            use_stub=args.use_stub,
            acceptance_config_path=args.acceptance_config,
            monitoring_min_per_class=settings.monitoring_min_per_class,
        )
    print(
        f"Retrain run #{result.run_id}: decision={result.decision} "
        f"candidate={result.candidate_version} previous={result.previous_version}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
