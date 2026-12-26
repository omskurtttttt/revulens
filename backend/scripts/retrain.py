"""CLI to run one gated RevuLens retraining cycle."""

import argparse
import time
from pathlib import Path

from backend.app.config import get_settings
from backend.app.db.session import create_db_engine, create_session_factory, init_db
from backend.app.ml.registry import ModelRegistry
from backend.app.retrain.auto import run_auto_cycle
from backend.app.retrain.job import RetrainJobResult, run_retrain_job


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
    parser.add_argument(
        "--auto",
        action="store_true",
        help="Screen contributions and retrain only when a trigger rule fires.",
    )
    parser.add_argument(
        "--watch-hours",
        type=float,
        default=None,
        help="With --auto, keep running and check again after this many hours.",
    )
    args = parser.parse_args(argv)
    if args.watch_hours is not None and (not args.auto or args.watch_hours <= 0):
        parser.error("--watch-hours needs --auto and a positive number.")
    return args


def _describe(result: RetrainJobResult) -> str:
    return (
        f"Retrain run #{result.run_id}: decision={result.decision} "
        f"candidate={result.candidate_version} previous={result.previous_version}"
    )


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint for running one retrain cycle."""
    args = parse_args(argv)
    settings = get_settings()
    engine = create_db_engine(args.database_url)
    init_db(engine)
    session_factory = create_session_factory(engine)
    registry = ModelRegistry(args.models_dir)

    if args.auto:
        while True:
            try:
                with session_factory() as session:
                    outcome = run_auto_cycle(
                        session=session,
                        registry=registry,
                        settings=settings,
                        base_train_csv=args.train_csv,
                        monitoring_csv=args.monitoring_csv,
                        acceptance_config_path=args.acceptance_config,
                        use_stub=args.use_stub,
                    )
                print("No retraining needed." if outcome is None else _describe(outcome))
            except Exception as exc:
                if args.watch_hours is None:
                    raise
                print(f"Retraining check failed: {type(exc).__name__}: {exc}")
            if args.watch_hours is None:
                return 0
            time.sleep(args.watch_hours * 3600)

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
    print(_describe(result))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
