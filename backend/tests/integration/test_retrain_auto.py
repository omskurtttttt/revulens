"""The unattended retraining check only retrains when there is new data and a rule fires."""

from pathlib import Path

from backend.app.config import Settings
from backend.app.db.session import create_db_engine, create_session_factory, init_db
from backend.app.ml.registry import ModelRegistry
from backend.app.retrain.auto import run_auto_cycle
from backend.app.retrain.job import RetrainJobResult
from backend.app.retrain.pending_store import PendingStore
from backend.scripts.train import main as train

FIXTURE_PATH = Path("backend/tests/fixtures/synthetic_reviews.csv")


def test_auto_cycle_waits_for_data_then_retrains(tmp_path: Path) -> None:
    """No contributions means no run; a pending one is screened and retrained on."""
    models_dir = tmp_path / "models"
    train(
        [
            "--train-csv", str(FIXTURE_PATH),
            "--output-dir", str(models_dir / "v0001"),
            "--use-stub",
            "--activate",
        ]
    )
    monitoring = tmp_path / "monitoring.csv"
    monitoring.write_text(
        "text,label\nbagong review na hindi pa nakita,0\nisa pang bagong halimbawa,1\n",
        encoding="utf-8",
    )
    config = tmp_path / "open.yaml"
    config.write_text("metrics: {}\n", encoding="utf-8")
    engine = create_db_engine(f"sqlite:///{(tmp_path / 'auto.db').as_posix()}")
    init_db(engine)

    with create_session_factory(engine)() as session:

        def check() -> RetrainJobResult | None:
            return run_auto_cycle(
                session=session,
                registry=ModelRegistry(models_dir),
                settings=Settings(retrain_min_eligible=1, monitoring_min_per_class=1),
                base_train_csv=FIXTURE_PATH,
                monitoring_csv=monitoring,
                acceptance_config_path=config,
                use_stub=True,
            )

        assert check() is None

        PendingStore(session).add(
            text="Maayos naman ang item at mabilis dumating yung order.",
            source_platform="shopee",
            consent=True,
        )
        result = check()
        assert result is not None and result.decision == "deployed"
        assert check() is None
