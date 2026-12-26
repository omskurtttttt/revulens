"""Integration tests for retrain trigger, gated retrain job, failure hold, and rollback."""

import csv
import json
from pathlib import Path

import pytest

from backend.app.db.models import RetrainRunRecord
from backend.app.db.session import create_db_engine, create_session_factory, init_db
from backend.app.ml.registry import ModelRegistry
from backend.app.retrain.job import run_retrain_job
from backend.app.retrain.pending_store import PendingStore
from backend.app.retrain.trigger import should_trigger_retrain

FIXTURE_PATH = Path("backend/tests/fixtures/synthetic_reviews.csv")


def _monitoring(tmp_path: Path) -> Path:
    """Write the fixture rows with changed text so they do not overlap the training set."""
    path = tmp_path / "monitoring.csv"
    with FIXTURE_PATH.open(encoding="utf-8", newline="") as src:
        rows = list(csv.DictReader(src))
    with path.open("w", encoding="utf-8", newline="") as dst:
        writer = csv.DictWriter(dst, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows({**row, "text": f"{row['text']} monitoring"} for row in rows)
    return path


def _write_acceptance_yaml(path: Path, *, min_macro_f1: float, max_brier: float) -> Path:
    content = f"""
status: test_fixture
metrics:
  cg_f1_min: {min_macro_f1}
  cg_precision_min: {min_macro_f1}
  cg_recall_min: {min_macro_f1}
  genuine_f1_min: {min_macro_f1}
  genuine_precision_min: {min_macro_f1}
  genuine_recall_min: {min_macro_f1}
  macro_f1_min: {min_macro_f1}
  accuracy_min: null
  language_macro_f1_min: {min_macro_f1}
  brier_score_max: {max_brier}
  ece_max: 1.0
regression:
  allowed_drop_vs_previous: 0.03
"""
    path.write_text(content, encoding="utf-8")
    return path


def test_trigger_rules_for_volume_and_monitoring(tmp_path: Path) -> None:
    """Verify trigger fires on eligible_count or degraded monitoring metrics."""
    strict_cfg = _write_acceptance_yaml(tmp_path / "strict.yaml", min_macro_f1=0.90, max_brier=0.10)

    idle = should_trigger_retrain(
        eligible_count=10,
        min_eligible=50,
        monitoring_metrics={
            "cg_f1": 0.95,
            "cg_precision": 0.95,
            "cg_recall": 0.95,
            "genuine_f1": 0.95,
            "genuine_precision": 0.95,
            "genuine_recall": 0.95,
            "macro_f1": 0.95,
            "brier_score": 0.05,
            "ece": 0.05,
        },
        acceptance_config_path=strict_cfg,
    )
    assert idle.should_retrain is False

    by_count = should_trigger_retrain(eligible_count=50, min_eligible=50)
    assert by_count.should_retrain is True
    assert any("eligible_count_reached" in r for r in by_count.reasons)

    by_drift = should_trigger_retrain(
        eligible_count=5,
        min_eligible=50,
        monitoring_metrics={"macro_f1": 0.70, "cg_recall": 0.65},
        acceptance_config_path=strict_cfg,
    )
    assert by_drift.should_retrain is True
    assert "monitoring_below_acceptance" in by_drift.reasons


def test_retrain_job_pass_fail_and_rollback(tmp_path: Path) -> None:
    """Verify deploy on pass, keep_previous on fail, audit logging, and rollback."""
    db_path = tmp_path / "retrain.db"
    engine = create_db_engine(f"sqlite:///{db_path.as_posix()}")
    init_db(engine)
    session_factory = create_session_factory(engine)
    registry = ModelRegistry(tmp_path / "models")

    lenient_cfg = _write_acceptance_yaml(
        tmp_path / "lenient.yaml", min_macro_f1=0.10, max_brier=0.50
    )
    impossible_cfg = _write_acceptance_yaml(
        tmp_path / "impossible.yaml", min_macro_f1=0.9999, max_brier=0.0001
    )

    with session_factory() as session:
        # 1. Seed initial active model v0001
        res1 = run_retrain_job(
            session=session,
            registry=registry,
            base_train_csv=FIXTURE_PATH,
            monitoring_csv=_monitoring(tmp_path),
            monitoring_min_per_class=1,
            trigger_reason="initial_seed",
            use_stub=True,
            n_bootstrap=30,
            acceptance_config_path=lenient_cfg,
        )
        assert res1.decision == "deployed"
        assert res1.candidate_version == "v0001"
        active = registry.get_active()
        assert active is not None and active.version == "v0001"

        # 2. Add eligible Genuine-only contributions and pass gate -> v0002 deployed
        store = PendingStore(session)
        store.add(
            text="Maayos naman ang item at mabilis dumating yung order.",
            source_platform="shopee",
            consent=True,
            status="eligible",
            detected_language="tl",
            provenance_label=0,
        )
        res2 = run_retrain_job(
            session=session,
            registry=registry,
            base_train_csv=FIXTURE_PATH,
            monitoring_csv=_monitoring(tmp_path),
            monitoring_min_per_class=1,
            trigger_reason="eligible_count_reached",
            use_stub=True,
            n_bootstrap=30,
            acceptance_config_path=lenient_cfg,
        )
        assert res2.decision == "deployed"
        assert res2.candidate_version == "v0002"
        assert res2.previous_version == "v0001"
        assert res2.input_count == 1
        assert store.count_by_status("used") == 1
        active = registry.get_active()
        assert active is not None and active.version == "v0002"

        # 3. Fail gate -> keep previous active model v0002
        res3 = run_retrain_job(
            session=session,
            registry=registry,
            base_train_csv=FIXTURE_PATH,
            monitoring_csv=_monitoring(tmp_path),
            monitoring_min_per_class=1,
            trigger_reason="monitoring_below_acceptance",
            use_stub=True,
            n_bootstrap=30,
            acceptance_config_path=impossible_cfg,
        )
        assert res3.decision == "kept_previous"
        assert res3.candidate_version == "v0003"
        active = registry.get_active()
        assert active is not None and active.version == "v0002"

        # Audit log contains all 3 runs
        runs = session.query(RetrainRunRecord).order_by(RetrainRunRecord.id.asc()).all()
        assert len(runs) == 3
        assert runs[2].decision == "kept_previous"
        assert len(json.loads(runs[2].reasons_json)) > 0

        # 4. Rollback active pointer back to v0001
        rolled = registry.rollback()
        assert rolled.version == "v0001"
        active_after = registry.get_active()
        assert active_after is not None and active_after.version == "v0001"


def test_retrain_job_refuses_test_partition(tmp_path: Path) -> None:
    """Verify retrain_job refuses any test partition CSV."""
    db_path = tmp_path / "guard.db"
    engine = create_db_engine(f"sqlite:///{db_path.as_posix()}")
    init_db(engine)
    session_factory = create_session_factory(engine)
    registry = ModelRegistry(tmp_path / "models")
    test_csv = tmp_path / "local_test.csv"
    test_csv.write_text("text,label\nhello,0\n", encoding="utf-8")

    with session_factory() as session:
        with pytest.raises(ValueError, match="test partition"):
            run_retrain_job(
                session=session,
                registry=registry,
                base_train_csv=test_csv,
                monitoring_csv=_monitoring(tmp_path),
            monitoring_min_per_class=1,
                use_stub=True,
            )


def test_retrain_job_keeps_contributions_from_earlier_cycles(tmp_path: Path) -> None:
    """The second cycle trains on the base rows plus both cycles of contributions."""
    engine = create_db_engine(f"sqlite:///{(tmp_path / 'keep.db').as_posix()}")
    init_db(engine)
    registry = ModelRegistry(tmp_path / "models")
    config = tmp_path / "open.yaml"
    config.write_text("metrics: {}\n", encoding="utf-8")
    base = len(FIXTURE_PATH.read_text(encoding="utf-8").strip().splitlines()) - 1
    totals = []

    with create_session_factory(engine)() as session:
        store = PendingStore(session)
        for cycle in ("una", "pangalawa"):
            store.add(text=f"Maayos ang {cycle} na order.", consent=True, status="eligible")
            result = run_retrain_job(
                session=session,
                registry=registry,
                base_train_csv=FIXTURE_PATH,
                monitoring_csv=_monitoring(tmp_path),
            monitoring_min_per_class=1,
                use_stub=True,
                n_bootstrap=5,
                acceptance_config_path=config,
            )
            meta = registry.get_version(result.candidate_version).metadata
            totals.append(meta["training_counts"]["total"])

    assert totals == [base + 1, base + 2]


@pytest.mark.parametrize(("min_per_class", "message"), [(10_000, "needs"), (1, "shares")])
def test_retrain_job_refuses_bad_monitoring_set(
    tmp_path: Path, min_per_class: int, message: str
) -> None:
    """A monitoring set that is too small or overlaps training stops the run."""
    engine = create_db_engine(f"sqlite:///{(tmp_path / 'mon.db').as_posix()}")
    init_db(engine)
    with create_session_factory(engine)() as session:
        with pytest.raises(ValueError, match=message):
            run_retrain_job(
                session=session,
                registry=ModelRegistry(tmp_path / "models"),
                base_train_csv=FIXTURE_PATH,
                monitoring_csv=FIXTURE_PATH,
                monitoring_min_per_class=min_per_class,
                use_stub=True,
            )
