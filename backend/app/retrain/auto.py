"""One unattended retraining check: screen, apply the trigger rules, then retrain if needed."""

from pathlib import Path

from sqlalchemy import select
from sqlalchemy.orm import Session

from backend.app.config import Settings
from backend.app.db.models import RetrainRunRecord
from backend.app.eval.metrics import compute_evaluation_summary
from backend.app.ml.pipeline import CalibratedSVMPipeline
from backend.app.ml.registry import ModelRegistry
from backend.app.retrain.job import (
    RetrainJobResult,
    _embed_texts,
    _load_labeled_csv,
    run_retrain_job,
)
from backend.app.retrain.pending_store import PendingStore
from backend.app.retrain.screening import screen_pending_contributions
from backend.app.retrain.trigger import should_trigger_retrain


def run_auto_cycle(
    *,
    session: Session,
    registry: ModelRegistry,
    settings: Settings,
    base_train_csv: Path,
    monitoring_csv: Path,
    acceptance_config_path: Path,
    use_stub: bool = False,
) -> RetrainJobResult | None:
    """Retrain when a trigger rule fires. Return None when there is nothing to do."""
    active = registry.get_active()
    if active is None:
        raise RuntimeError("No active model. Train one with train.py --activate first.")

    store = PendingStore(session)
    screen_pending_contributions(store)
    eligible = store.count_by_status("eligible")
    if eligible == 0:
        return None  # retraining on unchanged data would rebuild the same model

    last = session.scalars(select(RetrainRunRecord).order_by(RetrainRunRecord.id.desc())).first()
    if last is not None and last.decision == "kept_previous" and last.input_count == eligible:
        return None  # these contributions already failed the gate

    texts, labels, languages = _load_labeled_csv(monitoring_csv)
    pipeline = CalibratedSVMPipeline.load(active.artifact_dir)
    embeddings = _embed_texts(texts, encoder_name=settings.encoder_name, use_stub=use_stub)
    metrics = compute_evaluation_summary(
        labels,
        pipeline.predict_proba_cg(embeddings),
        languages=languages,
        cutoff=pipeline.cutoff,
        n_bootstrap=100,
        seed=settings.random_seed,
    )
    decision = should_trigger_retrain(
        eligible,
        min_eligible=settings.retrain_min_eligible,
        monitoring_metrics=metrics,
        acceptance_config_path=acceptance_config_path,
    )
    if not decision.should_retrain:
        return None

    return run_retrain_job(
        session=session,
        registry=registry,
        base_train_csv=base_train_csv,
        monitoring_csv=monitoring_csv,
        trigger_reason=";".join(decision.reasons),
        encoder_name=settings.encoder_name,
        svm_c=settings.svm_c,
        cutoff=settings.cutoff,
        low_confidence_half_width=settings.low_confidence_half_width,
        random_seed=settings.random_seed,
        use_stub=use_stub,
        acceptance_config_path=acceptance_config_path,
        monitoring_min_per_class=settings.monitoring_min_per_class,
    )
