"""Offline gated retraining job.

Adds eligible Genuine-only contributions to existing training data (keeping old data),
refits StandardScaler + LinearSVC + Platt calibrator with the encoder frozen, compares
the candidate against the previous active model on an independent labeled monitoring set,
and switches the active pointer only if Table 3 acceptance criteria pass.
"""

import csv
import json
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
from sqlalchemy.orm import Session

from backend.app.data.dedup import normalize_for_dedup
from backend.app.data.schema import LABEL_COMPUTER_GENERATED, LABEL_GENUINE
from backend.app.db.models import RetrainRunRecord
from backend.app.eval.metrics import compute_evaluation_summary
from backend.app.ml.encoder import FrozenTransformerEncoder
from backend.app.ml.pipeline import CalibratedSVMPipeline
from backend.app.ml.registry import ModelRegistry
from backend.app.ml.stub import StubEncoder
from backend.app.retrain.gate import DEFAULT_ACCEPTANCE_PATH, GateResult, evaluate_gate
from backend.app.retrain.pending_store import PendingStore


@dataclass(frozen=True)
class RetrainJobResult:
    """Summary returned after one gated retraining cycle."""

    decision: str  # "deployed" or "kept_previous"
    candidate_version: str
    previous_version: str | None
    input_count: int
    gate_result: GateResult
    run_id: int


def _reject_test_partition_path(csv_path: Path) -> None:
    stem = csv_path.stem.lower()
    if stem == "test" or stem.endswith("_test") or stem.startswith("test_"):
        raise ValueError(
            f"Refusing to read test partition '{csv_path}' during retraining. "
            "Test data is reserved strictly for final reporting."
        )


def _load_labeled_csv(csv_path: Path) -> tuple[list[str], list[int], list[str] | None]:
    _reject_test_partition_path(csv_path)
    if not csv_path.exists():
        raise FileNotFoundError(f"Dataset CSV not found: {csv_path}")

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
            split_value = (row.get("split") or "").strip().lower()
            if split_value == "test":
                raise ValueError(f"Refusing to load split='test' rows from '{csv_path}'.")
            texts.append(row["text"])
            labels.append(int(row["label"]))
            if has_lang:
                languages.append(row["language"])

    return texts, labels, (languages if has_lang else None)


def _check_monitoring_set(
    base_texts: list[str],
    mon_texts: list[str],
    mon_labels: list[int],
    min_per_class: int,
) -> None:
    """The monitoring set must be large enough and separate from the training data."""
    for label in (LABEL_GENUINE, LABEL_COMPUTER_GENERATED):
        count = mon_labels.count(label)
        if count < min_per_class:
            raise ValueError(
                f"Monitoring set has {count} rows of class {label}; needs {min_per_class}."
            )
    shared = {normalize_for_dedup(t) for t in base_texts} & {
        normalize_for_dedup(t) for t in mon_texts
    }
    if shared:
        raise ValueError(f"Monitoring set shares {len(shared)} review(s) with the training set.")


def _embed_texts(
    texts: list[str],
    *,
    encoder_name: str,
    use_stub: bool,
) -> Any:
    if use_stub:
        return np.asarray(StubEncoder(dim=32).embed(texts), dtype=np.float32)
    encoder = FrozenTransformerEncoder(encoder_name=encoder_name)
    return encoder.embed(texts)


def run_retrain_job(
    *,
    session: Session,
    registry: ModelRegistry,
    base_train_csv: Path,
    monitoring_csv: Path,
    trigger_reason: str = "manual",
    encoder_name: str = "distilbert-base-multilingual-cased",
    svm_c: float = 1.0,
    cutoff: float = 0.50,
    low_confidence_half_width: float = 0.10,
    random_seed: int = 42,
    use_stub: bool = False,
    n_bootstrap: int = 100,
    monitoring_min_per_class: int = 200,
    acceptance_config_path: Path = DEFAULT_ACCEPTANCE_PATH,
) -> RetrainJobResult:
    """Execute one gated retrain run and record its audit row in retrain_runs."""
    started_at = datetime.now(UTC)

    base_texts, base_labels, _ = _load_labeled_csv(base_train_csv)
    mon_texts, mon_labels, mon_langs = _load_labeled_csv(monitoring_csv)

    _check_monitoring_set(base_texts, mon_texts, mon_labels, monitoring_min_per_class)

    store = PendingStore(session)
    seen = {normalize_for_dedup(t) for t in [*base_texts, *mon_texts]}
    eligible = []
    for rec in store.list_by_status("eligible"):
        if normalize_for_dedup(rec.text) in seen:
            store.mark_screened(
                rec.id, status="rejected", reject_reason="duplicate_of_training_or_monitoring"
            )
        else:
            eligible.append(rec)
    new_ids = [rec.id for rec in eligible]
    # Contributions used by earlier cycles stay in the training data.
    added = [*store.list_by_status("used"), *eligible]

    combined_texts = [*base_texts, *(rec.text for rec in added)]
    combined_labels = [
        *base_labels,
        *(
            LABEL_GENUINE if rec.provenance_label is None else int(rec.provenance_label)
            for rec in added
        ),
    ]

    active = registry.get_active()
    previous_version = active.version if active is not None else None
    candidate_version = registry.next_version_name()
    effective_encoder = "stub-hash-encoder" if use_stub else encoder_name

    x_train = _embed_texts(
        combined_texts,
        encoder_name=encoder_name,
        use_stub=use_stub,
    )
    x_mon = _embed_texts(
        mon_texts,
        encoder_name=encoder_name,
        use_stub=use_stub,
    )

    candidate = CalibratedSVMPipeline(
        model_version=candidate_version,
        encoder_name=effective_encoder,
        svm_c=svm_c,
        cutoff=cutoff,
        low_confidence_half_width=low_confidence_half_width,
        random_seed=random_seed,
    )
    candidate.fit(x_train, combined_labels, training_texts=combined_texts)

    cand_probs = candidate.predict_proba_cg(x_mon)
    candidate_metrics = compute_evaluation_summary(
        mon_labels,
        cand_probs,
        languages=mon_langs,
        cutoff=cutoff,
        n_bootstrap=n_bootstrap,
        seed=random_seed,
    )
    if candidate.metadata is not None:
        candidate.metadata.validation_metrics = candidate_metrics
    candidate.save(registry.version_dir(candidate_version))

    previous_metrics: dict[str, Any] | None = None
    if active is not None:
        prev_pipeline = CalibratedSVMPipeline.load(active.artifact_dir)
        prev_probs = prev_pipeline.predict_proba_cg(x_mon)
        previous_metrics = compute_evaluation_summary(
            mon_labels,
            prev_probs,
            languages=mon_langs,
            cutoff=prev_pipeline.cutoff,
            n_bootstrap=n_bootstrap,
            seed=random_seed,
        )

    gate_result = evaluate_gate(
        candidate_metrics,
        previous_metrics=previous_metrics,
        acceptance_config_path=acceptance_config_path,
    )

    if gate_result.passed:
        registry.set_active(candidate_version)
        store.mark_used(new_ids)
        decision = "deployed"
    else:
        decision = "kept_previous"

    run_row = RetrainRunRecord(
        trigger_reason=trigger_reason,
        candidate_version=candidate_version,
        previous_version=previous_version,
        input_count=len(new_ids),
        decision=decision,
        reasons_json=json.dumps(gate_result.failed_reasons),
        candidate_metrics_json=json.dumps(candidate_metrics),
        previous_metrics_json=json.dumps(previous_metrics or {}),
        started_at=started_at,
        finished_at=datetime.now(UTC),
    )
    session.add(run_row)
    session.commit()
    session.refresh(run_row)

    return RetrainJobResult(
        decision=decision,
        candidate_version=candidate_version,
        previous_version=previous_version,
        input_count=len(new_ids),
        gate_result=gate_result,
        run_id=run_row.id,
    )
