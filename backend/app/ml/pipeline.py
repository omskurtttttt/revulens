"""Calibrated Transformer-SVM classifier pipeline with versioned metadata persistence."""

import hashlib
import json
import subprocess
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import joblib
import numpy as np
from numpy.typing import NDArray
from sklearn.calibration import CalibratedClassifierCV
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC

from backend.app.data.schema import LABEL_COMPUTER_GENERATED, LABEL_GENUINE

PIPELINE_ARTIFACT_NAME = "pipeline.joblib"
METADATA_FILE_NAME = "metadata.json"

LABEL_TEXT_GENUINE = "Likely Genuine"
LABEL_TEXT_CG = "Potentially Computer-Generated"


def compute_data_hash(texts: list[str], labels: list[int]) -> str:
    """Compute a deterministic SHA-256 hash for a training dataset."""
    hasher = hashlib.sha256()
    for text, label in zip(texts, labels, strict=True):
        hasher.update(str(label).encode("utf-8"))
        hasher.update(b"\x1f")
        hasher.update(text.encode("utf-8"))
        hasher.update(b"\x1e")
    return hasher.hexdigest()


def get_git_commit() -> str:
    """Return the current short git commit hash, or 'unknown' if unavailable."""
    try:
        result = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            capture_output=True,
            text=True,
            check=True,
            timeout=5,
        )
        return result.stdout.strip() or "unknown"
    except (OSError, subprocess.SubprocessError):
        return "unknown"


@dataclass
class PipelineMetadata:
    """Metadata saved alongside every versioned model artifact."""

    model_version: str
    encoder_name: str
    svm_c: float
    cutoff: float
    low_confidence_half_width: float
    random_seed: int
    calibration_cv: int
    training_data_hash: str
    training_counts: dict[str, int]
    validation_metrics: dict[str, Any] = field(default_factory=dict)
    git_commit: str = "unknown"
    training_date: str = ""


@dataclass(frozen=True)
class PipelinePrediction:
    """Structured prediction output for a single embedded review."""

    label: str
    probability_cg: float
    confidence: float
    low_confidence: bool
    model_version: str


class CalibratedSVMPipeline:
    """StandardScaler + LinearSVC + Platt sigmoid calibration pipeline."""

    def __init__(
        self,
        model_version: str = "v0001",
        encoder_name: str = "distilbert-base-multilingual-cased",
        svm_c: float = 1.0,
        cutoff: float = 0.50,
        low_confidence_half_width: float = 0.10,
        random_seed: int = 42,
        calibration_cv: int = 5,
    ) -> None:
        if svm_c <= 0:
            raise ValueError("svm_c must be positive.")
        if not (0.0 < cutoff < 1.0):
            raise ValueError("cutoff must be strictly between 0 and 1.")
        if low_confidence_half_width < 0.0:
            raise ValueError("low_confidence_half_width must be non-negative.")
        if calibration_cv < 2:
            raise ValueError("calibration_cv must be at least 2.")

        self.model_version = model_version
        self.encoder_name = encoder_name
        self.svm_c = svm_c
        self.cutoff = cutoff
        self.low_confidence_half_width = low_confidence_half_width
        self.random_seed = random_seed
        self.calibration_cv = calibration_cv

        self.scaler: StandardScaler | None = None
        self.calibrator: CalibratedClassifierCV | None = None
        self.metadata: PipelineMetadata | None = None

    @property
    def is_fitted(self) -> bool:
        """Return True when both scaler and calibrated SVM are fitted."""
        return self.scaler is not None and self.calibrator is not None

    def fit(
        self,
        embeddings: NDArray[np.float32] | NDArray[np.float64],
        labels: NDArray[np.int64] | list[int],
        *,
        training_texts: list[str] | None = None,
        validation_metrics: dict[str, Any] | None = None,
        git_commit: str | None = None,
        training_date: str | None = None,
    ) -> "CalibratedSVMPipeline":
        """Fit StandardScaler, LinearSVC, and Platt sigmoid calibrator on training data only."""
        x_train = np.asarray(embeddings, dtype=np.float64)
        y_train = np.asarray(labels, dtype=np.int64)

        if x_train.ndim != 2:
            raise ValueError("embeddings must be a 2D array.")
        if y_train.ndim != 1 or len(y_train) != x_train.shape[0]:
            raise ValueError("labels must be a 1D array matching the number of embeddings.")

        unique_classes, counts = np.unique(y_train, return_counts=True)
        if set(unique_classes.tolist()) != {LABEL_GENUINE, LABEL_COMPUTER_GENERATED}:
            raise ValueError("Training labels must contain both Genuine (0) and CG (1).")

        min_class_count = int(np.min(counts))
        if min_class_count < 2:
            raise ValueError("Each class needs at least 2 samples for Platt calibration.")

        effective_cv = min(self.calibration_cv, min_class_count)

        scaler = StandardScaler()
        x_scaled = scaler.fit_transform(x_train)

        base_svc = LinearSVC(C=self.svm_c, random_state=self.random_seed)
        calibrator = CalibratedClassifierCV(
            estimator=base_svc,
            method="sigmoid",
            cv=effective_cv,
        )
        calibrator.fit(x_scaled, y_train)

        self.scaler = scaler
        self.calibrator = calibrator

        genuine_count = int(np.sum(y_train == LABEL_GENUINE))
        cg_count = int(np.sum(y_train == LABEL_COMPUTER_GENERATED))
        if training_texts is not None:
            data_hash = compute_data_hash(training_texts, y_train.tolist())
        else:
            hasher = hashlib.sha256()
            hasher.update(np.ascontiguousarray(x_train).tobytes())
            hasher.update(np.ascontiguousarray(y_train).tobytes())
            data_hash = hasher.hexdigest()

        self.metadata = PipelineMetadata(
            model_version=self.model_version,
            encoder_name=self.encoder_name,
            svm_c=self.svm_c,
            cutoff=self.cutoff,
            low_confidence_half_width=self.low_confidence_half_width,
            random_seed=self.random_seed,
            calibration_cv=effective_cv,
            training_data_hash=data_hash,
            training_counts={
                "total": int(len(y_train)),
                "genuine": genuine_count,
                "computer_generated": cg_count,
            },
            validation_metrics=dict(validation_metrics or {}),
            git_commit=git_commit if git_commit is not None else get_git_commit(),
            training_date=training_date or datetime.now(UTC).isoformat(),
        )
        return self

    def predict_proba(
        self,
        embeddings: NDArray[np.float32] | NDArray[np.float64],
    ) -> NDArray[np.float64]:
        """Return calibrated class probabilities [P(Genuine), P(CG)]."""
        if not self.is_fitted or self.scaler is None or self.calibrator is None:
            raise RuntimeError("Pipeline must be fitted or loaded before calling predict_proba.")
        x_eval = np.asarray(embeddings, dtype=np.float64)
        if x_eval.ndim != 2:
            raise ValueError("embeddings must be a 2D array.")
        x_scaled = self.scaler.transform(x_eval)
        return np.asarray(self.calibrator.predict_proba(x_scaled), dtype=np.float64)

    def predict_proba_cg(
        self,
        embeddings: NDArray[np.float32] | NDArray[np.float64],
    ) -> NDArray[np.float64]:
        """Return calibrated probability of Computer-Generated (class 1)."""
        return self.predict_proba(embeddings)[:, 1]

    def predict_single(
        self,
        embedding: NDArray[np.float32] | NDArray[np.float64],
    ) -> PipelinePrediction:
        """Classify a single embedding vector using configured cutoff and confidence band."""
        arr = np.asarray(embedding, dtype=np.float64)
        if arr.ndim == 1:
            arr = arr.reshape(1, -1)
        prob_cg = float(self.predict_proba_cg(arr)[0])
        if prob_cg >= self.cutoff:
            label = LABEL_TEXT_CG
            confidence = prob_cg
        else:
            label = LABEL_TEXT_GENUINE
            confidence = 1.0 - prob_cg
        low_confidence = abs(prob_cg - self.cutoff) <= self.low_confidence_half_width
        return PipelinePrediction(
            label=label,
            probability_cg=round(prob_cg, 6),
            confidence=round(confidence, 6),
            low_confidence=low_confidence,
            model_version=self.model_version,
        )

    def save(self, version_dir: Path) -> Path:
        """Persist the fitted scaler/calibrator artifact and metadata.json."""
        if not self.is_fitted or self.metadata is None:
            raise RuntimeError("Cannot save an unfitted pipeline.")
        version_dir.mkdir(parents=True, exist_ok=True)
        artifact_path = version_dir / PIPELINE_ARTIFACT_NAME
        metadata_path = version_dir / METADATA_FILE_NAME

        joblib.dump(
            {
                "scaler": self.scaler,
                "calibrator": self.calibrator,
            },
            artifact_path,
        )
        metadata_path.write_text(
            json.dumps(asdict(self.metadata), indent=2, sort_keys=True),
            encoding="utf-8",
        )
        return version_dir

    @classmethod
    def load(cls, version_dir: Path) -> "CalibratedSVMPipeline":
        """Load a versioned pipeline artifact and its metadata.json."""
        artifact_path = version_dir / PIPELINE_ARTIFACT_NAME
        metadata_path = version_dir / METADATA_FILE_NAME

        if not artifact_path.exists():
            raise FileNotFoundError(f"Missing pipeline artifact: {artifact_path}")
        if not metadata_path.exists():
            raise FileNotFoundError(f"Missing pipeline metadata: {metadata_path}")

        raw_meta: dict[str, Any] = json.loads(metadata_path.read_text(encoding="utf-8"))
        meta = PipelineMetadata(
            model_version=str(raw_meta["model_version"]),
            encoder_name=str(raw_meta["encoder_name"]),
            svm_c=float(raw_meta["svm_c"]),
            cutoff=float(raw_meta["cutoff"]),
            low_confidence_half_width=float(raw_meta["low_confidence_half_width"]),
            random_seed=int(raw_meta["random_seed"]),
            calibration_cv=int(raw_meta["calibration_cv"]),
            training_data_hash=str(raw_meta["training_data_hash"]),
            training_counts=dict(raw_meta["training_counts"]),
            validation_metrics=dict(raw_meta.get("validation_metrics", {})),
            git_commit=str(raw_meta.get("git_commit", "unknown")),
            training_date=str(raw_meta.get("training_date", "")),
        )

        pipeline = cls(
            model_version=meta.model_version,
            encoder_name=meta.encoder_name,
            svm_c=meta.svm_c,
            cutoff=meta.cutoff,
            low_confidence_half_width=meta.low_confidence_half_width,
            random_seed=meta.random_seed,
            calibration_cv=meta.calibration_cv,
        )
        bundle = joblib.load(artifact_path)
        pipeline.scaler = bundle["scaler"]
        pipeline.calibrator = bundle["calibrator"]
        pipeline.metadata = meta
        return pipeline
