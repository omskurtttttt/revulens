"""TF-IDF (word unigrams and bigrams) + LinearSVC baseline model for comparison."""

import json
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import joblib
import numpy as np
from numpy.typing import NDArray
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import LinearSVC

from backend.app.data.schema import LABEL_COMPUTER_GENERATED, LABEL_GENUINE
from backend.app.ml.pipeline import compute_data_hash, get_git_commit
from backend.app.ml.preprocess import clean_text

BASELINE_ARTIFACT_NAME = "baseline.joblib"
BASELINE_METADATA_NAME = "metadata.json"


@dataclass
class BaselineMetadata:
    """Metadata saved alongside every TF-IDF baseline artifact."""

    model_version: str
    model_type: str
    ngram_range: list[int]
    svm_c: float
    random_seed: int
    training_data_hash: str
    training_counts: dict[str, int]
    validation_metrics: dict[str, Any] = field(default_factory=dict)
    git_commit: str = "unknown"
    training_date: str = ""


class TfidfBaseline:
    """TF-IDF (word unigrams and bigrams) + LinearSVC comparison baseline."""

    def __init__(
        self,
        model_version: str = "baseline-v0001",
        svm_c: float = 1.0,
        ngram_range: tuple[int, int] = (1, 2),
        max_features: int | None = None,
        random_seed: int = 42,
    ) -> None:
        if svm_c <= 0:
            raise ValueError("svm_c must be positive.")

        self.model_version = model_version
        self.svm_c = svm_c
        self.ngram_range = ngram_range
        self.max_features = max_features
        self.random_seed = random_seed

        self.vectorizer: TfidfVectorizer | None = None
        self.classifier: LinearSVC | None = None
        self.metadata: BaselineMetadata | None = None

    @property
    def is_fitted(self) -> bool:
        """Return True when both vectorizer and LinearSVC are fitted."""
        return self.vectorizer is not None and self.classifier is not None

    def fit(
        self,
        texts: list[str],
        labels: list[int] | NDArray[np.int64],
        *,
        validation_metrics: dict[str, Any] | None = None,
        git_commit: str | None = None,
        training_date: str | None = None,
    ) -> "TfidfBaseline":
        """Fit TF-IDF vectorizer and LinearSVC strictly on training texts and labels."""
        if len(texts) != len(labels):
            raise ValueError("texts and labels must have the same length.")
        if not texts:
            raise ValueError("Training texts must not be empty.")

        y_train = np.asarray(labels, dtype=np.int64)
        unique_classes = set(np.unique(y_train).tolist())
        if unique_classes != {LABEL_GENUINE, LABEL_COMPUTER_GENERATED}:
            raise ValueError("Training labels must contain both Genuine (0) and CG (1).")

        cleaned = [clean_text(t) for t in texts]
        vectorizer = TfidfVectorizer(
            ngram_range=self.ngram_range,
            max_features=self.max_features,
        )
        x_train = vectorizer.fit_transform(cleaned)

        classifier = LinearSVC(C=self.svm_c, random_state=self.random_seed)
        classifier.fit(x_train, y_train)

        self.vectorizer = vectorizer
        self.classifier = classifier
        self.metadata = BaselineMetadata(
            model_version=self.model_version,
            model_type="tfidf_linear_svc",
            ngram_range=[self.ngram_range[0], self.ngram_range[1]],
            svm_c=self.svm_c,
            random_seed=self.random_seed,
            training_data_hash=compute_data_hash(texts, y_train.tolist()),
            training_counts={
                "total": int(len(y_train)),
                "genuine": int(np.sum(y_train == LABEL_GENUINE)),
                "computer_generated": int(np.sum(y_train == LABEL_COMPUTER_GENERATED)),
            },
            validation_metrics=dict(validation_metrics or {}),
            git_commit=git_commit if git_commit is not None else get_git_commit(),
            training_date=training_date or datetime.now(UTC).isoformat(),
        )
        return self

    def predict(self, texts: list[str]) -> NDArray[np.int64]:
        """Predict binary labels (0=Genuine, 1=Computer-Generated) for input texts."""
        if not self.is_fitted or self.vectorizer is None or self.classifier is None:
            raise RuntimeError("Baseline must be fitted or loaded before calling predict.")
        cleaned = [clean_text(t) for t in texts]
        x_eval = self.vectorizer.transform(cleaned)
        return np.asarray(self.classifier.predict(x_eval), dtype=np.int64)

    def decision_function(self, texts: list[str]) -> NDArray[np.float64]:
        """Return signed LinearSVC decision scores."""
        if not self.is_fitted or self.vectorizer is None or self.classifier is None:
            raise RuntimeError(
                "Baseline must be fitted or loaded before calling decision_function."
            )
        cleaned = [clean_text(t) for t in texts]
        x_eval = self.vectorizer.transform(cleaned)
        return np.asarray(self.classifier.decision_function(x_eval), dtype=np.float64)

    def save(self, version_dir: Path) -> Path:
        """Persist fitted baseline model and metadata.json."""
        if not self.is_fitted or self.metadata is None:
            raise RuntimeError("Cannot save an unfitted baseline.")
        version_dir.mkdir(parents=True, exist_ok=True)
        joblib.dump(
            {
                "vectorizer": self.vectorizer,
                "classifier": self.classifier,
            },
            version_dir / BASELINE_ARTIFACT_NAME,
        )
        (version_dir / BASELINE_METADATA_NAME).write_text(
            json.dumps(asdict(self.metadata), indent=2, sort_keys=True),
            encoding="utf-8",
        )
        return version_dir

    @classmethod
    def load(cls, version_dir: Path) -> "TfidfBaseline":
        """Load a saved TF-IDF baseline artifact and its metadata.json."""
        artifact_path = version_dir / BASELINE_ARTIFACT_NAME
        metadata_path = version_dir / BASELINE_METADATA_NAME
        if not artifact_path.exists():
            raise FileNotFoundError(f"Missing baseline artifact: {artifact_path}")
        if not metadata_path.exists():
            raise FileNotFoundError(f"Missing baseline metadata: {metadata_path}")

        raw_meta: dict[str, Any] = json.loads(metadata_path.read_text(encoding="utf-8"))
        ngram_list = raw_meta["ngram_range"]
        meta = BaselineMetadata(
            model_version=str(raw_meta["model_version"]),
            model_type=str(raw_meta["model_type"]),
            ngram_range=[int(ngram_list[0]), int(ngram_list[1])],
            svm_c=float(raw_meta["svm_c"]),
            random_seed=int(raw_meta["random_seed"]),
            training_data_hash=str(raw_meta["training_data_hash"]),
            training_counts=dict(raw_meta["training_counts"]),
            validation_metrics=dict(raw_meta.get("validation_metrics", {})),
            git_commit=str(raw_meta.get("git_commit", "unknown")),
            training_date=str(raw_meta.get("training_date", "")),
        )

        baseline = cls(
            model_version=meta.model_version,
            svm_c=meta.svm_c,
            ngram_range=(meta.ngram_range[0], meta.ngram_range[1]),
            random_seed=meta.random_seed,
        )
        bundle = joblib.load(artifact_path)
        baseline.vectorizer = bundle["vectorizer"]
        baseline.classifier = bundle["classifier"]
        baseline.metadata = meta
        return baseline
