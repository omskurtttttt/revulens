"""Serve the active registry model and reload it when the active pointer changes."""

import threading
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import numpy as np
from numpy.typing import NDArray

from backend.app.config import Settings
from backend.app.logging_config import get_logger
from backend.app.ml.encoder import FrozenTransformerEncoder
from backend.app.ml.explain import WordShapExplainer
from backend.app.ml.pipeline import LABEL_TEXT_CG, LABEL_TEXT_GENUINE, CalibratedSVMPipeline
from backend.app.ml.preprocess import LanguageCode, detect_language, preprocess_text
from backend.app.ml.registry import ModelRegistry, RegisteredVersion
from backend.app.ml.stub import StubClassifier, StubEncoder

logger = get_logger(__name__)

STUB_ENCODER_NAME = "stub-hash-encoder"


@dataclass(frozen=True)
class ServedPrediction:
    """Prediction fields returned by /classify."""

    label: str
    probability_cg: float
    confidence: float
    low_confidence: bool
    model_version: str
    truncated: bool
    language: LanguageCode


class ModelClassifier:
    """A fitted pipeline together with the encoder it was trained with."""

    def __init__(self, version: RegisteredVersion, encoder: Any) -> None:
        self.pipeline = CalibratedSVMPipeline.load(version.artifact_dir)
        self.encoder = encoder
        self.model_version = version.version
        self.encoder_name = version.encoder_name
        self.training_date = version.training_date
        self.metrics_summary: dict[str, Any] = dict(version.metadata.get("validation_metrics", {}))

    def predict_proba(self, texts: list[str]) -> NDArray[np.float64]:
        """Return the calibrated Computer-Generated probability for each text."""
        embeddings = np.asarray(self.encoder.embed(texts), dtype=np.float32)
        return self.pipeline.predict_proba_cg(embeddings)

    def classify(
        self,
        text: str,
        cutoff: float = 0.50,
        low_confidence_half_width: float = 0.10,
        max_words: int = 256,
    ) -> ServedPrediction:
        """Classify one review."""
        prep = preprocess_text(text, max_words=max_words)
        prob_cg = float(self.predict_proba([prep.text])[0])
        # The stub encoder has no token limit, so it has no is_truncated method.
        is_truncated = getattr(self.encoder, "is_truncated", None)
        tokens_cut = bool(is_truncated(prep.text)) if is_truncated else False
        is_cg = prob_cg >= cutoff
        return ServedPrediction(
            label=LABEL_TEXT_CG if is_cg else LABEL_TEXT_GENUINE,
            probability_cg=round(prob_cg, 6),
            confidence=round(prob_cg if is_cg else 1.0 - prob_cg, 6),
            low_confidence=abs(prob_cg - cutoff) <= low_confidence_half_width,
            model_version=self.model_version,
            truncated=prep.truncated or tokens_cut,
            language=detect_language(text),
        )


Classifier = StubClassifier | ModelClassifier
ServedModel = tuple[Classifier, WordShapExplainer]


class ModelProvider:
    """Return the classifier and explainer that match the current active version."""

    def __init__(
        self,
        settings: Settings,
        encoder_factory: Callable[[str], Any] | None = None,
    ) -> None:
        self.settings = settings
        self.registry = ModelRegistry(settings.models_dir)
        self._encoder_factory = encoder_factory or FrozenTransformerEncoder
        self._encoders: dict[str, Any] = {}
        self._loaded: ServedModel | None = None
        self._lock = threading.Lock()

    def current(self) -> ServedModel | None:
        """Return the served model, reloading it if the active pointer moved."""
        with self._lock:
            try:
                self._refresh()
            except Exception as exc:  # keep serving the previous model
                logger.error("Could not load the active model: %s", type(exc).__name__)
            return self._loaded

    def _refresh(self) -> None:
        if self.settings.use_stub:
            if self._loaded is None:
                self._set(StubClassifier(encoder_name=STUB_ENCODER_NAME))
            return
        active = self.registry.get_active()
        if active is None:
            self._loaded = None
            return
        if self._loaded is not None and self._loaded[0].model_version == active.version:
            return
        self._set(ModelClassifier(active, self._encoder(active.encoder_name)))

    def _encoder(self, name: str) -> Any:
        if name not in self._encoders:
            self._encoders[name] = (
                StubEncoder(dim=32) if name == STUB_ENCODER_NAME else self._encoder_factory(name)
            )
        return self._encoders[name]

    def _set(self, classifier: Classifier) -> None:
        explainer = WordShapExplainer(
            predict_proba_fn=classifier.predict_proba,
            model_version=classifier.model_version,
            seed=self.settings.random_seed,
        )
        self._loaded = (classifier, explainer)
