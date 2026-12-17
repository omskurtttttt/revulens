"""Deterministic stub encoder and classifier for development and tests without datasets."""

import hashlib
import math
from dataclasses import dataclass
from typing import Any

from backend.app.ml.preprocess import LanguageCode, clean_text, detect_language, preprocess_text

_STUB_CG_CUES = frozenset(
    {
        "exceeded",
        "expectations",
        "highly",
        "recommended",
        "craftsmanship",
        "seamless",
        "remarkable",
        "exceptional",
        "flawless",
        "outstanding",
        "napakahusay",
        "kahanga",
        "perpekto",
        "inirerekomenda",
    }
)

_STUB_GENUINE_CUES = frozenset(
    {
        "naman",
        "medyo",
        "sulit",
        "salamat",
        "maayos",
        "mabilis",
        "ok",
        "okay",
        "yung",
        "lang",
        "po",
        "kaso",
        "pero",
        "legit",
    }
)


@dataclass(frozen=True)
class StubPrediction:
    """Prediction output produced by the deterministic stub classifier."""

    label: str
    probability_cg: float
    confidence: float
    low_confidence: bool
    model_version: str
    truncated: bool
    language: LanguageCode


class StubEncoder:
    """Deterministic hash-based text encoder producing fixed-size unit vectors."""

    def __init__(self, dim: int = 32) -> None:
        if dim <= 0:
            raise ValueError("Embedding dimension must be positive.")
        self.dim = dim

    def embed_one(self, text: str) -> list[float]:
        """Hash cleaned tokens into a deterministic L2-normalized vector."""
        cleaned = clean_text(text)
        tokens = cleaned.split()
        vec = [0.0] * self.dim
        if not tokens:
            return vec

        for token in tokens:
            digest = hashlib.sha256(token.encode("utf-8")).digest()
            for i in range(self.dim):
                byte_val = digest[i % len(digest)]
                signed = (byte_val / 127.5) - 1.0
                vec[i] += signed

        norm = math.sqrt(sum(v * v for v in vec))
        if norm > 0.0:
            vec = [v / norm for v in vec]
        return vec

    def embed(self, texts: list[str]) -> list[list[float]]:
        """Encode a batch of texts into fixed-size vectors."""
        return [self.embed_one(t) for t in texts]


class StubClassifier:
    """Deterministic stub pipeline mimicking calibrated Transformer-SVM output."""

    def __init__(
        self,
        model_version: str = "stub-v0001",
        encoder_name: str = "stub-hash-encoder",
        dim: int = 32,
    ) -> None:
        self.model_version = model_version
        self.encoder_name = encoder_name
        self.training_date: str | None = None
        self.metrics_summary: dict[str, Any] = {"stub": True}
        self.encoder = StubEncoder(dim=dim)

    def predict_proba_cg(self, text: str) -> float:
        """Compute a deterministic probability in [0.0, 1.0] for Computer-Generated."""
        cleaned = clean_text(text)
        if not cleaned:
            return 0.5

        tokens = cleaned.split()
        vec = self.encoder.embed_one(cleaned)
        # Stable linear projection over the hash vector.
        base_logit = sum(v * (0.25 if idx % 2 == 0 else -0.20) for idx, v in enumerate(vec))

        cue_score = 0.0
        for tok in tokens:
            if tok in _STUB_CG_CUES:
                cue_score += 0.9
            elif tok in _STUB_GENUINE_CUES:
                cue_score -= 0.7

        logit = max(-10.0, min(10.0, base_logit + cue_score))
        prob = 1.0 / (1.0 + math.exp(-logit))
        return round(prob, 6)

    def predict_proba(self, texts: list[str]) -> list[float]:
        """Return Computer-Generated probabilities for a batch of texts."""
        return [self.predict_proba_cg(t) for t in texts]

    def classify(
        self,
        text: str,
        cutoff: float = 0.50,
        low_confidence_half_width: float = 0.10,
        max_words: int = 256,
    ) -> StubPrediction:
        """Preprocess, detect language, and return a calibrated-style stub prediction."""
        prep = preprocess_text(text, max_words=max_words)
        language = detect_language(text)
        prob_cg = self.predict_proba_cg(prep.text)

        if prob_cg >= cutoff:
            label = "Potentially Computer-Generated"
            confidence = prob_cg
        else:
            label = "Likely Genuine"
            confidence = round(1.0 - prob_cg, 6)

        low_confidence = abs(prob_cg - cutoff) <= low_confidence_half_width

        return StubPrediction(
            label=label,
            probability_cg=prob_cg,
            confidence=confidence,
            low_confidence=low_confidence,
            model_version=self.model_version,
            truncated=prep.truncated,
            language=language,
        )
