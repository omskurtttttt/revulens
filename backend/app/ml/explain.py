"""Word-level SHAP explainer wrapping the full text-to-probability pipeline."""

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import shap

from backend.app.ml.preprocess import preprocess_text

DIRECTION_NOTE = "positive contribution pushes toward Computer-Generated"


@dataclass(frozen=True)
class WordContribution:
    """Single word-level SHAP attribution."""

    word: str
    contribution: float


@dataclass(frozen=True)
class ExplanationResult:
    """Structured SHAP explanation result for one review text."""

    tokens: list[WordContribution]
    base_value: float
    direction_note: str
    model_version: str


class WordShapExplainer:
    """Post-hoc word-level SHAP explainer using shap.maskers.Text.

    SHAP explains how the model reacted to words in this input; it is not proof
    that a word makes a review computer-generated.
    """

    def __init__(
        self,
        predict_proba_fn: Callable[[list[str]], Sequence[float] | np.ndarray],
        *,
        model_version: str = "stub-v0001",
        max_evals: int = 128,
        seed: int = 42,
    ) -> None:
        if max_evals < 1:
            raise ValueError("max_evals must be positive.")

        self._predict_proba_fn = predict_proba_fn
        self.model_version = model_version
        self.max_evals = max_evals
        self.seed = seed

        def _wrapped(texts: Any) -> np.ndarray:
            text_list = [str(item) for item in texts]
            probs = np.asarray(self._predict_proba_fn(text_list), dtype=np.float64)
            return probs.reshape(-1)

        masker = shap.maskers.Text(r"\W+")
        self._explainer: Any = shap.Explainer(
            _wrapped,
            masker=masker,
            seed=self.seed,
        )

    def explain(self, text: str, *, max_words: int = 256) -> ExplanationResult:
        """Compute word-level SHAP contributions for a single review text."""
        prep = preprocess_text(text, max_words=max_words)
        if not prep.text:
            return ExplanationResult(
                tokens=[],
                base_value=0.5,
                direction_note=DIRECTION_NOTE,
                model_version=self.model_version,
            )

        words = prep.text.split()
        # Ensure max_evals is large enough for SHAP's partition explainer on longer texts.
        effective_max_evals = max(self.max_evals, 2 * len(words) + 1)
        shap_values = self._explainer([prep.text], max_evals=effective_max_evals)

        raw_tokens = shap_values.data[0]
        raw_vals = np.asarray(shap_values.values[0], dtype=np.float64).reshape(-1)
        base_raw = np.asarray(shap_values.base_values[0], dtype=np.float64).reshape(-1)
        base_value = round(float(base_raw[0]), 6) if base_raw.size > 0 else 0.5

        tokens: list[WordContribution] = []
        for raw_tok, val in zip(raw_tokens, raw_vals, strict=True):
            word = str(raw_tok).strip()
            if not word:
                continue
            tokens.append(WordContribution(word=word, contribution=round(float(val), 6)))

        return ExplanationResult(
            tokens=tokens,
            base_value=base_value,
            direction_note=DIRECTION_NOTE,
            model_version=self.model_version,
        )
