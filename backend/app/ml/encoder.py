"""Frozen Hugging Face Transformer encoder with attention-mask-aware mean pooling."""

from types import SimpleNamespace
from typing import Any

import numpy as np
import torch
from numpy.typing import NDArray
from transformers import AutoModel, AutoTokenizer

from backend.app.ml.preprocess import clean_text

# Tokenizer limit of the candidate encoders. The word limit for selected text is separate.
DEFAULT_MAX_TOKENS = 512


def mean_pool(last_hidden_state: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
    """Compute attention-mask-aware mean pooling over token embeddings."""
    if last_hidden_state.ndim != 3:
        raise ValueError("last_hidden_state must have shape (batch, seq_len, hidden_dim).")
    if attention_mask.ndim != 2:
        raise ValueError("attention_mask must have shape (batch, seq_len).")

    mask_expanded = (
        attention_mask.unsqueeze(-1).expand(last_hidden_state.size()).to(last_hidden_state.dtype)
    )
    summed = torch.sum(last_hidden_state * mask_expanded, dim=1)
    counts = torch.clamp(mask_expanded.sum(dim=1), min=1e-9)
    return summed / counts


class FrozenTransformerEncoder:
    """Feature extractor wrapping a frozen Hugging Face Transformer encoder."""

    def __init__(
        self,
        encoder_name: str = "distilbert-base-multilingual-cased",
        max_length: int = DEFAULT_MAX_TOKENS,
        device: str | None = None,
        tokenizer: Any | None = None,
        model: Any | None = None,
    ) -> None:
        if max_length <= 0:
            raise ValueError("max_length must be positive.")

        self.encoder_name = encoder_name
        self.max_length = max_length
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))

        self.tokenizer: Any = (
            tokenizer if tokenizer is not None else AutoTokenizer.from_pretrained(encoder_name)
        )
        self.model: Any = model if model is not None else AutoModel.from_pretrained(encoder_name)
        self._freeze_model()

    def _freeze_model(self) -> None:
        """Disable gradient updates and switch the encoder to evaluation mode."""
        self.model.to(self.device)
        self.model.eval()
        for param in self.model.parameters():
            param.requires_grad = False

    @property
    def embedding_dim(self) -> int:
        """Return hidden embedding dimension from the underlying model config."""
        config = getattr(self.model, "config", SimpleNamespace(hidden_size=768))
        return int(getattr(config, "hidden_size", 768))

    def is_truncated(self, text: str) -> bool:
        """Return True when the text has more tokens than the encoder reads."""
        ids = self.tokenizer(clean_text(text), truncation=False)["input_ids"]
        return len(ids) > self.max_length

    def embed(
        self,
        texts: list[str],
        batch_size: int = 32,
        preprocess: bool = True,
    ) -> NDArray[np.float32]:
        """Encode texts into a 2D float32 numpy array of pooled embeddings."""
        if batch_size <= 0:
            raise ValueError("batch_size must be positive.")
        if not texts:
            return np.empty((0, self.embedding_dim), dtype=np.float32)

        prepared = [clean_text(t) if preprocess else t for t in texts]
        batches: list[NDArray[np.float32]] = []

        with torch.inference_mode():
            for start in range(0, len(prepared), batch_size):
                chunk = prepared[start : start + batch_size]
                encoded = self.tokenizer(
                    chunk,
                    padding=True,
                    truncation=True,
                    max_length=self.max_length,
                    return_tensors="pt",
                )
                model_inputs = {
                    k: v.to(self.device) if isinstance(v, torch.Tensor) else v
                    for k, v in encoded.items()
                }
                outputs = self.model(**model_inputs)
                pooled = mean_pool(outputs.last_hidden_state, model_inputs["attention_mask"])
                batches.append(pooled.detach().cpu().numpy().astype(np.float32))

        return np.vstack(batches)
