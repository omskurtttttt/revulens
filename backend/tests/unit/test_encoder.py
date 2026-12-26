"""Unit tests for the frozen Transformer encoder and attention-mask mean pooling."""

from types import SimpleNamespace

import numpy as np
import pytest
import torch

from backend.app.ml.encoder import FrozenTransformerEncoder, mean_pool


class _DummyTokenizer:
    """Minimal deterministic tokenizer for offline unit tests."""

    def __call__(
        self,
        texts: list[str],
        padding: bool = True,
        truncation: bool = True,
        max_length: int = 256,
        return_tensors: str = "pt",
    ) -> dict[str, torch.Tensor]:
        del padding, truncation, return_tensors
        tokenized = [t.split()[:max_length] for t in texts]
        seq_len = max((len(t) for t in tokenized), default=1)
        seq_len = max(seq_len, 1)

        input_ids = torch.zeros((len(texts), seq_len), dtype=torch.long)
        attention_mask = torch.zeros((len(texts), seq_len), dtype=torch.long)

        for row_idx, tokens in enumerate(tokenized):
            for col_idx, tok in enumerate(tokens):
                input_ids[row_idx, col_idx] = (sum(ord(c) for c in tok) % 97) + 1
                attention_mask[row_idx, col_idx] = 1

        return {"input_ids": input_ids, "attention_mask": attention_mask}


class _DummyModel(torch.nn.Module):
    """Minimal deterministic Transformer-like module for offline unit tests."""

    def __init__(self, hidden_size: int = 4) -> None:
        super().__init__()
        self.config = SimpleNamespace(hidden_size=hidden_size)
        self.embedding = torch.nn.Embedding(100, hidden_size)
        with torch.no_grad():
            for idx in range(100):
                self.embedding.weight[idx] = torch.tensor(
                    [(idx + j) * 0.1 for j in range(hidden_size)], dtype=torch.float32
                )

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
    ) -> SimpleNamespace:
        del attention_mask
        return SimpleNamespace(last_hidden_state=self.embedding(input_ids))


def test_mean_pool_ignores_padding_tokens() -> None:
    """Verify masked mean pooling excludes zero-mask padding positions."""
    hidden = torch.tensor(
        [
            [[2.0, 4.0], [6.0, 8.0], [999.0, 999.0]],
            [[1.0, 3.0], [999.0, 999.0], [999.0, 999.0]],
        ],
        dtype=torch.float32,
    )
    mask = torch.tensor([[1, 1, 0], [1, 0, 0]], dtype=torch.long)

    pooled = mean_pool(hidden, mask)
    expected = torch.tensor([[4.0, 6.0], [1.0, 3.0]], dtype=torch.float32)
    assert torch.allclose(pooled, expected)


def test_frozen_encoder_freezes_weights_and_is_deterministic() -> None:
    """Verify parameters have requires_grad=False and embeddings are deterministic."""
    encoder = FrozenTransformerEncoder(
        encoder_name="dummy-encoder",
        max_length=16,
        device="cpu",
        tokenizer=_DummyTokenizer(),
        model=_DummyModel(hidden_size=4),
    )

    assert all(not p.requires_grad for p in encoder.model.parameters())
    assert not encoder.model.training

    texts = ["Maganda ang item!", "Mabilis ang delivery, salamat po."]
    emb1 = encoder.embed(texts, batch_size=1)
    emb2 = encoder.embed(texts, batch_size=2)

    assert emb1.shape == (2, 4)
    assert emb1.dtype == np.float32
    assert np.allclose(emb1, emb2)


def test_frozen_encoder_handles_empty_input() -> None:
    """Verify empty text list returns (0, hidden_dim) array."""
    encoder = FrozenTransformerEncoder(
        encoder_name="dummy-encoder",
        device="cpu",
        tokenizer=_DummyTokenizer(),
        model=_DummyModel(hidden_size=6),
    )
    out = encoder.embed([])
    assert out.shape == (0, 6)


@pytest.mark.slow
def test_real_multilingual_distilbert_encoder_shapes_and_determinism() -> None:
    """Verify real Hugging Face default encoder loads frozen and is deterministic."""
    encoder = FrozenTransformerEncoder(
        encoder_name="distilbert-base-multilingual-cased",
        max_length=64,
        device="cpu",
    )
    assert all(not p.requires_grad for p in encoder.model.parameters())

    emb1 = encoder.embed(["Maganda ang quality ng item."])
    emb2 = encoder.embed(["Maganda ang quality ng item."])
    assert emb1.shape == (1, 768)
    assert np.allclose(emb1, emb2)


def test_is_truncated_uses_token_count() -> None:
    """A text under the word limit can still exceed the encoder token limit."""

    def tokenizer(text: str, truncation: bool = False) -> dict[str, list[int]]:
        return {"input_ids": [0] * (2 * len(text.split()))}

    encoder = FrozenTransformerEncoder(
        encoder_name="dummy-encoder", max_length=8, tokenizer=tokenizer, model=_DummyModel()
    )
    assert encoder.is_truncated("isa dalawa tatlo apat") is False
    assert encoder.is_truncated("isa dalawa tatlo apat lima") is True
