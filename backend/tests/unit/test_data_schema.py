"""Unit tests for dataset record schemas and column contracts."""

import pytest
from pydantic import ValidationError

from backend.app.data.schema import (
    COLLECTOR_COLUMNS,
    LABEL_COMPUTER_GENERATED,
    LABEL_GENUINE,
    MERGED_COLUMNS,
    CollectorRecord,
    DatasetRecord,
)


def test_column_contracts_match_thesis_spec() -> None:
    """Verify 6-column collector contract and 9-column merged schema."""
    assert COLLECTOR_COLUMNS == (
        "text",
        "rating",
        "category",
        "platform",
        "language",
        "product_id",
    )
    assert MERGED_COLUMNS == (
        "text",
        "rating",
        "category",
        "platform",
        "language",
        "product_id",
        "label",
        "source",
        "batch_id",
    )


def test_collector_record_validates_and_normalizes_platform() -> None:
    """Verify valid collector rows pass and reject English or bad ratings."""
    rec = CollectorRecord(
        text="Maganda ang tela at sulit sa presyo.",
        rating=5,
        category="Fashion",
        platform="TikTok Shop",
        language="Filipino",
        product_id="RB-P001",
    )
    assert rec.platform == "tiktok"

    with pytest.raises(ValidationError):
        CollectorRecord(
            text="Great product",
            rating=5,
            category="Fashion",
            platform="shopee",
            language="English",  # type: ignore[arg-type]
            product_id="RB-P002",
        )

    with pytest.raises(ValidationError):
        CollectorRecord(
            text="Okay lang",
            rating=6,
            category="Fashion",
            platform="shopee",
            language="Taglish",
            product_id="RB-P003",
        )


def test_dataset_record_requires_batch_id_for_generated() -> None:
    """Verify generated rows require batch_id while collected rows do not."""
    collected = DatasetRecord(
        text="Maayos naman ang packaging.",
        rating=4,
        category="Home",
        platform="lazada",
        language="Taglish",
        product_id="KL-P010",
        label=LABEL_GENUINE,
        source="collected",
        batch_id=None,
    )
    assert collected.label == 0

    with pytest.raises(ValidationError):
        DatasetRecord(
            text="Napakaganda ng produktong ito.",
            rating=5,
            category="Home",
            platform="lazada",
            language="Filipino",
            product_id="KL-P010",
            label=LABEL_COMPUTER_GENERATED,
            source="generated",
            batch_id=None,
        )

    generated = DatasetRecord(
        text="Napakaganda ng produktong ito.",
        rating=5,
        category="Home",
        platform="lazada",
        language="Filipino",
        product_id="KL-P010",
        label=LABEL_COMPUTER_GENERATED,
        source="generated",
        batch_id="batch-2026-01",
    )
    assert generated.batch_id == "batch-2026-01"
