"""Unit and leakage tests for the grouped stratified 80:10:10 splitter."""

import csv
from pathlib import Path

import pytest

from backend.app.data.schema import LABEL_COMPUTER_GENERATED, LABEL_GENUINE, DatasetRecord
from backend.app.data.splits import (
    check_product_id_leakage,
    grouped_stratified_split,
    write_splits_csv,
)

FIXTURE_PATH = Path("backend/tests/fixtures/synthetic_reviews.csv")


def _load_fixture_records() -> list[DatasetRecord]:
    records: list[DatasetRecord] = []
    with FIXTURE_PATH.open("r", encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            records.append(
                DatasetRecord(
                    text=row["text"],
                    rating=int(row["rating"]),
                    category=row["category"],
                    platform=row["platform"],
                    language=row["language"],  # type: ignore[arg-type]
                    product_id=row["product_id"],
                    label=int(row["label"]),  # type: ignore[arg-type]
                    source=row["source"],  # type: ignore[arg-type]
                    batch_id=row["batch_id"] or None,
                )
            )
    return records


def test_grouped_stratified_split_on_fixture_no_leakage(tmp_path: Path) -> None:
    """Verify 80:10:10 proportions, stratification, reproducibility, and zero product leakage."""
    records = _load_fixture_records()
    s1 = grouped_stratified_split(records, seed=42)
    s2 = grouped_stratified_split(records, seed=42)
    assert s1 == s2

    total = len(s1.train) + len(s1.validation) + len(s1.test)
    assert total == len(records)

    # Allow slight rounding drift from keeping paired product groups intact.
    assert 0.72 <= len(s1.train) / total <= 0.88
    assert 0.05 <= len(s1.validation) / total <= 0.16
    assert 0.05 <= len(s1.test) / total <= 0.16

    for part in (s1.train, s1.validation, s1.test):
        assert {r.label for r in part} == {LABEL_GENUINE, LABEL_COMPUTER_GENERATED}
        assert {r.language for r in part} == {"Filipino", "Taglish", "en"}

    leakage = check_product_id_leakage(s1)
    assert leakage["train_validation"] == set()
    assert leakage["train_test"] == set()
    assert leakage["validation_test"] == set()

    train_p, val_p, test_p = write_splits_csv(s1, tmp_path / "splits")
    assert train_p.exists() and val_p.exists() and test_p.exists()


def test_near_duplicates_stay_in_same_partition() -> None:
    """Verify near-duplicate texts with distinct product_ids never cross partitions."""
    base_records: list[DatasetRecord] = []
    for idx in range(20):
        base_records.append(
            DatasetRecord(
                text=f"Unique review item number {idx} with distinct wording alpha {idx}.",
                rating=5,
                category="Gadgets",
                platform="shopee",
                language="Filipino",
                product_id=f"P-{idx:03d}",
                label=LABEL_GENUINE if idx % 2 == 0 else LABEL_COMPUTER_GENERATED,
                source="collected" if idx % 2 == 0 else "generated",
                batch_id=None if idx % 2 == 0 else "batch-01",
            )
        )

    dup_a = DatasetRecord(
        text="Maganda ang kalidad ng charger na ito at mabilis magcharge sa phone.",
        rating=5,
        category="Gadgets",
        platform="shopee",
        language="Filipino",
        product_id="DUP-A",
        label=LABEL_GENUINE,
        source="collected",
        batch_id=None,
    )
    dup_b = DatasetRecord(
        text="Maganda ang kalidad ng charger na ito at mabilis magcharge sa phone po.",
        rating=5,
        category="Gadgets",
        platform="lazada",
        language="Filipino",
        product_id="DUP-B",
        label=LABEL_GENUINE,
        source="collected",
        batch_id=None,
    )
    all_records = [*base_records, dup_a, dup_b]

    splits = grouped_stratified_split(all_records, near_dup_threshold=0.80, seed=123)
    partitions = (splits.train, splits.validation, splits.test)
    containing = [
        idx
        for idx, part in enumerate(partitions)
        if any(r.product_id in {"DUP-A", "DUP-B"} for r in part)
    ]
    assert len(containing) == 1


def test_split_rejects_bad_ratios() -> None:
    """Verify invalid split ratios raise ValueError."""
    with pytest.raises(ValueError, match="sum to 1.0"):
        grouped_stratified_split([], train_ratio=0.7, val_ratio=0.1, test_ratio=0.1)
