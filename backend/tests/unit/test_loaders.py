"""Unit tests for English benchmark and local Filipino-Taglish dataset loaders."""

import csv
from pathlib import Path

import pytest

from backend.app.data.loaders import (
    load_local_collected_csv,
    load_local_generated_csv,
    load_salminen_benchmark,
    merge_and_shuffle_records,
    trim_to_complete_sentence,
    write_merged_csv,
)
from backend.app.data.schema import COLLECTOR_COLUMNS, MERGED_COLUMNS


def test_load_salminen_benchmark_maps_columns_and_labels(tmp_path: Path) -> None:
    """Verify text_ -> text, OR -> 0, CG -> 1, and float ratings."""
    csv_path = tmp_path / "salminen_sample.csv"
    with csv_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["category", "rating", "label", "text_"])
        writer.writeheader()
        writer.writerow(
            {
                "category": "Electronics",
                "rating": "5.0",
                "label": "OR",
                "text_": "Works well for my desk setup.",
            }
        )
        writer.writerow(
            {
                "category": "Books",
                "rating": "4.0",
                "label": "CG",
                "text_": "This book exceeded my expectations in every way.",
            }
        )

    records = load_salminen_benchmark(csv_path)
    assert len(records) == 2
    assert records[0].label == 0
    assert records[0].source == "benchmark"
    assert records[0].language == "en"
    assert records[0].rating == 5
    assert records[1].label == 1
    assert records[1].text.startswith("This book exceeded")


def test_load_local_collected_csv_with_utf8_bom(tmp_path: Path) -> None:
    """Verify Excel-exported UTF-8 BOM 6-column collector CSV loads cleanly."""
    csv_path = tmp_path / "RB-reviews.csv"
    with csv_path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(COLLECTOR_COLUMNS))
        writer.writeheader()
        writer.writerow(
            {
                "text": "Maayos naman ang item at mabilis dumating.",
                "rating": "5",
                "category": "Gadgets",
                "platform": "Shopee",
                "language": "Filipino",
                "product_id": "RB-P001",
            }
        )

    records = load_local_collected_csv(csv_path)
    assert len(records) == 1
    assert records[0].label == 0
    assert records[0].source == "collected"
    assert records[0].platform == "shopee"
    assert records[0].batch_id is None


def test_load_local_generated_and_merge_shuffle(tmp_path: Path) -> None:
    """Verify generated rows carry label=1, source=generated, batch_id, and shuffle."""
    collected_path = tmp_path / "collected.csv"
    generated_path = tmp_path / "generated.csv"

    with collected_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(COLLECTOR_COLUMNS))
        writer.writeheader()
        for idx in range(3):
            writer.writerow(
                {
                    "text": f"Maayos naman ang order number {idx}.",
                    "rating": "5",
                    "category": "Home",
                    "platform": "lazada",
                    "language": "Taglish",
                    "product_id": f"RB-P00{idx + 1}",
                }
            )

    with generated_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=[*COLLECTOR_COLUMNS, "batch_id"])
        writer.writeheader()
        for idx in range(3):
            writer.writerow(
                {
                    "text": f"Exceptional quality for home item {idx}.",
                    "rating": "5",
                    "category": "Home",
                    "platform": "lazada",
                    "language": "Taglish",
                    "product_id": f"RB-P00{idx + 1}",
                    "batch_id": "batch-001",
                }
            )

    collected = load_local_collected_csv(collected_path)
    generated = load_local_generated_csv(generated_path)
    assert all(r.label == 1 and r.source == "generated" for r in generated)

    merged1 = merge_and_shuffle_records(collected, generated, seed=42)
    merged2 = merge_and_shuffle_records(collected, generated, seed=42)
    assert merged1 == merged2
    assert len(merged1) == 6

    out_csv = tmp_path / "merged.csv"
    write_merged_csv(merged1, out_csv)
    with out_csv.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        assert tuple(reader.fieldnames or ()) == MERGED_COLUMNS
        assert len(list(reader)) == 6


def test_load_local_csv_rejects_missing_column(tmp_path: Path) -> None:
    """Verify loader rejects CSVs missing required contract columns."""
    bad_path = tmp_path / "bad.csv"
    bad_path.write_text("text,rating\nhello,5\n", encoding="utf-8")
    with pytest.raises(ValueError, match="missing required columns"):
        load_local_collected_csv(bad_path)


def test_trim_to_complete_sentence() -> None:
    """Verify complete-sentence trimming avoids mid-sentence CG artifacts."""
    assert trim_to_complete_sentence("Complete sentence.") == ("Complete sentence.", False)
    assert trim_to_complete_sentence("First sentence. And have not been") == (
        "First sentence.",
        True,
    )
    assert trim_to_complete_sentence("No terminator here at all") == ("", True)
