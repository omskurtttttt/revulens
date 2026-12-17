"""Unit tests for the synthetic dataset fixture generator."""

import csv
from pathlib import Path

from backend.app.data.schema import MERGED_COLUMNS, DatasetRecord
from backend.scripts.make_fixture import build_synthetic_records, main


def test_build_synthetic_records_is_deterministic_and_balanced() -> None:
    """Verify synthetic records are deterministic and cover all languages and classes."""
    r1 = build_synthetic_records(local_pairs_per_language=10, english_per_class=5, seed=42)
    r2 = build_synthetic_records(local_pairs_per_language=10, english_per_class=5, seed=42)
    assert r1 == r2
    assert len(r1) == 50

    languages = {r.language for r in r1}
    labels = {r.label for r in r1}
    sources = {r.source for r in r1}
    assert languages == {"Filipino", "Taglish", "en"}
    assert labels == {0, 1}
    assert sources == {"collected", "generated", "benchmark"}


def test_make_fixture_cli_writes_valid_merged_csv(tmp_path: Path) -> None:
    """Verify CLI writes a 9-column CSV whose rows all validate as DatasetRecord."""
    out_csv = tmp_path / "synthetic.csv"
    exit_code = main(
        [
            "--output",
            str(out_csv),
            "--local-pairs",
            "6",
            "--english-per-class",
            "4",
            "--seed",
            "7",
        ]
    )
    assert exit_code == 0
    assert out_csv.exists()

    with out_csv.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        assert tuple(reader.fieldnames or ()) == MERGED_COLUMNS
        rows = list(reader)

    assert len(rows) == 32
    for row in rows:
        record = DatasetRecord(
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
        assert record.text
