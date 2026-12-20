"""Dataset loaders for the English benchmark and local Filipino-Taglish CSV files."""

import csv
import random
import re
from collections.abc import Sequence
from pathlib import Path
from typing import Literal

from backend.app.data.schema import (
    COLLECTOR_COLUMNS,
    LABEL_COMPUTER_GENERATED,
    LABEL_GENUINE,
    MERGED_COLUMNS,
    CollectorRecord,
    DatasetRecord,
)

SALMINEN_COLUMNS: tuple[str, ...] = ("category", "rating", "label", "text_")
GENERATED_COLUMNS: tuple[str, ...] = (*COLLECTOR_COLUMNS, "batch_id")

_SALMINEN_LABEL_MAP: dict[str, Literal[0, 1]] = {
    "OR": LABEL_GENUINE,
    "CG": LABEL_COMPUTER_GENERATED,
}

_SENTENCE_END_RE = re.compile(r"[.!?](?:\s|$)")


def _require_columns(actual: Sequence[str] | None, expected: tuple[str, ...], path: Path) -> None:
    if actual is None:
        raise ValueError(f"CSV file has no header row: {path}")
    missing = [col for col in expected if col not in actual]
    if missing:
        raise ValueError(f"CSV '{path}' is missing required columns: {missing}")


def _parse_rating(raw: str) -> int:
    """Parse integer or float-formatted star rating strings (e.g. '5' or '5.0')."""
    value = int(round(float(raw.strip())))
    if not (1 <= value <= 5):
        raise ValueError(f"Rating must be between 1 and 5, got {raw!r}.")
    return value


def trim_to_complete_sentence(text: str) -> tuple[str, bool]:
    """Trim text to the last complete sentence ending in '.', '!', or '?'.

    Returns (trimmed_text, was_trimmed). If no sentence terminator exists, returns ('', True)
    so callers can reject or regenerate truncated outputs.
    """
    stripped = text.strip()
    if not stripped:
        return "", True
    if stripped[-1] in ".!?":
        return stripped, False

    matches = list(_SENTENCE_END_RE.finditer(stripped))
    if not matches:
        return "", True

    last_end = matches[-1].start() + 1
    return stripped[:last_end].strip(), True


def load_salminen_benchmark(csv_path: Path) -> list[DatasetRecord]:
    """Load Salminen et al. (2022) Amazon benchmark CSV into DatasetRecord rows.

    Maps text_ -> text, OR -> 0 (Genuine), and CG -> 1 (Computer-Generated).
    """
    if not csv_path.exists():
        raise FileNotFoundError(f"Salminen CSV not found: {csv_path}")

    records: list[DatasetRecord] = []
    with csv_path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        _require_columns(reader.fieldnames, SALMINEN_COLUMNS, csv_path)
        for idx, row in enumerate(reader, start=1):
            raw_label = row["label"].strip().upper()
            if raw_label not in _SALMINEN_LABEL_MAP:
                raise ValueError(
                    f"Unsupported Salminen label {row['label']!r} at row {idx} (expected OR or CG)."
                )
            records.append(
                DatasetRecord(
                    text=row["text_"],
                    rating=_parse_rating(row["rating"]),
                    category=row["category"],
                    platform="amazon",
                    language="en",
                    product_id=f"AMZ-{idx:06d}",
                    label=_SALMINEN_LABEL_MAP[raw_label],
                    source="benchmark",
                    batch_id=None,
                )
            )
    return records


def load_local_collected_csv(csv_path: Path) -> list[DatasetRecord]:
    """Load a researcher CSV matching the 6-column revulens-collector contract.

    Adds label=0 (Genuine by provenance) and source='collected'.
    """
    if not csv_path.exists():
        raise FileNotFoundError(f"Local collected CSV not found: {csv_path}")

    records: list[DatasetRecord] = []
    with csv_path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        _require_columns(reader.fieldnames, COLLECTOR_COLUMNS, csv_path)
        for row in reader:
            collected = CollectorRecord(
                text=row["text"],
                rating=_parse_rating(row["rating"]),
                category=row["category"],
                platform=row["platform"],
                language=row["language"],  # type: ignore[arg-type]
                product_id=row["product_id"],
            )
            records.append(
                DatasetRecord(
                    text=collected.text,
                    rating=collected.rating,
                    category=collected.category,
                    platform=collected.platform,
                    language=collected.language,
                    product_id=collected.product_id,
                    label=LABEL_GENUINE,
                    source="collected",
                    batch_id=None,
                )
            )
    return records


def load_local_generated_csv(csv_path: Path) -> list[DatasetRecord]:
    """Load LLM-generated local review rows paired by product_id and batch_id.

    Adds label=1 (Computer-Generated) and source='generated'.
    """
    if not csv_path.exists():
        raise FileNotFoundError(f"Local generated CSV not found: {csv_path}")

    records: list[DatasetRecord] = []
    with csv_path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        _require_columns(reader.fieldnames, GENERATED_COLUMNS, csv_path)
        for row in reader:
            records.append(
                DatasetRecord(
                    text=row["text"],
                    rating=_parse_rating(row["rating"]),
                    category=row["category"],
                    platform=row["platform"],
                    language=row["language"],  # type: ignore[arg-type]
                    product_id=row["product_id"],
                    label=LABEL_COMPUTER_GENERATED,
                    source="generated",
                    batch_id=row["batch_id"],
                )
            )
    return records


def merge_and_shuffle_records(
    *record_groups: list[DatasetRecord],
    seed: int = 42,
) -> list[DatasetRecord]:
    """Merge multiple record lists and shuffle deterministically before splitting."""
    merged: list[DatasetRecord] = []
    for group in record_groups:
        merged.extend(group)
    rng = random.Random(seed)
    rng.shuffle(merged)
    return merged


def write_merged_csv(records: list[DatasetRecord], output_path: Path) -> Path:
    """Write merged DatasetRecord rows using the exact 9-column MERGED_COLUMNS schema."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(MERGED_COLUMNS))
        writer.writeheader()
        for rec in records:
            row = rec.model_dump()
            if row["batch_id"] is None:
                row["batch_id"] = ""
            writer.writerow(row)
    return output_path
