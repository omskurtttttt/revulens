"""Grouped, stratified 80:10:10 dataset splitter preventing product and duplicate leakage."""

import math
import random
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path

from backend.app.data.dedup import deduplicate_exact, find_near_duplicate_clusters
from backend.app.data.loaders import write_merged_csv
from backend.app.data.schema import DatasetRecord


@dataclass(frozen=True)
class DatasetSplits:
    """Train, validation, and test partitions produced by grouped_stratified_split."""

    train: list[DatasetRecord]
    validation: list[DatasetRecord]
    test: list[DatasetRecord]


def build_group_keys(
    records: list[DatasetRecord],
    *,
    near_dup_threshold: float = 0.85,
) -> list[str]:
    """Assign each record a unified group key linking shared product_ids and near-duplicates."""
    n = len(records)
    if n == 0:
        return []

    parent = list(range(n))

    def _find(idx: int) -> int:
        while parent[idx] != idx:
            parent[idx] = parent[parent[idx]]
            idx = parent[idx]
        return idx

    def _union(a: int, b: int) -> None:
        ra, rb = _find(a), _find(b)
        if ra != rb:
            if ra < rb:
                parent[rb] = ra
            else:
                parent[ra] = rb

    first_by_product: dict[str, int] = {}
    for idx, rec in enumerate(records):
        pid = rec.product_id
        if pid in first_by_product:
            _union(first_by_product[pid], idx)
        else:
            first_by_product[pid] = idx

    clusters = find_near_duplicate_clusters(
        [rec.text for rec in records],
        threshold=near_dup_threshold,
    )
    first_by_cluster: dict[int, int] = {}
    for idx, cid in enumerate(clusters):
        if cid in first_by_cluster:
            _union(first_by_cluster[cid], idx)
        else:
            first_by_cluster[cid] = idx

    roots = [_find(i) for i in range(n)]
    return [f"grp-{root:06d}" for root in roots]


def _group_stratum_key(
    group_records: list[DatasetRecord],
    *,
    stratify_by_language: bool,
) -> tuple[str, ...]:
    """Compute a stratification key for a group of records."""
    labels = sorted({rec.label for rec in group_records})
    label_key = ",".join(str(lbl) for lbl in labels)
    if not stratify_by_language:
        return (label_key,)
    lang_counts = Counter(rec.language for rec in group_records)
    dominant_lang = lang_counts.most_common(1)[0][0]
    return (dominant_lang, label_key)


def grouped_stratified_split(
    records: list[DatasetRecord],
    *,
    train_ratio: float = 0.80,
    val_ratio: float = 0.10,
    test_ratio: float = 0.10,
    stratify_by_language: bool = True,
    near_dup_threshold: float = 0.85,
    deduplicate: bool = True,
    seed: int = 42,
) -> DatasetSplits:
    """Split records into train/validation/test with group isolation and stratification."""
    total_ratio = train_ratio + val_ratio + test_ratio
    if not math.isclose(total_ratio, 1.0, abs_tol=1e-6):
        raise ValueError(f"Split ratios must sum to 1.0, got {total_ratio}.")
    if train_ratio <= 0 or val_ratio <= 0 or test_ratio <= 0:
        raise ValueError("All split ratios must be positive.")

    working = deduplicate_exact(records)[0] if deduplicate else list(records)
    if not working:
        return DatasetSplits(train=[], validation=[], test=[])

    group_keys = build_group_keys(working, near_dup_threshold=near_dup_threshold)
    grouped: dict[str, list[DatasetRecord]] = defaultdict(list)
    for key, rec in zip(group_keys, working, strict=True):
        grouped[key].append(rec)

    strata: dict[tuple[str, ...], list[list[DatasetRecord]]] = defaultdict(list)
    for group_records in grouped.values():
        skey = _group_stratum_key(group_records, stratify_by_language=stratify_by_language)
        strata[skey].append(group_records)

    rng = random.Random(seed)
    train_rows: list[DatasetRecord] = []
    val_rows: list[DatasetRecord] = []
    test_rows: list[DatasetRecord] = []

    for skey in sorted(strata.keys()):
        groups = strata[skey]
        rng.shuffle(groups)
        n_groups = len(groups)

        n_test = max(1, round(n_groups * test_ratio)) if n_groups >= 3 else 0
        n_val = max(1, round(n_groups * val_ratio)) if n_groups >= 2 else 0
        if n_val + n_test >= n_groups:
            n_val = max(0, n_groups - 1 - n_test)

        test_slice = groups[:n_test]
        val_slice = groups[n_test : n_test + n_val]
        train_slice = groups[n_test + n_val :]

        for g in train_slice:
            train_rows.extend(g)
        for g in val_slice:
            val_rows.extend(g)
        for g in test_slice:
            test_rows.extend(g)

    rng.shuffle(train_rows)
    rng.shuffle(val_rows)
    rng.shuffle(test_rows)
    return DatasetSplits(train=train_rows, validation=val_rows, test=test_rows)


def check_product_id_leakage(splits: DatasetSplits) -> dict[str, set[str]]:
    """Return any product_id values shared between split partitions."""
    train_ids = {r.product_id for r in splits.train}
    val_ids = {r.product_id for r in splits.validation}
    test_ids = {r.product_id for r in splits.test}
    return {
        "train_validation": train_ids & val_ids,
        "train_test": train_ids & test_ids,
        "validation_test": val_ids & test_ids,
    }


def write_splits_csv(
    splits: DatasetSplits,
    output_dir: Path,
) -> tuple[Path, Path, Path]:
    """Write train.csv, validation.csv, and test.csv into output_dir."""
    train_path = write_merged_csv(splits.train, output_dir / "train.csv")
    val_path = write_merged_csv(splits.validation, output_dir / "validation.csv")
    test_path = write_merged_csv(splits.test, output_dir / "test.csv")
    return train_path, val_path, test_path
