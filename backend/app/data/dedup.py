"""Exact and near-duplicate detection helpers for RevuLens datasets."""

from backend.app.data.schema import DatasetRecord
from backend.app.ml.preprocess import clean_text


def normalize_for_dedup(text: str) -> str:
    """Normalize text for duplicate comparison using the standard preprocessing pipeline."""
    return clean_text(text)


def deduplicate_exact(
    records: list[DatasetRecord],
) -> tuple[list[DatasetRecord], list[DatasetRecord]]:
    """Keep the first occurrence of each normalized text and return (kept, duplicates)."""
    seen: set[str] = set()
    kept: list[DatasetRecord] = []
    duplicates: list[DatasetRecord] = []

    for rec in records:
        norm = normalize_for_dedup(rec.text)
        if norm in seen:
            duplicates.append(rec)
        else:
            seen.add(norm)
            kept.append(rec)
    return kept, duplicates


def token_jaccard_similarity(text_a: str, text_b: str) -> float:
    """Compute token-level Jaccard similarity between two texts."""
    tokens_a = set(normalize_for_dedup(text_a).split())
    tokens_b = set(normalize_for_dedup(text_b).split())
    if not tokens_a and not tokens_b:
        return 1.0
    if not tokens_a or not tokens_b:
        return 0.0
    intersection = len(tokens_a & tokens_b)
    union = len(tokens_a | tokens_b)
    return intersection / union


def find_near_duplicate_clusters(texts: list[str], threshold: float = 0.85) -> list[int]:
    """Assign a cluster ID to each text so near-duplicates share the same cluster ID."""
    if not (0.0 < threshold <= 1.0):
        raise ValueError("threshold must be in (0.0, 1.0].")

    n = len(texts)
    if n == 0:
        return []

    token_sets = [set(normalize_for_dedup(t).split()) for t in texts]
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

    for i in range(n):
        set_i = token_sets[i]
        for j in range(i + 1, n):
            set_j = token_sets[j]
            if not set_i and not set_j:
                _union(i, j)
                continue
            if not set_i or not set_j:
                continue
            inter = len(set_i & set_j)
            union = len(set_i | set_j)
            if (inter / union) >= threshold:
                _union(i, j)

    roots = [_find(i) for i in range(n)]
    remap: dict[int, int] = {}
    clusters: list[int] = []
    for root in roots:
        if root not in remap:
            remap[root] = len(remap)
        clusters.append(remap[root])
    return clusters


def deduplicate_near(
    records: list[DatasetRecord],
    threshold: float = 0.85,
) -> tuple[list[DatasetRecord], list[DatasetRecord]]:
    """Keep the first record per near-duplicate cluster and return (kept, duplicates)."""
    clusters = find_near_duplicate_clusters([r.text for r in records], threshold=threshold)
    seen_clusters: set[int] = set()
    kept: list[DatasetRecord] = []
    duplicates: list[DatasetRecord] = []

    for rec, cluster_id in zip(records, clusters, strict=True):
        if cluster_id in seen_clusters:
            duplicates.append(rec)
        else:
            seen_clusters.add(cluster_id)
            kept.append(rec)
    return kept, duplicates
