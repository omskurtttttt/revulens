"""Latency benchmarking helpers reporting median and p95 response times."""

import time
from collections.abc import Callable
from dataclasses import asdict, dataclass
from typing import Any

import numpy as np


@dataclass(frozen=True)
class LatencySummary:
    """Summary statistics for repeated timed calls (in seconds)."""

    n_runs: int
    median_seconds: float
    p95_seconds: float
    mean_seconds: float
    min_seconds: float
    max_seconds: float

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serializable dictionary representation."""
        return asdict(self)


def summarize_durations(durations_seconds: list[float]) -> LatencySummary:
    """Compute median, p95, mean, min, and max from measured durations in seconds."""
    if not durations_seconds:
        raise ValueError("durations_seconds must not be empty.")
    arr = np.asarray(durations_seconds, dtype=np.float64)
    if np.any(arr < 0.0):
        raise ValueError("durations_seconds must contain only non-negative values.")

    return LatencySummary(
        n_runs=int(len(arr)),
        median_seconds=round(float(np.median(arr)), 6),
        p95_seconds=round(float(np.percentile(arr, 95)), 6),
        mean_seconds=round(float(np.mean(arr)), 6),
        min_seconds=round(float(np.min(arr)), 6),
        max_seconds=round(float(np.max(arr)), 6),
    )


def benchmark_callable(
    fn: Callable[[], Any],
    *,
    repeats: int = 20,
    warmup: int = 2,
) -> LatencySummary:
    """Time repeated invocations of a zero-argument callable."""
    if repeats <= 0:
        raise ValueError("repeats must be positive.")
    if warmup < 0:
        raise ValueError("warmup must be non-negative.")

    for _ in range(warmup):
        fn()

    durations: list[float] = []
    for _ in range(repeats):
        start = time.perf_counter()
        fn()
        durations.append(time.perf_counter() - start)

    return summarize_durations(durations)
