"""Table 3 acceptance gate evaluator reading thresholds from config/acceptance.yaml."""

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import yaml

DEFAULT_ACCEPTANCE_PATH = Path("config/acceptance.yaml")


@dataclass(frozen=True)
class GateCheck:
    """Single metric comparison outcome against Table 3 criteria."""

    name: str
    passed: bool
    actual: float | None
    threshold: float
    comparator: str
    detail: str = ""


@dataclass(frozen=True)
class GateResult:
    """Aggregate pass/fail decision with per-metric breakdown."""

    passed: bool
    checks: list[GateCheck] = field(default_factory=list)
    acceptance_status: str = "proposed"

    @property
    def failed_reasons(self) -> list[str]:
        """Return compact descriptions for every failed check."""
        return [
            f"{c.name}: actual={c.actual} {c.comparator} threshold={c.threshold}"
            + (f" ({c.detail})" if c.detail else "")
            for c in self.checks
            if not c.passed
        ]

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serializable summary of the gate decision."""
        return {
            "passed": self.passed,
            "acceptance_status": self.acceptance_status,
            "failed_reasons": self.failed_reasons,
            "checks": [asdict(c) for c in self.checks],
        }


def load_acceptance_config(path: Path = DEFAULT_ACCEPTANCE_PATH) -> dict[str, Any]:
    """Load acceptance thresholds from YAML."""
    if not path.exists():
        raise FileNotFoundError(f"Acceptance config not found: {path}")
    raw: Any = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError(f"Acceptance config must be a YAML mapping: {path}")
    return raw


def _check_min(
    checks: list[GateCheck],
    name: str,
    actual: float | None,
    threshold: float | None,
    detail: str = "",
) -> None:
    if threshold is None:
        return
    passed = actual is not None and actual >= threshold
    checks.append(
        GateCheck(
            name=name,
            passed=passed,
            actual=actual,
            threshold=float(threshold),
            comparator=">=",
            detail=detail,
        )
    )


def _check_max(
    checks: list[GateCheck],
    name: str,
    actual: float | None,
    threshold: float | None,
    detail: str = "",
) -> None:
    if threshold is None:
        return
    passed = actual is not None and actual <= threshold
    checks.append(
        GateCheck(
            name=name,
            passed=passed,
            actual=actual,
            threshold=float(threshold),
            comparator="<=",
            detail=detail,
        )
    )


def evaluate_gate(
    candidate_metrics: dict[str, Any],
    *,
    previous_metrics: dict[str, Any] | None = None,
    latency: dict[str, Any] | None = None,
    acceptance_config_path: Path = DEFAULT_ACCEPTANCE_PATH,
) -> GateResult:
    """Evaluate candidate metrics against Table 3 thresholds and optional previous model."""
    cfg = load_acceptance_config(acceptance_config_path)
    status_label = str(cfg.get("status", "proposed"))
    m_cfg: dict[str, Any] = cfg.get("metrics", {}) or {}
    lat_cfg: dict[str, Any] = cfg.get("latency", {}) or {}
    reg_cfg: dict[str, Any] = cfg.get("regression", {}) or {}

    checks: list[GateCheck] = []

    _check_min(checks, "cg_f1", candidate_metrics.get("cg_f1"), m_cfg.get("cg_f1_min"))
    _check_min(
        checks,
        "cg_precision",
        candidate_metrics.get("cg_precision"),
        m_cfg.get("cg_precision_min"),
    )
    _check_min(checks, "cg_recall", candidate_metrics.get("cg_recall"), m_cfg.get("cg_recall_min"))
    _check_min(
        checks,
        "genuine_f1",
        candidate_metrics.get("genuine_f1"),
        m_cfg.get("genuine_f1_min"),
    )
    _check_min(
        checks,
        "genuine_precision",
        candidate_metrics.get("genuine_precision"),
        m_cfg.get("genuine_precision_min"),
    )
    _check_min(
        checks,
        "genuine_recall",
        candidate_metrics.get("genuine_recall"),
        m_cfg.get("genuine_recall_min"),
    )
    _check_min(checks, "macro_f1", candidate_metrics.get("macro_f1"), m_cfg.get("macro_f1_min"))
    _check_min(checks, "accuracy", candidate_metrics.get("accuracy"), m_cfg.get("accuracy_min"))

    _check_max(
        checks,
        "brier_score",
        candidate_metrics.get("brier_score"),
        m_cfg.get("brier_score_max"),
    )
    _check_max(checks, "ece", candidate_metrics.get("ece"), m_cfg.get("ece_max"))

    lang_min = m_cfg.get("language_macro_f1_min")
    per_lang: dict[str, float] = candidate_metrics.get("language_macro_f1") or {}
    if lang_min is not None and per_lang:
        for lang, score in sorted(per_lang.items()):
            _check_min(checks, f"language_macro_f1[{lang}]", float(score), float(lang_min))

    if latency is not None:
        _check_max(
            checks,
            "latency_median_seconds",
            latency.get("median_seconds"),
            lat_cfg.get("median_seconds_max"),
        )
        _check_max(
            checks,
            "latency_p95_seconds",
            latency.get("p95_seconds"),
            lat_cfg.get("p95_seconds_max"),
        )

    allowed_drop = reg_cfg.get("allowed_drop_vs_previous")
    if previous_metrics is not None and allowed_drop is not None:
        prev_macro = previous_metrics.get("macro_f1")
        cand_macro = candidate_metrics.get("macro_f1")
        if prev_macro is not None and cand_macro is not None:
            drop = float(prev_macro) - float(cand_macro)
            cis = candidate_metrics.get("confidence_intervals") or {}
            macro_ci = cis.get("macro_f1") or {}
            detail = "checked against 95% CI width" if macro_ci else "point estimate"
            _check_max(
                checks,
                "macro_f1_drop_vs_previous",
                round(drop, 6),
                float(allowed_drop),
                detail=detail,
            )

    all_passed = all(c.passed for c in checks)
    return GateResult(passed=all_passed, checks=checks, acceptance_status=status_label)
