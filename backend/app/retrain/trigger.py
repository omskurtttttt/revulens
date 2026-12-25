"""Retraining trigger rules based on accumulated eligible data and monitoring health."""

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from backend.app.retrain.gate import DEFAULT_ACCEPTANCE_PATH, evaluate_gate


@dataclass(frozen=True)
class TriggerDecision:
    """Result of evaluating whether an automated retraining run should start."""

    should_retrain: bool
    reasons: list[str] = field(default_factory=list)
    eligible_count: int = 0
    monitoring_passed: bool | None = None


def should_trigger_retrain(
    eligible_count: int,
    *,
    min_eligible: int,
    monitoring_metrics: dict[str, Any] | None = None,
    acceptance_config_path: Path = DEFAULT_ACCEPTANCE_PATH,
) -> TriggerDecision:
    """Trigger retraining if eligible data hits min_eligible or monitoring drops below Table 3."""
    if min_eligible <= 0:
        raise ValueError("min_eligible must be positive.")

    reasons: list[str] = []
    monitoring_passed: bool | None = None

    if eligible_count >= min_eligible:
        reasons.append(f"eligible_count_reached:{eligible_count}>={min_eligible}")

    if monitoring_metrics is not None:
        gate = evaluate_gate(
            monitoring_metrics,
            acceptance_config_path=acceptance_config_path,
        )
        monitoring_passed = gate.passed
        if not gate.passed:
            reasons.append("monitoring_below_acceptance")

    return TriggerDecision(
        should_retrain=len(reasons) > 0,
        reasons=reasons,
        eligible_count=eligible_count,
        monitoring_passed=monitoring_passed,
    )
