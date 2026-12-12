"""Deterministic metric calculations (cost per outcome, pooled rates, intervals, net value)."""

from __future__ import annotations

from typing import Optional

from mizan.schemas import OptionStats


def compute_cost_per_outcome(spend_usd: float, outcomes: Optional[int]) -> Optional[float]:
    raise NotImplementedError("Team 2 implements mizan/metrics.py")


def evaluate_secondary_limit(
    numerator: Optional[int],
    denominator: Optional[int],
    operator: str,
    limit_pct: float,
    status: str,
) -> tuple[Optional[float], Optional[bool]]:
    raise NotImplementedError("Team 2 implements mizan/metrics.py")


def option_to_decision_metric(opt: OptionStats, objective: str, outcome_value_usd: Optional[float] = None, incentive_cost_usd: Optional[float] = None) -> dict:
    raise NotImplementedError("Team 2 implements mizan/metrics.py")
