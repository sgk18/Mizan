"""Deterministic metric calculations (cost per outcome, pooled rates, intervals, net value)."""

from __future__ import annotations

import math
import re
from typing import Optional

from mizan.schemas import (
    ConstraintSpec,
    DecisionMetricEntry,
    OptionStats,
    PrimaryMetricOutput,
    Request,
    ScopeRef,
    SecondaryMetricOutput,
    Snapshot,
)

_CONTRIBUTION_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(
        r"(?:contribution(?:\s+is)?\s*)?\$([\d,]+(?:\.\d+)?)\s+per\s+(?:qualifying\s+)?"
        r"(?:order|unit|outcome|conversion|booking|claim|download|install|purchase|sale)\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"(?:contribution(?:\s+is)?\s*)?\$([\d,]+(?:\.\d+)?)\s+per\s+qualifying\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\bcontribution(?:\s+is)?\s*\$([\d,]+(?:\.\d+)?)",
        re.IGNORECASE,
    ),
)


def compute_cost_per_outcome(spend_usd: float, outcomes: Optional[int]) -> Optional[float]:
    """Return cost per outcome rounded to 2 decimals when outcomes > 0, else None."""
    if outcomes is None or outcomes <= 0:
        return None
    return round(float(spend_usd) / float(outcomes), 2)


def evaluate_secondary_limit(
    numerator: Optional[int],
    denominator: Optional[int],
    operator: str,
    limit_pct: float,
    status: str,
) -> tuple[Optional[float], Optional[bool]]:
    """Compute pooled secondary rate (%) and whether it satisfies the operator and limit."""
    if status != "confirmed" or numerator is None or denominator is None or denominator <= 0:
        return None, None

    value_pct = round(100.0 * float(numerator) / float(denominator), 2)
    if operator == "<=":
        meets = value_pct <= limit_pct
    elif operator == "<":
        meets = value_pct < limit_pct
    elif operator == ">=":
        meets = value_pct >= limit_pct
    elif operator == ">":
        meets = value_pct > limit_pct
    else:
        raise ValueError(f"Unsupported secondary operator: {operator!r}")
    return value_pct, meets


def wilson_interval(
    numerator: Optional[int],
    denominator: Optional[int],
    z: float = 1.96,
) -> Optional[tuple[float, float]]:
    """Return 95% Wilson score confidence interval (in percent) for numerator / denominator."""
    if numerator is None or denominator is None or denominator <= 0:
        return None
    if numerator < 0 or numerator > denominator:
        return None

    n = float(denominator)
    p = float(numerator) / n
    z2 = z * z
    denom = 1.0 + z2 / n
    center = (p + z2 / (2.0 * n)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + z2 / (4.0 * n)) / n)) / denom
    low_pct = round(max(0.0, (center - half) * 100.0), 2)
    high_pct = round(min(100.0, (center + half) * 100.0), 2)
    return low_pct, high_pct


def compute_net_value(
    spend_usd: float,
    outcomes: Optional[int],
    outcome_value_usd: Optional[float],
    incentive_cost_usd: Optional[float] = None,
) -> Optional[float]:
    """Return total historical net value in USD: outcomes * (outcome_value - incentive) - spend."""
    if outcomes is None or outcome_value_usd is None:
        return None
    unit_net = float(outcome_value_usd) - float(incentive_cost_usd or 0.0)
    return round(float(outcomes) * unit_net - float(spend_usd), 2)


def compute_net_value_per_outcome(
    spend_usd: float,
    outcomes: Optional[int],
    outcome_value_usd: Optional[float],
    incentive_cost_usd: Optional[float] = None,
) -> Optional[float]:
    """Return net value per qualifying outcome in USD when outcomes > 0 and value is known."""
    nv = compute_net_value(spend_usd, outcomes, outcome_value_usd, incentive_cost_usd)
    if nv is None or outcomes is None or outcomes <= 0:
        return None
    return round(nv / float(outcomes), 2)


def extract_contribution_from_limit_reason(limit_reason: Optional[str]) -> Optional[float]:
    """Extract signed per-outcome USD contribution from OptionCaps.limit_reason."""
    if not limit_reason:
        return None
    for pat in _CONTRIBUTION_PATTERNS:
        match = pat.search(limit_reason)
        if match:
            try:
                return float(match.group(1).replace(",", ""))
            except ValueError:
                continue
    return None


def resolve_outcome_value_usd(
    opt: OptionStats,
    request: Request,
    spec: ConstraintSpec | None = None,
) -> Optional[float]:
    """Resolve outcome_value_usd via spec.ad_outcome_values, request.outcome_value_usd, or limit_reason."""
    if spec is not None and spec.ad_outcome_values:
        pair_key = f"{opt.ad_id}:{opt.scope_id}"
        if pair_key in spec.ad_outcome_values:
            return float(spec.ad_outcome_values[pair_key])
        if opt.ad_id in spec.ad_outcome_values:
            return float(spec.ad_outcome_values[opt.ad_id])

    if request.outcome_value_usd is not None:
        return float(request.outcome_value_usd)

    return extract_contribution_from_limit_reason(opt.caps.limit_reason)


def option_to_decision_metric(
    opt: OptionStats,
    request: Request,
    spec: ConstraintSpec | None = None,
) -> DecisionMetricEntry:
    """Convert an OptionStats record into a validated DecisionMetricEntry for output.csv."""
    objective = request.objective
    out_status = opt.outcome.status
    out_val = opt.outcome.value if out_status == "confirmed" else None

    if objective == "cost_per_outcome":
        unit = "USD"
        if out_status != "confirmed" or out_val is None:
            p_status = out_status
            p_val: Optional[float] = None
        elif out_val <= 0:
            p_status = "unavailable"
            p_val = None
        else:
            p_status = "confirmed"
            p_val = compute_cost_per_outcome(opt.spend_usd, out_val)
    elif objective == "max_confirmed_outcomes":
        unit = "count"
        if out_status != "confirmed" or out_val is None:
            p_status = out_status
            p_val = None
        else:
            p_status = "confirmed"
            p_val = float(out_val)
    elif objective == "net_value":
        unit = "USD"
        ov = resolve_outcome_value_usd(opt, request, spec)
        if out_status != "confirmed" or out_val is None:
            p_status = out_status
            p_val = None
        elif ov is None:
            p_status = "unavailable"
            p_val = None
        else:
            p_status = "confirmed"
            p_val = compute_net_value(opt.spend_usd, out_val, ov, request.incentive_cost_usd)
    else:
        raise ValueError(f"Unsupported objective: {objective!r}")

    sec = opt.secondary
    if sec.status == "confirmed":
        if sec.numerator is not None and sec.denominator is not None and sec.denominator > 0:
            sec_val, sec_meets = evaluate_secondary_limit(
                sec.numerator,
                sec.denominator,
                sec.operator,
                sec.limit_pct,
                sec.status,
            )
        else:
            sec_val = sec.value_pct
            sec_meets = sec.meets_limit
    else:
        sec_val = None
        sec_meets = None

    return DecisionMetricEntry(
        ad_variant_id=opt.ad_id,
        scope=ScopeRef(scope_id=opt.scope_id),
        spend_usd=round(float(opt.spend_usd), 2),
        qualifying_outcomes=out_val,
        primary=PrimaryMetricOutput(
            name=objective,
            value=p_val,
            unit=unit,
            status=p_status,
        ),
        secondary=SecondaryMetricOutput(
            name=sec.metric,
            value=sec_val,
            unit="percent",
            status=sec.status,
            operator=sec.operator,
            limit=sec.limit_pct,
            meets_limit=sec_meets,
            numerator=sec.numerator,
            denominator=sec.denominator,
        ),
    )


def build_decision_metrics(
    snapshot: Snapshot,
    spec: ConstraintSpec | None = None,
) -> list[DecisionMetricEntry]:
    """Build sorted DecisionMetricEntry objects for all eligible campaign options in snapshot."""
    eligible_opts = sorted(
        (opt for opt in snapshot.options if opt.ad_source == "campaign" and opt.eligible is True),
        key=lambda o: (o.ad_id, o.scope_id),
    )
    return [option_to_decision_metric(opt, snapshot.request, spec) for opt in eligible_opts]
