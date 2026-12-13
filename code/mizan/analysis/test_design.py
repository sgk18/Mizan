"""Deterministic A/B test power, delivery volume, reporting lag, and cost/deadline analysis."""

from __future__ import annotations

import math
import re
from datetime import date, timedelta
from pathlib import Path
from typing import Literal, Optional

from pydantic import BaseModel, ConfigDict
from scipy.stats import norm

from mizan import validators
from mizan.data import db
from mizan.schemas import (
    ComparisonEntry,
    ConstraintSpec,
    OptionStats,
    Snapshot,
    SolverResult,
)

DEFAULT_ALPHA = 0.05
DEFAULT_POWER = 0.80
DEFAULT_MDE_REL_LIFT = 0.20

Z_ALPHA_05_TWO_SIDED = 1.959964
Z_POWER_80 = 0.841621

_VIDEO_EVENT_KEYWORDS: tuple[str, ...] = ("video", "watch", "view", "play")
_POWER_DESIGN_MARKER = "Power design ("
_POWER_DESIGN_NUMS_RE = re.compile(
    r"Power design \([^)]+\): (\d+) [a-z_]+/arm \(~(\d+) impressions/arm, (\d+)d delivery \+ (\d+)d reporting lag = (\d+)d total\)\."
)


class TestDesign(BaseModel):
    """Deterministic sample-size, delivery-volume, lag, and feasibility specification for a proposed test."""

    __test__ = False
    model_config = ConfigDict(extra="forbid")

    rate_denominator: Literal["clicks", "interactions", "video_starts", "impressions"]
    rate_unit: str
    baseline_numerator: int
    baseline_denominator: int
    baseline_rate: float
    alpha: float
    power: float
    mde_rel_lift: float
    num_arms: int
    sample_size_per_arm: Optional[int] = None
    total_sample_size: Optional[int] = None
    required_clicks_per_arm: Optional[int] = None
    required_impressions_per_arm: Optional[int] = None
    total_required_clicks: Optional[int] = None
    total_required_impressions: Optional[int] = None
    active_days_observed: int
    daily_impressions: float
    daily_clicks: float
    daily_spend_usd: float
    daily_sample_volume: float
    powered_delivery_days: Optional[int] = None
    delivery_days: Optional[int] = None
    observed_reporting_lag_days: int
    reporting_lag_source: Literal["unsettled_reports", "secondary_window_days", "none"]
    reporting_lag_days: int
    total_days: Optional[int] = None
    estimated_cost_usd: Optional[float] = None
    available_for_test_usd: Optional[float] = None
    fits_budget: Optional[bool] = None
    fits_deadline: Optional[bool] = None


def _clean_number(val: float) -> int | float:
    rounded = round(float(val), 2)
    if abs(rounded - round(rounded)) < 1e-9:
        return int(round(rounded))
    return rounded


def _z_scores(alpha: float, power: float) -> tuple[float, float]:
    if abs(alpha - DEFAULT_ALPHA) < 1e-12 and abs(power - DEFAULT_POWER) < 1e-12:
        return Z_ALPHA_05_TWO_SIDED, Z_POWER_80
    return float(norm.ppf(1.0 - alpha / 2.0)), float(norm.ppf(power))


def compute_two_proportion_sample_size(
    baseline_rate: float,
    *,
    mde_rel_lift: float = DEFAULT_MDE_REL_LIFT,
    alpha: float = DEFAULT_ALPHA,
    power: float = DEFAULT_POWER,
) -> Optional[int]:
    """Compute per-arm sample size for a two-sided two-proportion z-test."""
    if not (0.0 < baseline_rate < 1.0):
        return None
    if mde_rel_lift <= 0.0 or not (0.0 < alpha < 1.0) or not (0.0 < power < 1.0):
        return None

    p1 = float(baseline_rate)
    p2 = p1 * (1.0 + float(mde_rel_lift))
    if p2 >= 1.0:
        p2 = min(0.999, p2)
        if p2 <= p1:
            return None

    p_bar = 0.5 * (p1 + p2)
    z_alpha, z_beta = _z_scores(alpha, power)
    numerator = (
        z_alpha * math.sqrt(2.0 * p_bar * (1.0 - p_bar))
        + z_beta * math.sqrt(p1 * (1.0 - p1) + p2 * (1.0 - p2))
    ) ** 2
    denom = (p2 - p1) ** 2
    if denom <= 0.0:
        return None
    return int(math.ceil(numerator / denom))


def _select_reference_options(
    comp: ComparisonEntry | None,
    snapshot: Snapshot,
    solver_result: SolverResult,
) -> list[OptionStats]:
    eligible_campaign = [
        o for o in snapshot.options if o.ad_source == "campaign" and o.eligible is True
    ]
    confirmed = [
        o
        for o in eligible_campaign
        if o.outcome.status == "confirmed" and o.outcome.value is not None and o.outcome.value > 0
    ]

    if comp is not None and comp.arms:
        arms_text = " ".join(comp.arms)
        matched = [
            o
            for o in confirmed
            if re.search(rf"\b{re.escape(o.ad_id)}\b", arms_text)
        ]
        if matched:
            return matched

    funded_keys = {
        (a.ad_variant_id, a.scope.scope_id)
        for a in solver_result.allocations
        if a.allocation_usd > 0
    }
    if funded_keys:
        funded_opts = [o for o in confirmed if (o.ad_id, o.scope_id) in funded_keys]
        if funded_opts:
            return funded_opts

    if confirmed:
        return confirmed
    if eligible_campaign:
        return eligible_campaign
    return list(snapshot.options)


def _choose_funnel_denominator(
    ref_opts: list[OptionStats],
    snapshot: Snapshot,
) -> tuple[Literal["clicks", "interactions", "video_starts", "impressions"], str, int, int, list[OptionStats]]:
    """Select funnel denominator over confirmed-outcome options only so numerator and denominator align."""
    confirmed_opts = [
        o
        for o in ref_opts
        if o.outcome.status == "confirmed" and o.outcome.value is not None
    ]
    pooled_out = sum(int(o.outcome.value) for o in confirmed_opts if o.outcome.value is not None)
    pooled_clicks = sum(int(o.clicks) for o in confirmed_opts)
    pooled_inter = sum(int(o.interactions or 0) for o in confirmed_opts)
    pooled_vstarts = sum(int(o.video_starts or 0) for o in confirmed_opts)
    pooled_imps = sum(int(o.impressions) for o in confirmed_opts)

    event_low = snapshot.request.success_event.lower()
    is_video_event = any(kw in event_low for kw in _VIDEO_EVENT_KEYWORDS)

    if is_video_event and pooled_vstarts > 0 and pooled_vstarts >= pooled_out:
        return "video_starts", "outcomes per video_start", pooled_out, pooled_vstarts, confirmed_opts
    if pooled_clicks > 0 and pooled_clicks >= pooled_out:
        return "clicks", "outcomes per click", pooled_out, pooled_clicks, confirmed_opts
    if pooled_inter > 0 and pooled_inter >= pooled_out:
        return "interactions", "outcomes per interaction", pooled_out, pooled_inter, confirmed_opts
    if pooled_vstarts > 0 and pooled_vstarts >= pooled_out:
        return "video_starts", "outcomes per video_start", pooled_out, pooled_vstarts, confirmed_opts
    return "impressions", "outcomes per impression", pooled_out, max(0, pooled_imps), confirmed_opts


def _compute_observed_reporting_lag(
    ref_opts: list[OptionStats],
    snapshot: Snapshot,
    dataset_dir: str | Path | None = None,
) -> tuple[int, Literal["unsettled_reports", "secondary_window_days", "none"]]:
    """Compute reporting lag in days from (settles_on - reported_on) at as_of, else secondary.window_days."""
    deliv_ids = sorted(
        {
            d.delivery_id
            for o in (*ref_opts, *snapshot.options)
            for d in o.deliveries
            if d.delivery_id
        }
    )
    as_of = snapshot.request.as_of.strip()
    try:
        as_of_dt: Optional[date] = date.fromisoformat(as_of)
    except ValueError:
        as_of_dt = None

    lags: list[int] = []

    if deliv_ids:
        ph = ",".join("?" * len(deliv_ids))
        params = tuple(deliv_ids) + (as_of,)
        for db_name, table in (
            ("outcome_reports.sqlite", "outcome_reports"),
            ("secondary_reports.sqlite", "secondary_reports"),
        ):
            try:
                rows = db.query_all(
                    db_name,
                    f"SELECT reported_on, settles_on FROM {table} "
                    f"WHERE delivery_id IN ({ph}) AND reported_on <= ? AND settles_on IS NOT NULL",
                    params,
                    dataset_dir=dataset_dir,
                )
            except FileNotFoundError:
                rows = []
            for row in rows:
                try:
                    rep_dt = date.fromisoformat(str(row["reported_on"]).strip())
                    set_dt = date.fromisoformat(str(row["settles_on"]).strip())
                    if (as_of_dt is None or rep_dt <= as_of_dt) and set_dt >= rep_dt:
                        lags.append((set_dt - rep_dt).days)
                except ValueError:
                    continue

    if not lags:
        for o in (*ref_opts, *snapshot.options):
            for d in o.deliveries:
                try:
                    deliv_dt = date.fromisoformat(d.delivery_date.strip())
                except ValueError:
                    continue
                if as_of_dt is not None and deliv_dt > as_of_dt:
                    continue
                for s_raw in (d.outcome_settles_on, d.secondary_settles_on):
                    if not s_raw:
                        continue
                    try:
                        set_dt = date.fromisoformat(s_raw.strip())
                        if set_dt >= deliv_dt:
                            lags.append((set_dt - deliv_dt).days)
                    except ValueError:
                        continue

    if lags:
        return max(lags), "unsettled_reports"

    wds = [o.secondary.window_days for o in ref_opts if o.secondary.window_days is not None]
    if not wds:
        wds = [o.secondary.window_days for o in snapshot.options if o.secondary.window_days is not None]
    if wds:
        return max(int(w) for w in wds), "secondary_window_days"

    return 0, "none"


def design_proposed_test(
    comp: ComparisonEntry | None,
    snapshot: Snapshot,
    solver_result: SolverResult,
    spec: ConstraintSpec | None = None,
    *,
    mde_rel_lift: float = DEFAULT_MDE_REL_LIFT,
    alpha: float = DEFAULT_ALPHA,
    power: float = DEFAULT_POWER,
    dataset_dir: str | Path | None = None,
) -> TestDesign:
    """Compute sample size, delivery volume, reporting lag, and cost/deadline feasibility for a proposed test."""
    ref_opts = _select_reference_options(comp, snapshot, solver_result)
    denom_name, rate_unit, base_num, base_den, confirmed_opts = _choose_funnel_denominator(
        ref_opts, snapshot
    )
    stored_base_rate = round(float(base_num) / float(base_den), 6) if base_den > 0 else 0.0

    tp = spec.test_pricing if spec is not None else None
    if tp is not None:
        num_arms = max(1, int(tp.num_arms))
    elif comp is not None and len(comp.arms) >= 2:
        num_arms = len(comp.arms)
    else:
        num_arms = 2

    n_per_arm = compute_two_proportion_sample_size(
        stored_base_rate,
        mde_rel_lift=mde_rel_lift,
        alpha=alpha,
        power=power,
    )
    total_sample = (n_per_arm * num_arms) if n_per_arm is not None else None

    volume_opts = confirmed_opts if confirmed_opts else ref_opts
    obs_imps = sum(int(o.impressions) for o in volume_opts)
    obs_clicks = sum(int(o.clicks) for o in volume_opts)
    obs_spend = sum(float(o.spend_usd) for o in volume_opts)

    req_imps_per_arm: Optional[int] = None
    req_clicks_per_arm: Optional[int] = None
    if n_per_arm is not None and base_den > 0 and obs_imps > 0:
        if denom_name == "impressions":
            req_imps_per_arm = n_per_arm
            req_clicks_per_arm = (
                int(math.ceil(float(n_per_arm) * (float(obs_clicks) / float(obs_imps))))
                if obs_clicks > 0
                else None
            )
        else:
            denom_per_imp = float(base_den) / float(obs_imps)
            if denom_per_imp > 0:
                req_imps_per_arm = int(math.ceil(float(n_per_arm) / denom_per_imp))
                if denom_name == "clicks":
                    req_clicks_per_arm = n_per_arm
                elif obs_clicks > 0:
                    req_clicks_per_arm = int(
                        math.ceil(float(req_imps_per_arm) * (float(obs_clicks) / float(obs_imps)))
                    )

    total_req_imps = (req_imps_per_arm * num_arms) if req_imps_per_arm is not None else None
    total_req_clicks = (req_clicks_per_arm * num_arms) if req_clicks_per_arm is not None else None

    as_of_str = snapshot.request.as_of.strip()
    distinct_dates = {
        d.delivery_date
        for o in volume_opts
        for d in o.deliveries
        if d.delivery_date and d.delivery_date.strip() <= as_of_str
    }
    active_days = max(1, len(distinct_dates))

    daily_imps = round(float(obs_imps) / float(active_days), 4)
    daily_clicks = round(float(obs_clicks) / float(active_days), 4)
    daily_spend = round(float(obs_spend) / float(active_days), 4)
    daily_sample_vol = round(float(base_den) / float(active_days), 4)

    powered_deliv_days: Optional[int] = None
    if total_sample is not None and daily_sample_vol > 0:
        powered_deliv_days = int(math.ceil(float(total_sample) / daily_sample_vol))

    effective_deliv_days = (
        int(tp.delivery_days)
        if (tp is not None and tp.delivery_days is not None)
        else powered_deliv_days
    )

    obs_lag_days, lag_source = _compute_observed_reporting_lag(
        ref_opts, snapshot, dataset_dir=dataset_dir
    )
    effective_lag_days = (
        int(tp.reporting_days)
        if (tp is not None and tp.reporting_days is not None)
        else obs_lag_days
    )
    total_days = (
        (effective_deliv_days + effective_lag_days)
        if effective_deliv_days is not None
        else None
    )

    est_cost: Optional[float] = None
    avail_for_test: Optional[float] = None
    fits_budget: Optional[bool] = None
    if tp is not None and tp.arm_cost_usd is not None:
        raw_cost = float(num_arms) * float(tp.arm_cost_usd) + float(tp.one_time_fees_usd or 0.0)
        est_cost = round(raw_cost, 2)
        total_alloc = sum(float(a.allocation_usd) for a in solver_result.allocations)
        avail_for_test = round(float(snapshot.request.budget_usd) - total_alloc, 2)
        fits_budget = est_cost <= avail_for_test + validators.BUDGET_TOLERANCE_USD

    fits_deadline: Optional[bool] = None
    if spec is not None and spec.test_deadline and total_days is not None:
        try:
            as_of_dt = date.fromisoformat(as_of_str)
            deadline_dt = date.fromisoformat(spec.test_deadline.strip())
            fits_deadline = (as_of_dt + timedelta(days=total_days)) <= deadline_dt
        except ValueError:
            fits_deadline = None

    return TestDesign(
        rate_denominator=denom_name,
        rate_unit=rate_unit,
        baseline_numerator=base_num,
        baseline_denominator=base_den,
        baseline_rate=stored_base_rate,
        alpha=alpha,
        power=power,
        mde_rel_lift=mde_rel_lift,
        num_arms=num_arms,
        sample_size_per_arm=n_per_arm,
        total_sample_size=total_sample,
        required_clicks_per_arm=req_clicks_per_arm,
        required_impressions_per_arm=req_imps_per_arm,
        total_required_clicks=total_req_clicks,
        total_required_impressions=total_req_imps,
        active_days_observed=active_days,
        daily_impressions=daily_imps,
        daily_clicks=daily_clicks,
        daily_spend_usd=daily_spend,
        daily_sample_volume=daily_sample_vol,
        powered_delivery_days=powered_deliv_days,
        delivery_days=effective_deliv_days,
        observed_reporting_lag_days=obs_lag_days,
        reporting_lag_source=lag_source,
        reporting_lag_days=effective_lag_days,
        total_days=total_days,
        estimated_cost_usd=est_cost,
        available_for_test_usd=avail_for_test,
        fits_budget=fits_budget,
        fits_deadline=fits_deadline,
    )


def _format_design_suffix(design: TestDesign) -> str:
    if (
        design.sample_size_per_arm is not None
        and design.required_impressions_per_arm is not None
        and design.delivery_days is not None
        and design.total_days is not None
    ):
        return (
            f"Power design ({round(design.power * 100):.0f}% power, alpha={design.alpha:.2f}, "
            f"+{round(design.mde_rel_lift * 100):.0f}% MDE on {design.rate_unit}, "
            f"baseline {design.baseline_rate * 100:.2f}%): {design.sample_size_per_arm} "
            f"{design.rate_denominator}/arm (~{design.required_impressions_per_arm} impressions/arm, "
            f"{design.delivery_days}d delivery + {design.reporting_lag_days}d reporting lag = "
            f"{design.total_days}d total)."
        )
    return (
        f"Power design ({design.rate_unit}): baseline rate unavailable for finite sample size "
        f"({design.reporting_lag_days}d reporting lag)."
    )


def enrich_comparison_with_design(
    comp: ComparisonEntry,
    snapshot: Snapshot,
    solver_result: SolverResult,
    spec: ConstraintSpec | None = None,
    *,
    design: TestDesign | None = None,
    mde_rel_lift: float = DEFAULT_MDE_REL_LIFT,
    dataset_dir: str | Path | None = None,
) -> ComparisonEntry:
    """Deterministically attach computed test-design numbers and pricing/deadline fields to a proposed ComparisonEntry."""
    if comp.status != "proposed":
        return comp.model_copy(deep=True)

    used_design = design or design_proposed_test(
        comp,
        snapshot,
        solver_result,
        spec,
        mde_rel_lift=mde_rel_lift,
        dataset_dir=dataset_dir,
    )

    req = snapshot.request
    base_rule = (comp.decision_rule or "").strip()
    if not base_rule:
        base_rule = (
            f"Switch if the variant improves {req.objective} and keeps "
            f"{req.secondary_metric} {req.secondary_operator} {req.secondary_limit_pct}% after settling."
        )
    if _POWER_DESIGN_MARKER not in base_rule:
        if not base_rule.endswith((".", "!", "?")):
            base_rule += "."
        decision_rule = f"{base_rule} {_format_design_suffix(used_design)}"
    else:
        decision_rule = base_rule

    has_pricing = (
        spec is not None
        and spec.test_pricing is not None
        and spec.test_pricing.arm_cost_usd is not None
    )
    has_deadline = spec is not None and bool(spec.test_deadline)

    return ComparisonEntry(
        status="proposed",
        comparison_id=None,
        arms=list(comp.arms),
        varied=list(comp.varied),
        held_fixed=list(comp.held_fixed),
        finding=None,
        decision_rule=decision_rule,
        estimated_cost_usd=_clean_number(used_design.estimated_cost_usd)
        if (has_pricing and used_design.estimated_cost_usd is not None)
        else None,
        available_for_test_usd=_clean_number(used_design.available_for_test_usd)
        if (has_pricing and used_design.available_for_test_usd is not None)
        else None,
        fits_budget=used_design.fits_budget if has_pricing else None,
        fits_deadline=used_design.fits_deadline if has_deadline else None,
    )


def validate_test_design_arithmetic(
    comp: ComparisonEntry,
    design: TestDesign,
    snapshot: Snapshot,
    solver_result: SolverResult,
    spec: ConstraintSpec | None = None,
    *,
    enforce_explicit_pricing_rule: bool = True,
) -> list[str]:
    """Verify sample-size, delivery-volume, reporting-lag, pricing, and deadline arithmetic."""
    errors: list[str] = []

    if design.baseline_denominator > 0:
        expected_rate = round(float(design.baseline_numerator) / float(design.baseline_denominator), 6)
        if abs(design.baseline_rate - expected_rate) > 1e-6:
            errors.append(
                f"baseline_rate={design.baseline_rate} differs from {design.baseline_numerator}/{design.baseline_denominator}={expected_rate}."
            )

    if 0.0 < design.baseline_rate < 1.0:
        expected_n = compute_two_proportion_sample_size(
            design.baseline_rate,
            mde_rel_lift=design.mde_rel_lift,
            alpha=design.alpha,
            power=design.power,
        )
        if design.sample_size_per_arm != expected_n:
            errors.append(
                f"sample_size_per_arm={design.sample_size_per_arm} differs from expected z-test {expected_n}."
            )

    if design.sample_size_per_arm is not None:
        expected_total_sample = design.sample_size_per_arm * design.num_arms
        if design.total_sample_size != expected_total_sample:
            errors.append(
                f"total_sample_size={design.total_sample_size} != sample_size_per_arm*num_arms ({expected_total_sample})."
            )
        if (
            design.required_impressions_per_arm is not None
            and design.total_required_impressions != design.required_impressions_per_arm * design.num_arms
        ):
            errors.append(
                f"total_required_impressions={design.total_required_impressions} != required_impressions_per_arm*num_arms."
            )
        if design.daily_sample_volume > 0:
            expected_powered_days = int(math.ceil(float(expected_total_sample) / float(design.daily_sample_volume)))
            if design.powered_delivery_days != expected_powered_days:
                errors.append(
                    f"powered_delivery_days={design.powered_delivery_days} != ceil({expected_total_sample}/{design.daily_sample_volume})={expected_powered_days}."
                )

    tp = spec.test_pricing if spec is not None else None
    expected_deliv_days = (
        int(tp.delivery_days)
        if (tp is not None and tp.delivery_days is not None)
        else design.powered_delivery_days
    )
    if design.delivery_days != expected_deliv_days:
        errors.append(
            f"delivery_days={design.delivery_days} != expected {expected_deliv_days}."
        )

    expected_lag_days = (
        int(tp.reporting_days)
        if (tp is not None and tp.reporting_days is not None)
        else design.observed_reporting_lag_days
    )
    if design.reporting_lag_days != expected_lag_days:
        errors.append(
            f"reporting_lag_days={design.reporting_lag_days} != expected {expected_lag_days}."
        )

    if design.delivery_days is not None:
        expected_total_days = design.delivery_days + design.reporting_lag_days
        if design.total_days != expected_total_days:
            errors.append(
                f"total_days={design.total_days} != delivery_days+reporting_lag_days ({expected_total_days})."
            )

    has_pricing = tp is not None and tp.arm_cost_usd is not None
    if not has_pricing:
        for field_name, val in (
            ("design.estimated_cost_usd", design.estimated_cost_usd),
            ("design.available_for_test_usd", design.available_for_test_usd),
            ("design.fits_budget", design.fits_budget),
        ):
            if val is not None:
                errors.append(
                    f"{field_name}={val!r} must be None when spec.test_pricing.arm_cost_usd is absent."
                )
        if enforce_explicit_pricing_rule:
            for field_name, val in (
                ("comp.estimated_cost_usd", comp.estimated_cost_usd),
                ("comp.available_for_test_usd", comp.available_for_test_usd),
                ("comp.fits_budget", comp.fits_budget),
            ):
                if val is not None:
                    errors.append(
                        f"{field_name}={val!r} must be None when spec.test_pricing.arm_cost_usd is absent."
                    )
        elif comp.status == "proposed":
            total_alloc = sum(float(a.allocation_usd) for a in solver_result.allocations)
            expected_avail = round(float(snapshot.request.budget_usd) - total_alloc, 2)
            if (
                comp.available_for_test_usd is not None
                and abs(float(comp.available_for_test_usd) - expected_avail) > validators.BUDGET_TOLERANCE_USD
            ):
                errors.append(
                    f"comp.available_for_test_usd={comp.available_for_test_usd} != expected {expected_avail}."
                )
            if comp.estimated_cost_usd is not None and comp.fits_budget is not None:
                avail = (
                    float(comp.available_for_test_usd)
                    if comp.available_for_test_usd is not None
                    else expected_avail
                )
                expected_fits = float(comp.estimated_cost_usd) <= avail + validators.BUDGET_TOLERANCE_USD
                if comp.fits_budget != expected_fits:
                    errors.append(
                        f"comp.fits_budget={comp.fits_budget} contradicts estimated_cost_usd={comp.estimated_cost_usd} vs available={avail}."
                    )
    else:
        assert tp is not None and tp.arm_cost_usd is not None
        expected_cost = round(
            float(design.num_arms) * float(tp.arm_cost_usd) + float(tp.one_time_fees_usd or 0.0),
            2,
        )
        total_alloc = sum(float(a.allocation_usd) for a in solver_result.allocations)
        expected_avail = round(float(snapshot.request.budget_usd) - total_alloc, 2)
        expected_fits = expected_cost <= expected_avail + validators.BUDGET_TOLERANCE_USD

        if (
            design.estimated_cost_usd is None
            or abs(design.estimated_cost_usd - expected_cost) > validators.BUDGET_TOLERANCE_USD
        ):
            errors.append(
                f"design.estimated_cost_usd={design.estimated_cost_usd} != expected {expected_cost}."
            )
        if (
            design.available_for_test_usd is None
            or abs(design.available_for_test_usd - expected_avail) > validators.BUDGET_TOLERANCE_USD
        ):
            errors.append(
                f"design.available_for_test_usd={design.available_for_test_usd} != expected {expected_avail}."
            )
        if design.fits_budget != expected_fits:
            errors.append(
                f"design.fits_budget={design.fits_budget} != expected {expected_fits}."
            )
        if comp.status == "proposed":
            if (
                comp.estimated_cost_usd is not None
                and abs(float(comp.estimated_cost_usd) - expected_cost) > validators.BUDGET_TOLERANCE_USD
            ):
                errors.append(
                    f"comp.estimated_cost_usd={comp.estimated_cost_usd} != expected {expected_cost}."
                )
            if (
                comp.available_for_test_usd is not None
                and abs(float(comp.available_for_test_usd) - expected_avail) > validators.BUDGET_TOLERANCE_USD
            ):
                errors.append(
                    f"comp.available_for_test_usd={comp.available_for_test_usd} != expected {expected_avail}."
                )
            if comp.fits_budget is not None and comp.fits_budget != expected_fits:
                errors.append(
                    f"comp.fits_budget={comp.fits_budget} != expected {expected_fits}."
                )

    has_deadline = spec is not None and bool(spec.test_deadline)
    if not has_deadline:
        if design.fits_deadline is not None:
            errors.append(f"design.fits_deadline={design.fits_deadline!r} must be None without test_deadline.")
        if enforce_explicit_pricing_rule and comp.fits_deadline is not None:
            errors.append(f"comp.fits_deadline={comp.fits_deadline!r} must be None without test_deadline.")
    elif design.total_days is not None:
        assert spec is not None and spec.test_deadline is not None
        try:
            as_of_dt = date.fromisoformat(snapshot.request.as_of.strip())
            deadline_dt = date.fromisoformat(spec.test_deadline.strip())
            expected_fits_dl = (as_of_dt + timedelta(days=design.total_days)) <= deadline_dt
            if design.fits_deadline != expected_fits_dl:
                errors.append(
                    f"design.fits_deadline={design.fits_deadline} != expected {expected_fits_dl}."
                )
            if comp.fits_deadline is not None and comp.fits_deadline != expected_fits_dl:
                errors.append(
                    f"comp.fits_deadline={comp.fits_deadline} != expected {expected_fits_dl}."
                )
        except ValueError:
            pass

    if comp.decision_rule:
        m = _POWER_DESIGN_NUMS_RE.search(comp.decision_rule)
        if m:
            n_arm, imps_arm, d_days, l_days, t_days = (int(g) for g in m.groups())
            if design.sample_size_per_arm is not None and n_arm != design.sample_size_per_arm:
                errors.append(f"decision_rule sample_size_per_arm={n_arm} != {design.sample_size_per_arm}.")
            if design.required_impressions_per_arm is not None and imps_arm != design.required_impressions_per_arm:
                errors.append(f"decision_rule impressions/arm={imps_arm} != {design.required_impressions_per_arm}.")
            if design.delivery_days is not None and d_days != design.delivery_days:
                errors.append(f"decision_rule delivery_days={d_days} != {design.delivery_days}.")
            if l_days != design.reporting_lag_days:
                errors.append(f"decision_rule reporting_lag_days={l_days} != {design.reporting_lag_days}.")
            if design.total_days is not None and t_days != design.total_days:
                errors.append(f"decision_rule total_days={t_days} != {design.total_days}.")

    return errors
