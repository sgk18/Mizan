"""Deterministic counterfactual sensitivity analysis and rationale grounding validator."""

from __future__ import annotations

import math
import re
from typing import Literal, Optional

from pydantic import BaseModel, ConfigDict

from mizan import solver
from mizan.metrics import evaluate_secondary_limit, resolve_outcome_value_usd, wilson_interval
from mizan.schemas import (
    ConstraintSpec,
    OptionStats,
    Snapshot,
    SolverResult,
)

COUNTERFACTUAL_PREFIX = "What would change this plan:"
_PREFIX_RE = re.compile(r"what would change this plan:", re.IGNORECASE)
_TAIL_STOP_RE = re.compile(r"\n|\[Deterministic fallback:", re.IGNORECASE)
_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")

_ID_TOKEN_RE = re.compile(r"\b[a-zA-Z][a-zA-Z0-9_-]*_\d+\b")
_ISO_DATE_RE = re.compile(r"\b\d{4}-\d{2}-\d{2}\b")
_CURRENCY_SIGN_NORM_RE = re.compile(r"([-+])\s*\$")
_NUMBER_RE = re.compile(r"(?<![A-Za-z0-9_])[-+]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?")
_NEGATIVE_CONTEXT_RE = re.compile(
    r"\b(?:decrease|decreases|decreased|drop|drops|dropped|reduce|reduces|reduced|"
    r"reduction|lose|loses|lost|loss|fall|falls|fell|shrink|shrinks|shrank|lower|lowers|down)\b",
    re.IGNORECASE,
)


class Counterfactual(BaseModel):
    """Structured counterfactual result for a pending, unknown, or borderline option."""

    model_config = ConfigDict(extra="forbid")

    ad_id: str
    scope_id: str
    kind: Literal[
        "pending_secondary",
        "unknown_secondary",
        "pending_primary",
        "borderline_secondary",
    ]
    changes_plan: bool
    spend_usd: float
    base_allocation_usd: float
    counterfactual_allocation_usd: Optional[float] = None
    allocation_delta_usd: Optional[float] = None
    base_total_outcomes: Optional[float] = None
    counterfactual_total_outcomes: Optional[float] = None
    outcomes_delta: Optional[float] = None
    base_blended_cpo_usd: Optional[float] = None
    counterfactual_blended_cpo_usd: Optional[float] = None
    blended_cpo_delta_usd: Optional[float] = None
    base_net_value_usd: Optional[float] = None
    counterfactual_net_value_usd: Optional[float] = None
    net_value_delta_usd: Optional[float] = None
    break_even_cpo_usd: Optional[float] = None
    break_even_outcomes: Optional[int] = None
    enters_via_unallocated: bool = False
    secondary_numerator: Optional[int] = None
    secondary_denominator: Optional[int] = None
    secondary_value_pct: Optional[float] = None
    secondary_operator: Optional[Literal["<=", "<", ">=", ">"]] = None
    secondary_limit_pct: Optional[float] = None
    max_tolerable_events: Optional[int] = None
    min_failing_events: Optional[int] = None
    next_event_shifted_pct: Optional[float] = None
    next_event_flips: Optional[bool] = None
    wilson_low_pct: Optional[float] = None
    wilson_high_pct: Optional[float] = None
    settles_on: Optional[str] = None


def max_tolerable_events(
    denominator: int,
    limit_pct: float,
    operator: str,
) -> Optional[int]:
    """Largest integer adverse-event count 0 <= k <= denominator that still satisfies the limit.

    For upper-bounded limits (<=, <), k is the numerator itself.
    For lower-bounded limits (>=, >), k is the count of non-qualifying misses (denominator - k).
    Uses metrics.evaluate_secondary_limit for exact consistency.
    """
    if denominator <= 0:
        return None
    best: Optional[int] = None
    for k in range(0, denominator + 1):
        num = k if operator in ("<=", "<") else (denominator - k)
        _, ok = evaluate_secondary_limit(num, denominator, operator, limit_pct, "confirmed")
        if ok is True:
            best = k
        elif best is not None:
            break
    return best


def min_failing_events(
    denominator: int,
    limit_pct: float,
    operator: str,
) -> Optional[int]:
    """Smallest integer adverse-event count 0 <= k <= denominator that fails the secondary limit."""
    if denominator <= 0:
        return None
    for k in range(0, denominator + 1):
        num = k if operator in ("<=", "<") else (denominator - k)
        _, ok = evaluate_secondary_limit(num, denominator, operator, limit_pct, "confirmed")
        if ok is False:
            return k
    return None


def _is_option_eligible_under_spec(
    opt: OptionStats,
    snapshot: Snapshot,
    spec: ConstraintSpec,
) -> bool:
    if opt.ad_source != "campaign" or opt.eligible is not True:
        return False
    scope_map = {sc.scope_id: sc for sc in snapshot.scopes}
    sc = scope_map.get(opt.scope_id)
    if sc is not None and sc.eligible is False:
        return False
    pair_key = f"{opt.ad_id}:{opt.scope_id}"
    if opt.scope_id in set(spec.excluded_scopes):
        return False
    if opt.ad_id in set(spec.excluded_ads) or pair_key in set(spec.excluded_ads):
        return False
    if spec.included_scopes is not None and opt.scope_id not in set(spec.included_scopes):
        return False
    if spec.included_ads is not None:
        inc_ads = set(spec.included_ads)
        if opt.ad_id not in inc_ads and pair_key not in inc_ads:
            return False
    return True


def _summarize_plan_outcomes(
    snapshot: Snapshot,
    result: SolverResult,
    spec: ConstraintSpec,
) -> tuple[float, Optional[float], Optional[float]]:
    """Compute (total_projected_outcomes, blended_cpo_usd, total_net_value_usd) for a SolverResult."""
    opt_map = {(o.ad_id, o.scope_id): o for o in snapshot.options}
    req = snapshot.request
    total_spend = 0.0
    total_outcomes = 0.0
    total_net_value = 0.0
    has_all_nv = True

    for alloc in result.allocations:
        if alloc.allocation_usd <= 0:
            continue
        opt = opt_map.get((alloc.ad_variant_id, alloc.scope.scope_id))
        if opt is None or opt.spend_usd <= 0 or opt.outcome.value is None or opt.outcome.value <= 0:
            has_all_nv = False
            continue
        rate = float(opt.outcome.value) / float(opt.spend_usd)
        is_indiv = solver._is_indivisible_option(opt, spec)
        proj_out = (
            float(math.floor(float(alloc.allocation_usd) * rate + 1e-9))
            if is_indiv
            else float(alloc.allocation_usd) * rate
        )
        total_spend += float(alloc.allocation_usd)
        total_outcomes += proj_out
        if req.objective == "net_value":
            ov = resolve_outcome_value_usd(opt, req, spec)
            if ov is None:
                has_all_nv = False
            else:
                unit_net = float(ov) - float(req.incentive_cost_usd or 0.0)
                total_net_value += proj_out * unit_net - float(alloc.allocation_usd)

    blended_cpo = round(total_spend / total_outcomes, 2) if total_outcomes > 0 else None
    nv_out = round(total_net_value, 2) if (req.objective == "net_value" and has_all_nv and total_spend > 0) else None
    return round(total_outcomes, 2), blended_cpo, nv_out


def _marginal_funded_cpo(
    snapshot: Snapshot,
    base_result: SolverResult,
    spec: ConstraintSpec,
) -> Optional[float]:
    """Return the highest (worst) CPO among currently funded options, if any."""
    opt_map = {(o.ad_id, o.scope_id): o for o in snapshot.options}
    funded_cpos: list[float] = []
    for alloc in base_result.allocations:
        if alloc.allocation_usd <= 0:
            continue
        opt = opt_map.get((alloc.ad_variant_id, alloc.scope.scope_id))
        if opt is not None and opt.outcome.value and opt.outcome.value > 0 and opt.spend_usd > 0:
            funded_cpos.append(float(opt.spend_usd) / float(opt.outcome.value))
    return max(funded_cpos) if funded_cpos else None


def _compute_pending_primary_breakeven(
    opt: OptionStats,
    snapshot: Snapshot,
    base_result: SolverResult,
    spec: ConstraintSpec,
) -> tuple[Optional[float], Optional[int], bool, bool]:
    """Compute (break_even_cpo_usd, break_even_outcomes, can_enter, enters_via_unallocated)."""
    req = snapshot.request
    if opt.secondary.status == "confirmed" and opt.secondary.meets_limit is False:
        return None, None, False, False

    budget_floor = max(0, math.floor(float(req.budget_usd) + 1e-9))
    if budget_floor < 1:
        return None, None, False, False

    scope_map = {sc.scope_id: sc for sc in snapshot.scopes}
    ad_cap = solver._effective_ad_cap(opt, spec)
    scope_cap = solver._effective_scope_cap(opt.scope_id, scope_map, snapshot.options, spec)

    effective_ub = budget_floor
    if ad_cap is not None:
        effective_ub = min(effective_ub, max(0, math.floor(float(ad_cap) + 1e-9)))
    if scope_cap is not None:
        effective_ub = min(effective_ub, max(0, math.floor(float(scope_cap) + 1e-9)))
    if opt.caps.capacity_units is not None and opt.caps.capacity_units <= 0:
        effective_ub = 0
    if effective_ub < 1:
        return None, None, False, False

    scope_allocated = sum(
        float(a.allocation_usd)
        for a in base_result.allocations
        if a.scope.scope_id == opt.scope_id
    )
    if scope_cap is not None:
        scope_headroom = float(max(0, math.floor(float(scope_cap) + 1e-9))) - scope_allocated
        if scope_headroom < 1.0 - 1e-9:
            return None, None, False, False
    else:
        scope_headroom = float("inf")

    if solver._is_indivisible_option(opt, spec):
        raw_quote = (
            float(ad_cap)
            if ad_cap is not None
            else (float(req.budget_usd) if spec.reserve_full_budget else float(effective_ub))
        )
        q_int = round(raw_quote)
        if abs(raw_quote - q_int) > 1e-6 or q_int <= 0 or q_int > effective_ub or q_int > scope_headroom + 1e-9:
            return None, None, False, False
        min_needed_usd = float(q_int)
    else:
        min_needed_usd = 1.0

    selected_count = sum(1 for a in base_result.allocations if a.allocation_usd > 0)
    slots_available = (
        spec.max_selected_options is None or selected_count < int(spec.max_selected_options)
    )
    if spec.max_selected_options is not None and int(spec.max_selected_options) <= 0:
        return None, None, False, False

    has_unallocated = (
        base_result.unallocated_budget_usd >= min_needed_usd - 1e-9
        and scope_headroom >= min_needed_usd - 1e-9
        and slots_available
    )

    marginal_cpo = _marginal_funded_cpo(snapshot, base_result, spec)

    if req.objective == "net_value":
        ov = resolve_outcome_value_usd(opt, req, spec)
        if ov is None:
            return None, None, False, False
        unit_net = float(ov) - float(req.incentive_cost_usd or 0.0)
        if unit_net <= 0:
            return None, None, False, False

        if has_unallocated:
            be_cpo = round(unit_net, 2)
            be_outcomes = math.floor(opt.spend_usd / be_cpo) + 1 if opt.spend_usd > 0 and be_cpo > 0 else 1
            return be_cpo, max(1, be_outcomes), True, True

        opt_map = {(o.ad_id, o.scope_id): o for o in snapshot.options}
        funded_margins: list[float] = []
        for alloc in base_result.allocations:
            if alloc.allocation_usd <= 0:
                continue
            f_opt = opt_map.get((alloc.ad_variant_id, alloc.scope.scope_id))
            if f_opt is not None and f_opt.outcome.value and f_opt.outcome.value > 0 and f_opt.spend_usd > 0:
                f_ov = resolve_outcome_value_usd(f_opt, req, spec)
                if f_ov is not None:
                    f_unit_net = float(f_ov) - float(req.incentive_cost_usd or 0.0)
                    funded_margins.append((float(f_opt.outcome.value) / float(f_opt.spend_usd)) * f_unit_net - 1.0)

        if funded_margins:
            needed_rate = (1.0 + min(funded_margins)) / unit_net
            be_cpo = round(1.0 / needed_rate, 2)
        else:
            be_cpo = round(unit_net, 2)
        be_outcomes = math.floor(opt.spend_usd / be_cpo) + 1 if opt.spend_usd > 0 and be_cpo > 0 else 1
        return be_cpo, max(1, be_outcomes), True, False

    if has_unallocated:
        be_cpo = round(float(opt.spend_usd), 2) if opt.spend_usd > 0 else None
        if be_cpo is None:
            return None, None, False, False
        return be_cpo, 1, True, True

    if marginal_cpo is not None and marginal_cpo > 0:
        be_cpo = round(marginal_cpo, 2)
        be_outcomes = math.ceil(opt.spend_usd / marginal_cpo) if opt.spend_usd > 0 else 1
        return be_cpo, max(1, be_outcomes), True, False

    return None, None, False, False


def _run_secondary_counterfactual(
    snapshot: Snapshot,
    opt_idx: int,
    spec: ConstraintSpec,
    base_result: SolverResult,
    base_summary: tuple[float, Optional[float], Optional[float]],
    *,
    target_status: Literal["confirmed"],
    target_meets: bool,
    kind: Literal["pending_secondary", "unknown_secondary", "borderline_secondary"],
) -> Counterfactual:
    opt = snapshot.options[opt_idx]
    cp = snapshot.model_copy(deep=True)
    cp.options[opt_idx].secondary.status = target_status
    cp.options[opt_idx].secondary.meets_limit = target_meets
    cf_result = solver.solve(cp, spec)

    base_map = {(a.ad_variant_id, a.scope.scope_id): a.allocation_usd for a in base_result.allocations}
    cf_map = {(a.ad_variant_id, a.scope.scope_id): a.allocation_usd for a in cf_result.allocations}
    base_alloc = round(float(base_map.get((opt.ad_id, opt.scope_id), 0.0)), 2)
    cf_alloc = round(float(cf_map.get((opt.ad_id, opt.scope_id), 0.0)), 2)
    alloc_delta = round(cf_alloc - base_alloc, 2)

    base_out, base_cpo, base_nv = base_summary
    cf_out, cf_cpo, cf_nv = _summarize_plan_outcomes(cp, cf_result, spec)

    out_delta = round(cf_out - base_out, 2)
    cpo_delta = round(cf_cpo - base_cpo, 2) if (cf_cpo is not None and base_cpo is not None) else None
    nv_delta = round(cf_nv - base_nv, 2) if (cf_nv is not None and base_nv is not None) else None

    changes_plan = abs(alloc_delta) >= 0.01

    num = opt.secondary.numerator
    den = opt.secondary.denominator
    op = opt.secondary.operator
    lim = opt.secondary.limit_pct
    max_tol = max_tolerable_events(den, lim, op) if (den is not None and den > 0) else None
    min_fail = min_failing_events(den, lim, op) if (den is not None and den > 0) else None

    ci = wilson_interval(num, den) if (num is not None and den is not None and den > 0) else None
    shifted_pct: Optional[float] = None
    next_flips: Optional[bool] = None
    if num is not None and den is not None and den > 0 and opt.secondary.status == "confirmed":
        shifted_num = (num + 1) if op in ("<=", "<") else num
        shifted_pct, shifted_meets = evaluate_secondary_limit(shifted_num, den + 1, op, lim, "confirmed")
        next_flips = opt.secondary.meets_limit is True and shifted_meets is False

    return Counterfactual(
        ad_id=opt.ad_id,
        scope_id=opt.scope_id,
        kind=kind,
        changes_plan=changes_plan,
        spend_usd=round(float(opt.spend_usd), 2),
        base_allocation_usd=base_alloc,
        counterfactual_allocation_usd=cf_alloc,
        allocation_delta_usd=alloc_delta,
        base_total_outcomes=base_out,
        counterfactual_total_outcomes=cf_out,
        outcomes_delta=out_delta,
        base_blended_cpo_usd=base_cpo,
        counterfactual_blended_cpo_usd=cf_cpo,
        blended_cpo_delta_usd=cpo_delta,
        base_net_value_usd=base_nv,
        counterfactual_net_value_usd=cf_nv,
        net_value_delta_usd=nv_delta,
        secondary_numerator=num,
        secondary_denominator=den,
        secondary_value_pct=opt.secondary.value_pct,
        secondary_operator=op,
        secondary_limit_pct=lim,
        max_tolerable_events=max_tol,
        min_failing_events=min_fail,
        next_event_shifted_pct=shifted_pct,
        next_event_flips=next_flips,
        wilson_low_pct=ci[0] if ci else None,
        wilson_high_pct=ci[1] if ci else None,
        settles_on=opt.secondary.settles_on or opt.outcome.settles_on,
    )


def analyze_counterfactuals(
    snapshot: Snapshot,
    spec: ConstraintSpec | None = None,
    solver_result: SolverResult | None = None,
) -> list[Counterfactual]:
    """Compute structured counterfactuals for pending, unknown, and borderline campaign options."""
    used_spec = spec or ConstraintSpec()
    base_result = solver_result or solver.solve(snapshot, used_spec)
    base_summary = _summarize_plan_outcomes(snapshot, base_result, used_spec)
    base_map = {(a.ad_variant_id, a.scope.scope_id): a.allocation_usd for a in base_result.allocations}

    indexed_opts = sorted(
        enumerate(snapshot.options),
        key=lambda item: (item[1].ad_id, item[1].scope_id),
    )

    results: list[Counterfactual] = []
    for idx, opt in indexed_opts:
        if not _is_option_eligible_under_spec(opt, snapshot, used_spec):
            continue

        out_status = opt.outcome.status
        sec_status = opt.secondary.status

        if out_status == "confirmed" and sec_status in ("pending", "unavailable", "partial_window"):
            kind: Literal["pending_secondary", "unknown_secondary"] = (
                "pending_secondary" if sec_status == "pending" else "unknown_secondary"
            )
            results.append(
                _run_secondary_counterfactual(
                    snapshot,
                    idx,
                    used_spec,
                    base_result,
                    base_summary,
                    target_status="confirmed",
                    target_meets=True,
                    kind=kind,
                )
            )
            continue

        if out_status in ("pending", "unavailable", "partial_window"):
            be_cpo, be_outcomes, can_enter, via_unalloc = _compute_pending_primary_breakeven(
                opt, snapshot, base_result, used_spec
            )
            base_alloc = round(float(base_map.get((opt.ad_id, opt.scope_id), 0.0)), 2)
            results.append(
                Counterfactual(
                    ad_id=opt.ad_id,
                    scope_id=opt.scope_id,
                    kind="pending_primary",
                    changes_plan=can_enter,
                    spend_usd=round(float(opt.spend_usd), 2),
                    base_allocation_usd=base_alloc,
                    base_total_outcomes=base_summary[0],
                    base_blended_cpo_usd=base_summary[1],
                    base_net_value_usd=base_summary[2],
                    break_even_cpo_usd=be_cpo,
                    break_even_outcomes=be_outcomes,
                    enters_via_unallocated=via_unalloc,
                    secondary_operator=opt.secondary.operator,
                    secondary_limit_pct=opt.secondary.limit_pct,
                    settles_on=opt.outcome.settles_on or opt.secondary.settles_on,
                )
            )
            continue

        if (
            out_status == "confirmed"
            and sec_status == "confirmed"
            and opt.secondary.numerator is not None
            and opt.secondary.denominator is not None
            and opt.secondary.denominator > 0
        ):
            num = opt.secondary.numerator
            den = opt.secondary.denominator
            op = opt.secondary.operator
            lim = opt.secondary.limit_pct
            ci = wilson_interval(num, den)
            shifted_num = (num + 1) if op in ("<=", "<") else num
            _, shifted_meets = evaluate_secondary_limit(shifted_num, den + 1, op, lim, "confirmed")
            next_flips = opt.secondary.meets_limit is True and shifted_meets is False
            ci_crosses = False
            if ci is not None and opt.secondary.meets_limit is True:
                ci_crosses = (ci[1] > lim) if op in ("<=", "<") else (ci[0] < lim)

            is_funded = base_map.get((opt.ad_id, opt.scope_id), 0.0) > 0.0
            if is_funded and (next_flips or ci_crosses):
                results.append(
                    _run_secondary_counterfactual(
                        snapshot,
                        idx,
                        used_spec,
                        base_result,
                        base_summary,
                        target_status="confirmed",
                        target_meets=False,
                        kind="borderline_secondary",
                    )
                )

    return results


def _priority_key(cf: Counterfactual) -> tuple[int, int, float, str, str]:
    kind_rank = {
        "pending_secondary": 0,
        "unknown_secondary": 1,
        "pending_primary": 2,
        "borderline_secondary": 3,
    }[cf.kind]
    flip_rank = 0 if cf.next_event_flips else 1
    delta_mag = abs(float(cf.allocation_delta_usd or 0.0))
    return (kind_rank, flip_rank, -delta_mag, cf.ad_id, cf.scope_id)


def _format_single_sentence(cf: Counterfactual) -> str:
    if cf.kind in ("pending_secondary", "unknown_secondary"):
        delta = cf.allocation_delta_usd or 0.0
        target = cf.counterfactual_allocation_usd or 0.0
        msg = (
            f"If {cf.ad_id} in {cf.scope_id} confirms {cf.secondary_operator} "
            f"{cf.secondary_limit_pct:.2f}%, its allocation shifts by ${delta:+.2f} "
            f"(to ${target:.2f})"
        )
        if cf.blended_cpo_delta_usd is not None and abs(cf.blended_cpo_delta_usd) >= 0.01:
            msg += (
                f", changing blended cost per outcome by ${cf.blended_cpo_delta_usd:+.2f} "
                f"to ${cf.counterfactual_blended_cpo_usd:.2f}"
            )
        elif cf.outcomes_delta is not None and abs(cf.outcomes_delta) >= 0.01:
            msg += (
                f", changing projected outcomes by {cf.outcomes_delta:+.2f} "
                f"to {cf.counterfactual_total_outcomes:.2f}"
            )
        return msg + "."

    if cf.kind == "pending_primary":
        if cf.enters_via_unallocated:
            return (
                f"If pending {cf.ad_id} in {cf.scope_id} settles at break-even CPO <= "
                f"${cf.break_even_cpo_usd:.2f} (at least {cf.break_even_outcomes} outcomes on "
                f"${cf.spend_usd:.2f} spend), it enters using unallocated budget without displacing funded options."
            )
        return (
            f"If pending {cf.ad_id} in {cf.scope_id} settles at break-even CPO <= "
            f"${cf.break_even_cpo_usd:.2f} (at least {cf.break_even_outcomes} outcomes on "
            f"${cf.spend_usd:.2f} spend), it would enter the plan."
        )

    delta = cf.allocation_delta_usd or 0.0
    if cf.next_event_flips and cf.next_event_shifted_pct is not None:
        event_label = "event" if cf.secondary_operator in ("<=", "<") else "miss"
        return (
            f"Funded {cf.ad_id} in {cf.scope_id} (${cf.base_allocation_usd:.2f}) has "
            f"{cf.secondary_numerator}/{cf.secondary_denominator} ({cf.secondary_value_pct:.2f}% "
            f"vs {cf.secondary_operator} {cf.secondary_limit_pct:.2f}%; max tolerable "
            f"{cf.max_tolerable_events}, failing at {cf.min_failing_events}); one more "
            f"{event_label} shifts the rate to {cf.next_event_shifted_pct:.2f}% and shifts its "
            f"allocation by ${delta:+.2f}."
        )

    return (
        f"Funded {cf.ad_id} in {cf.scope_id} (${cf.base_allocation_usd:.2f}) has small-sample "
        f"{cf.secondary_numerator}/{cf.secondary_denominator} ({cf.secondary_value_pct:.2f}%, "
        f"Wilson CI [{cf.wilson_low_pct:.2f}%, {cf.wilson_high_pct:.2f}%] vs "
        f"{cf.secondary_operator} {cf.secondary_limit_pct:.2f}%; max tolerable "
        f"{cf.max_tolerable_events}, failing at {cf.min_failing_events}); breaching would shift "
        f"its allocation by ${delta:+.2f}."
    )


def format_counterfactual_sentences(
    counterfactuals: list[Counterfactual],
    max_sentences: int = 2,
) -> str:
    """Format up to max_sentences templated counterfactual claims prefixed by 'What would change this plan:'."""
    if max_sentences <= 0:
        return ""
    actionable = [cf for cf in counterfactuals if cf.changes_plan]
    if not actionable:
        return ""
    ordered = sorted(actionable, key=_priority_key)[:max_sentences]
    sentences = [_format_single_sentence(cf) for cf in ordered]
    return f"{COUNTERFACTUAL_PREFIX} {' '.join(sentences)}"


_DELTA_FIELDS: tuple[str, ...] = (
    "allocation_delta_usd",
    "outcomes_delta",
    "blended_cpo_delta_usd",
    "net_value_delta_usd",
)


def _collect_cf_number_sets(
    counterfactuals: list[Counterfactual],
) -> tuple[list[float], list[float]]:
    """Return (all_signed_numbers, signed_delta_numbers) from eligible Counterfactual objects."""
    all_nums: list[float] = []
    delta_nums: list[float] = []
    for cf in counterfactuals:
        dumped = cf.model_dump()
        for key, val in dumped.items():
            if isinstance(val, bool) or not isinstance(val, (int, float)):
                continue
            fval = float(val)
            if math.isfinite(fval):
                all_nums.append(fval)
                if key in _DELTA_FIELDS:
                    delta_nums.append(fval)
    return all_nums, delta_nums


def _match_sentence_counterfactuals(
    sentence: str,
    pool: list[Counterfactual],
) -> list[Counterfactual]:
    """Associate a sentence with matching (ad_id, scope_id) Counterfactuals in pool."""
    exact: list[Counterfactual] = []
    partial: list[Counterfactual] = []
    for cf in pool:
        has_ad = bool(re.search(rf"\b{re.escape(cf.ad_id)}\b", sentence))
        has_scope = bool(re.search(rf"\b{re.escape(cf.scope_id)}\b", sentence))
        if has_ad and has_scope:
            exact.append(cf)
        elif has_ad or has_scope:
            partial.append(cf)
    if exact:
        return exact
    if partial:
        return partial
    return pool


def validate_counterfactual_rationale(
    rationale: str,
    counterfactuals: list[Counterfactual],
) -> list[str]:
    """Verify every numeric literal after 'What would change this plan:' matches its Counterfactual."""
    m_prefix = _PREFIX_RE.search(rationale or "")
    if not m_prefix:
        return []

    raw_tail = (rationale or "")[m_prefix.end():]
    tail = _TAIL_STOP_RE.split(raw_tail, maxsplit=1)[0].strip()
    if not tail:
        return []

    eligible_pool = [cf for cf in counterfactuals if cf.changes_plan]
    sentences = [s.strip() for s in _SENTENCE_SPLIT_RE.split(tail) if s.strip()]
    if not sentences:
        sentences = [tail]

    errors: list[str] = []
    for sent in sentences:
        matched_cfs = _match_sentence_counterfactuals(sent, eligible_pool)
        cleaned = _ID_TOKEN_RE.sub(" ", sent)
        cleaned = _ISO_DATE_RE.sub(" ", cleaned)
        cleaned = _CURRENCY_SIGN_NORM_RE.sub(r"$\1", cleaned)

        all_nums, delta_nums = _collect_cf_number_sets(matched_cfs)
        has_neg_context = bool(_NEGATIVE_CONTEXT_RE.search(cleaned))

        for m in _NUMBER_RE.finditer(cleaned):
            raw = m.group(0)
            try:
                parsed = float(raw.replace(",", ""))
            except ValueError:
                continue

            if not all_nums:
                errors.append(
                    f"Counterfactual rationale mentions numeric literal {raw!r} with no matching actionable Counterfactual."
                )
                continue

            if raw.startswith("+"):
                ok = any(d > 0 and abs(parsed - d) <= 0.015 for d in delta_nums)
                if not ok:
                    errors.append(
                        f"Counterfactual rationale mentions positive delta {raw!r} not backed by a matching positive delta."
                    )
            elif raw.startswith("-"):
                ok = any(d < 0 and abs(parsed - d) <= 0.015 for d in all_nums)
                if not ok:
                    errors.append(
                        f"Counterfactual rationale mentions negative literal {raw!r} not backed by a matching negative value."
                    )
            else:
                ok = any(abs(parsed - ref) <= 0.015 for ref in all_nums)
                if not ok and has_neg_context:
                    ok = any(d < 0 and abs(parsed - abs(d)) <= 0.015 for d in delta_nums)
                if not ok:
                    errors.append(
                        f"Counterfactual rationale mentions ungrounded numeric literal {raw!r} not found in matching Counterfactual objects."
                    )
    return errors
