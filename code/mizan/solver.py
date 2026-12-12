"""Constraint-respecting MILP allocator using scipy.optimize.milp."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal, Optional

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp

from mizan.metrics import resolve_outcome_value_usd, wilson_interval
from mizan.schemas import (
    AllocationLine,
    ConstraintSpec,
    OptionStats,
    ScopeInfo,
    ScopeRef,
    Snapshot,
    SolverAllocationDetail,
    SolverResult,
)

_INDIVISIBLE_MARKERS: tuple[str, ...] = (
    "no partial placement",
    "no partial block",
    "indivisible",
    "full block price",
    "for this full $",
)

ReasonCode = Literal[
    "best_cost",
    "best_net_value",
    "max_outcomes",
    "capacity_bound",
    "scope_bound",
    "budget_bound",
]


@dataclass(frozen=True)
class _Candidate:
    opt: OptionStats
    ub_usd: int
    ad_cap: Optional[float]
    scope_cap: Optional[float]
    capacity_cap_exact: Optional[float]
    is_indivisible: bool
    quote_usd: Optional[int]
    primary_rate: float  # per-dollar rate (outcomes/$ or net_value/$)
    fixed_obj: float  # fixed objective contribution if indivisible (or 0.0)
    sec_tiebreak: float


def _has_indivisible_marker(limit_reason: Optional[str]) -> bool:
    if not limit_reason:
        return False
    low = limit_reason.lower()
    return any(marker in low for marker in _INDIVISIBLE_MARKERS)


def _effective_scope_cap(
    scope_id: str,
    scope_map: dict[str, ScopeInfo],
    options: list[OptionStats],
    spec: ConstraintSpec,
) -> Optional[float]:
    caps: list[float] = []
    sc = scope_map.get(scope_id)
    if sc is not None and sc.max_spend_usd is not None:
        caps.append(float(sc.max_spend_usd))
    for opt in options:
        if opt.scope_id == scope_id and opt.caps.scope_max_usd is not None:
            caps.append(float(opt.caps.scope_max_usd))
    if scope_id in spec.custom_scope_caps:
        caps.append(float(spec.custom_scope_caps[scope_id]))
    return min(caps) if caps else None


def _effective_ad_cap(opt: OptionStats, spec: ConstraintSpec) -> Optional[float]:
    caps: list[float] = []
    if opt.caps.ad_max_usd is not None:
        caps.append(float(opt.caps.ad_max_usd))
    pair_key = f"{opt.ad_id}:{opt.scope_id}"
    if pair_key in spec.custom_ad_caps:
        caps.append(float(spec.custom_ad_caps[pair_key]))
    if opt.ad_id in spec.custom_ad_caps:
        caps.append(float(spec.custom_ad_caps[opt.ad_id]))
    return min(caps) if caps else None


def _secondary_tiebreak_score(opt: OptionStats) -> float:
    """Small score in [0, 1] preferring stronger secondary safety margin."""
    val = opt.secondary.value_pct
    if val is None:
        return 0.0
    op = opt.secondary.operator
    if op in ("<=", "<"):
        return max(0.0, (100.0 - float(val)) / 100.0)
    return max(0.0, float(val) / 100.0)


def _is_indivisible_option(opt: OptionStats, spec: ConstraintSpec) -> bool:
    pair_key = f"{opt.ad_id}:{opt.scope_id}"
    return (
        opt.ad_id in spec.indivisible_options
        or pair_key in spec.indivisible_options
        or _has_indivisible_marker(opt.caps.limit_reason)
        or spec.reserve_full_budget
    )


def _build_candidates(snapshot: Snapshot, spec: ConstraintSpec) -> list[_Candidate]:
    req = snapshot.request
    scope_map = {sc.scope_id: sc for sc in snapshot.scopes}
    budget_floor = max(0, math.floor(float(req.budget_usd) + 1e-9))
    if budget_floor <= 0:
        return []

    excluded_scopes = set(spec.excluded_scopes)
    excluded_ads = set(spec.excluded_ads)
    included_scopes = set(spec.included_scopes) if spec.included_scopes is not None else None
    included_ads = set(spec.included_ads) if spec.included_ads is not None else None

    candidates: list[_Candidate] = []
    sorted_opts = sorted(snapshot.options, key=lambda o: (o.ad_id, o.scope_id))

    for opt in sorted_opts:
        pair_key = f"{opt.ad_id}:{opt.scope_id}"
        if opt.ad_source != "campaign" or opt.eligible is not True:
            continue
        sc = scope_map.get(opt.scope_id)
        if sc is not None and sc.eligible is False:
            continue
        if opt.scope_id in excluded_scopes:
            continue
        if opt.ad_id in excluded_ads or pair_key in excluded_ads:
            continue
        if included_scopes is not None and opt.scope_id not in included_scopes:
            continue
        if included_ads is not None and opt.ad_id not in included_ads and pair_key not in included_ads:
            continue

        if opt.outcome.status != "confirmed" or opt.outcome.value is None or opt.outcome.value <= 0:
            continue
        if opt.spend_usd <= 0:
            continue
        if opt.secondary.status != "confirmed" or opt.secondary.meets_limit is not True:
            continue

        ad_cap = _effective_ad_cap(opt, spec)
        scope_cap = _effective_scope_cap(opt.scope_id, scope_map, snapshot.options, spec)

        capacity_cap_exact: Optional[float] = None
        if opt.caps.capacity_units is not None:
            if opt.caps.capacity_units <= 0:
                capacity_cap_exact = 0.0
            else:
                capacity_cap_exact = float(opt.caps.capacity_units) * (
                    float(opt.spend_usd) / float(opt.outcome.value)
                )

        ub = budget_floor
        if ad_cap is not None:
            ub = min(ub, max(0, math.floor(ad_cap + 1e-9)))
        if scope_cap is not None:
            ub = min(ub, max(0, math.floor(scope_cap + 1e-9)))
        if capacity_cap_exact is not None:
            ub = min(ub, max(0, math.floor(capacity_cap_exact + 1e-9)))
        if ub <= 0:
            continue

        is_indiv = _is_indivisible_option(opt, spec)
        quote_usd: Optional[int] = None
        if is_indiv:
            raw_quote = ad_cap if ad_cap is not None else (float(req.budget_usd) if spec.reserve_full_budget else float(ub))
            q_int = round(raw_quote)
            if abs(raw_quote - q_int) > 1e-6 or q_int <= 0 or q_int > ub:
                continue
            quote_usd = int(q_int)

        hist_rate = float(opt.outcome.value) / float(opt.spend_usd)
        fixed_obj = 0.0
        primary_rate = hist_rate

        if req.objective in ("cost_per_outcome", "max_confirmed_outcomes"):
            if is_indiv:
                assert quote_usd is not None
                proj_outcomes = math.floor(float(quote_usd) * hist_rate + 1e-9)
                if proj_outcomes <= 0:
                    continue
                if req.objective == "cost_per_outcome" and spec.max_selected_options == 1 and not spec.floor_projected_outcomes:
                    # Single indivisible choice under CPO: prefer lowest cost per outcome (highest hist_rate)
                    fixed_obj = hist_rate
                elif req.objective == "max_confirmed_outcomes" or spec.floor_projected_outcomes:
                    fixed_obj = float(proj_outcomes)
                else:
                    fixed_obj = float(quote_usd) * hist_rate
        elif req.objective == "net_value":
            ov = resolve_outcome_value_usd(opt, req, spec)
            if ov is None:
                continue
            unit_net = float(ov) - float(req.incentive_cost_usd or 0.0)
            if is_indiv:
                assert quote_usd is not None
                proj_outcomes = math.floor(float(quote_usd) * hist_rate + 1e-9)
                proj_nv = float(proj_outcomes) * unit_net - float(quote_usd)
                if proj_nv <= 0.0:
                    continue
                fixed_obj = proj_nv
                primary_rate = proj_nv / float(quote_usd)
            else:
                margin_per_dollar = hist_rate * unit_net - 1.0
                if margin_per_dollar <= 0.0:
                    continue
                primary_rate = margin_per_dollar
        else:
            raise ValueError(f"Unsupported objective: {req.objective!r}")

        candidates.append(
            _Candidate(
                opt=opt,
                ub_usd=ub,
                ad_cap=ad_cap,
                scope_cap=scope_cap,
                capacity_cap_exact=capacity_cap_exact,
                is_indivisible=is_indiv,
                quote_usd=quote_usd,
                primary_rate=primary_rate,
                fixed_obj=fixed_obj,
                sec_tiebreak=_secondary_tiebreak_score(opt),
            )
        )

    return candidates


def _primary_reason_code(objective: str) -> ReasonCode:
    if objective == "cost_per_outcome":
        return "best_cost"
    if objective == "net_value":
        return "best_net_value"
    return "max_outcomes"


def _classify_binding(
    cand: _Candidate,
    amt: int,
    scope_total: int,
    total_spend: int,
    budget_floor: int,
    objective: str,
) -> tuple[ReasonCode, str]:
    base_reason = _primary_reason_code(objective)
    tight_parts: list[str] = []
    chosen_reason: ReasonCode = base_reason

    if cand.is_indivisible and cand.quote_usd is not None:
        tight_parts.append(f"indivisible_quote_usd=${cand.quote_usd}")

    if cand.capacity_cap_exact is not None:
        cap_floor = math.floor(cand.capacity_cap_exact + 1e-9)
        if amt >= cap_floor:
            tight_parts.append(
                f"capacity_units={cand.opt.caps.capacity_units} (${cap_floor})"
            )
            chosen_reason = "capacity_bound"

    if cand.ad_cap is not None and not cand.is_indivisible:
        ad_floor = math.floor(cand.ad_cap + 1e-9)
        if amt >= ad_floor:
            tight_parts.append(f"ad_max_usd=${ad_floor}")

    if cand.scope_cap is not None:
        sc_floor = math.floor(cand.scope_cap + 1e-9)
        if scope_total >= sc_floor:
            tight_parts.append(f"scope_max_usd=${sc_floor}")
            if chosen_reason == base_reason:
                chosen_reason = "scope_bound"

    if total_spend >= budget_floor:
        tight_parts.append(f"budget_usd=${budget_floor}")
        if chosen_reason == base_reason and not (cand.ad_cap is not None and amt >= math.floor(cand.ad_cap + 1e-9)):
            chosen_reason = "budget_bound"

    binding = "; ".join(tight_parts) if tight_parts else "unconstrained"
    return chosen_reason, binding


def _verify_solution(
    snapshot: Snapshot,
    spec: ConstraintSpec,
    cands: list[_Candidate],
    amounts: list[int],
) -> None:
    budget_usd = float(snapshot.request.budget_usd)
    total_spend = sum(amounts)
    if total_spend > budget_usd + 1e-9:
        raise ValueError(f"Allocated spend ${total_spend} exceeds budget ${budget_usd}.")

    scope_totals: dict[str, int] = {}
    scope_caps: dict[str, float] = {}
    selected_count = 0

    for cand, amt in zip(cands, amounts):
        if amt < 0:
            raise ValueError(f"Negative allocation {amt} for ({cand.opt.ad_id}, {cand.opt.scope_id}).")
        if amt == 0:
            continue
        selected_count += 1
        if cand.is_indivisible and cand.quote_usd is not None and amt != cand.quote_usd:
            raise ValueError(
                f"Indivisible option ({cand.opt.ad_id}, {cand.opt.scope_id}) allocated ${amt} != quote ${cand.quote_usd}."
            )
        if cand.ad_cap is not None and amt > cand.ad_cap + 1e-9:
            raise ValueError(
                f"Option ({cand.opt.ad_id}, {cand.opt.scope_id}) allocation ${amt} exceeds ad cap ${cand.ad_cap}."
            )
        if cand.capacity_cap_exact is not None and amt > cand.capacity_cap_exact + 1e-9:
            raise ValueError(
                f"Option ({cand.opt.ad_id}, {cand.opt.scope_id}) allocation ${amt} exceeds capacity cap ${cand.capacity_cap_exact:.2f}."
            )
        sid = cand.opt.scope_id
        scope_totals[sid] = scope_totals.get(sid, 0) + amt
        if cand.scope_cap is not None:
            scope_caps[sid] = cand.scope_cap

    for sid, stot in scope_totals.items():
        if sid in scope_caps and stot > scope_caps[sid] + 1e-9:
            raise ValueError(f"Scope {sid} total ${stot} exceeds scope cap ${scope_caps[sid]}.")

    if spec.max_selected_options is not None and selected_count > spec.max_selected_options:
        raise ValueError(
            f"Selected {selected_count} options exceeding max_selected_options={spec.max_selected_options}."
        )


def compute_sensitivity(
    snapshot: Snapshot,
    result: SolverResult,
    spec: ConstraintSpec | None = None,
) -> list[str]:
    """Summarize pending options, Wilson/1-event secondary sensitivity, and binding cap headroom."""
    spec = spec or ConstraintSpec()
    req = snapshot.request
    scope_map = {sc.scope_id: sc for sc in snapshot.scopes}
    funded_map = {(a.ad_variant_id, a.scope.scope_id): a.allocation_usd for a in result.allocations}
    notes: list[str] = []

    # Determine worst funded primary rate for pending comparisons
    funded_rates: list[float] = []
    for opt in snapshot.options:
        if (opt.ad_id, opt.scope_id) not in funded_map:
            continue
        if opt.outcome.value and opt.spend_usd > 0:
            r = opt.outcome.value / opt.spend_usd
            if req.objective == "net_value":
                ov = resolve_outcome_value_usd(opt, req, spec)
                if ov is not None:
                    unit_net = ov - float(req.incentive_cost_usd or 0.0)
                    funded_rates.append(r * unit_net - 1.0)
            else:
                funded_rates.append(r)
    marginal_rate = min(funded_rates) if funded_rates else None

    sorted_opts = sorted(snapshot.options, key=lambda o: (o.ad_id, o.scope_id))
    for opt in sorted_opts:
        if opt.ad_source != "campaign" or not opt.eligible:
            continue
        sc = scope_map.get(opt.scope_id)
        if sc is not None and sc.eligible is False:
            continue

        # 1. Pending option sensitivity
        out_pend = opt.outcome.status == "pending"
        sec_pend = opt.secondary.status == "pending"
        if out_pend or sec_pend:
            reasons: list[str] = []
            if out_pend:
                reasons.append(f"outcome pending (settles_on={opt.outcome.settles_on or 'unknown'})")
            if sec_pend:
                reasons.append(f"secondary {opt.secondary.metric} pending (settles_on={opt.secondary.settles_on or 'unknown'})")

            extra = ""
            if not out_pend and opt.outcome.status == "confirmed" and opt.outcome.value and opt.outcome.value > 0 and opt.spend_usd > 0:
                rate = opt.outcome.value / opt.spend_usd
                if req.objective == "cost_per_outcome":
                    cpo = opt.spend_usd / opt.outcome.value
                    if result.unallocated_budget_usd >= 1.0 or (marginal_rate is not None and rate > marginal_rate):
                        extra = f" At ${cpo:.2f}/outcome, confirming {opt.secondary.operator} {opt.secondary.limit_pct}% would make it fundable."
                    else:
                        extra = f" At ${cpo:.2f}/outcome, it would remain behind current funded options even if confirmed."
                elif req.objective == "net_value":
                    ov = resolve_outcome_value_usd(opt, req, spec)
                    if ov is not None:
                        margin = rate * (ov - float(req.incentive_cost_usd or 0.0)) - 1.0
                        if margin > 0 and (result.unallocated_budget_usd >= 1.0 or (marginal_rate is not None and margin > marginal_rate)):
                            extra = f" At +${margin:.2f}/$1 spend, confirming {opt.secondary.operator} {opt.secondary.limit_pct}% would make it fundable."
            elif out_pend and req.objective == "cost_per_outcome" and marginal_rate is not None and marginal_rate > 0:
                needed_cpo = 1.0 / marginal_rate
                needed_outcomes = math.ceil(opt.spend_usd / needed_cpo)
                extra = f" Needs <= ${needed_cpo:.2f}/outcome (>= {needed_outcomes} outcomes on ${opt.spend_usd:.0f} spend) to beat marginal funded option."

            notes.append(f"Pending ({opt.ad_id}, {opt.scope_id}): {', '.join(reasons)}.{extra}")
            continue

        # 2. Wilson 95% CI & 1-event flip sensitivity for confirmed options
        num = opt.secondary.numerator
        den = opt.secondary.denominator
        if opt.secondary.status == "confirmed" and num is not None and den is not None and den > 0:
            is_funded = (opt.ad_id, opt.scope_id) in funded_map
            ci = wilson_interval(num, den)
            op = opt.secondary.operator
            lim = opt.secondary.limit_pct
            ci_crosses = False
            if ci is not None:
                if op in ("<=", "<") and opt.secondary.meets_limit is True and ci[1] > lim:
                    ci_crosses = True
                elif op in (">=", ">") and opt.secondary.meets_limit is True and ci[0] < lim:
                    ci_crosses = True

            # Compute 1-event worst-case shift
            if op in ("<=", "<"):
                shifted = round(100.0 * (num + 1) / (den + 1), 2)
                flips = (shifted > lim) if op == "<=" else (shifted >= lim)
            else:
                shifted = round(100.0 * num / (den + 1), 2)
                flips = (shifted < lim) if op == ">=" else (shifted <= lim)

            if is_funded and (ci_crosses or flips):
                ci_txt = f"95% Wilson CI [{ci[0]:.2f}%, {ci[1]:.2f}%]" if ci else ""
                cur_rate = (
                    opt.secondary.value_pct
                    if opt.secondary.value_pct is not None
                    else (round(100.0 * float(num) / float(den), 2) if den > 0 else None)
                )
                cur_txt = f"{cur_rate:.2f}%" if cur_rate is not None else "N/A"
                flip_txt = f"1 additional event shifts rate from {cur_txt} to {shifted:.2f}% (limit {op} {lim}%)."
                notes.append(f"Sensitivity ({opt.ad_id}, {opt.scope_id}): {ci_txt}; {flip_txt}".strip())

    # 3. Binding cap headroom when budget remains unallocated
    if result.unallocated_budget_usd >= 1.0:
        for det in result.details:
            if det.reason_code in ("capacity_bound", "scope_bound") or "ad_max_usd" in det.binding_constraint:
                notes.append(
                    f"Cap headroom ({det.ad_variant_id}, {det.scope_id}): funded ${det.allocation_usd:.0f} "
                    f"bounded by {det.binding_constraint}; ${result.unallocated_budget_usd:.0f} budget remains unallocated."
                )

    return notes


def solve(snapshot: Snapshot, spec: ConstraintSpec | None = None) -> SolverResult:
    """Solve for optimal whole-dollar spend allocation using scipy.optimize.milp."""
    spec = spec or ConstraintSpec()
    req = snapshot.request
    budget_usd = float(req.budget_usd)
    budget_floor = max(0, math.floor(budget_usd + 1e-9))

    cands = _build_candidates(snapshot, spec)
    if not cands or budget_floor <= 0:
        empty_res = SolverResult(
            allocations=[],
            details=[],
            unallocated_budget_usd=round(budget_usd, 2),
            objective_value=0.0,
            sensitivity_notes=[],
        )
        empty_res.sensitivity_notes = compute_sensitivity(snapshot, empty_res, spec)
        return empty_res

    m = len(cands)
    use_binaries = any(c.is_indivisible for c in cands) or (spec.max_selected_options is not None)
    num_vars = (2 * m) if use_binaries else m

    c_vec = np.zeros(num_vars, dtype=float)
    integrality = np.ones(num_vars, dtype=int)
    lb = np.zeros(num_vars, dtype=float)
    ub = np.zeros(num_vars, dtype=float)

    for i, cand in enumerate(cands):
        ub[i] = float(cand.ub_usd)
        tie = 1e-10 * cand.sec_tiebreak + 1e-12 * float(m - i)
        if cand.is_indivisible:
            # Objective lives on binary y_i = var[m + i]
            c_vec[m + i] = -(cand.fixed_obj + tie)
        else:
            c_vec[i] = -(cand.primary_rate + tie)
        if use_binaries:
            ub[m + i] = 1.0

    rows: list[np.ndarray] = []
    row_lb: list[float] = []
    row_ub: list[float] = []

    # 1. Total budget constraint: sum x_i <= budget_floor
    b_row = np.zeros(num_vars, dtype=float)
    b_row[:m] = 1.0
    rows.append(b_row)
    row_lb.append(-np.inf)
    row_ub.append(float(budget_floor))

    # 2. Per-scope shared cap constraints
    scope_ids = sorted({c.opt.scope_id for c in cands if c.scope_cap is not None})
    for sid in scope_ids:
        cap_val = next(c.scope_cap for c in cands if c.opt.scope_id == sid and c.scope_cap is not None)
        assert cap_val is not None
        cap_floor = max(0, math.floor(cap_val + 1e-9))
        s_row = np.zeros(num_vars, dtype=float)
        for i, cand in enumerate(cands):
            if cand.opt.scope_id == sid:
                s_row[i] = 1.0
        rows.append(s_row)
        row_lb.append(-np.inf)
        row_ub.append(float(cap_floor))

    # 3. Indivisible & binary linking constraints
    if use_binaries:
        for i, cand in enumerate(cands):
            link = np.zeros(num_vars, dtype=float)
            if cand.is_indivisible:
                assert cand.quote_usd is not None
                link[i] = 1.0
                link[m + i] = -float(cand.quote_usd)
                rows.append(link)
                row_lb.append(0.0)
                row_ub.append(0.0)
            else:
                link[i] = 1.0
                link[m + i] = -float(cand.ub_usd)
                rows.append(link)
                row_lb.append(-np.inf)
                row_ub.append(0.0)

        if spec.max_selected_options is not None:
            sel_row = np.zeros(num_vars, dtype=float)
            sel_row[m:] = 1.0
            rows.append(sel_row)
            row_lb.append(-np.inf)
            row_ub.append(float(spec.max_selected_options))

    A = np.vstack(rows)
    constraints = LinearConstraint(A, np.array(row_lb, dtype=float), np.array(row_ub, dtype=float))
    milp_res = milp(
        c=c_vec,
        integrality=integrality,
        bounds=Bounds(lb, ub),
        constraints=constraints,
        options={"mip_rel_gap": 0.0},
    )
    if not milp_res.success or milp_res.x is None:
        raise RuntimeError(f"MILP failed for case {req.case_id}: {milp_res.message}")

    amounts = [max(0, int(round(float(milp_res.x[i])))) for i in range(m)]
    _verify_solution(snapshot, spec, cands, amounts)

    total_spend = sum(amounts)
    scope_totals: dict[str, int] = {}
    for cand, amt in zip(cands, amounts):
        if amt > 0:
            scope_totals[cand.opt.scope_id] = scope_totals.get(cand.opt.scope_id, 0) + amt

    allocations: list[AllocationLine] = []
    details: list[SolverAllocationDetail] = []
    obj_total = 0.0

    for cand, amt in zip(cands, amounts):
        if amt <= 0:
            continue
        if cand.is_indivisible:
            obj_total += cand.fixed_obj
        else:
            obj_total += cand.primary_rate * float(amt)

        reason_code, binding = _classify_binding(
            cand=cand,
            amt=amt,
            scope_total=scope_totals[cand.opt.scope_id],
            total_spend=total_spend,
            budget_floor=budget_floor,
            objective=req.objective,
        )
        allocations.append(
            AllocationLine(
                ad_variant_id=cand.opt.ad_id,
                scope=ScopeRef(scope_id=cand.opt.scope_id),
                allocation_usd=float(amt),
            )
        )
        details.append(
            SolverAllocationDetail(
                ad_variant_id=cand.opt.ad_id,
                scope_id=cand.opt.scope_id,
                allocation_usd=float(amt),
                reason_code=reason_code,
                binding_constraint=binding,
            )
        )

    unallocated = round(budget_usd - float(total_spend), 2)
    result = SolverResult(
        allocations=allocations,
        details=details,
        unallocated_budget_usd=unallocated,
        objective_value=round(obj_total, 4),
        sensitivity_notes=[],
    )
    result.sensitivity_notes = compute_sensitivity(snapshot, result, spec)
    return result
