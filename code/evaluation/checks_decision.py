"""Decision layer checks for Mizan evaluator.

Verifies:
1. Plan case_id matches Snapshot request.
2. Budget reconciliation (sum(allocations) + unallocated == budget_usd), unallocated >= 0, allocations >= 0.
3. Every funded placement is an eligible campaign option (never a peer ad, never ineligible scope/option).
4. Every funded placement has confirmed primary outcome (> 0 for cost_per_outcome) and confirmed secondary
   metric with meets_limit == True.
5. Scope caps, ad caps, capacity caps, and ConstraintSpec bounds (if provided) are satisfied.
6. Objective fit against deterministic solver optimum (warn on material suboptimality or negative net value).
7. Degraded mode flagging (WARN when degraded=True).
"""

from __future__ import annotations

from collections import defaultdict
import math
from pathlib import Path
from typing import Optional

from mizan import solver, validators
from mizan.metrics import resolve_outcome_value_usd
from mizan.schemas import ConstraintSpec, OptionStats, Plan, Snapshot

from evaluation.common import LayerResult, combine_layer_status

BUDGET_TOLERANCE_USD = validators.BUDGET_TOLERANCE_USD


def _compute_plan_objective(
    plan: Plan,
    snapshot: Snapshot,
    spec: ConstraintSpec | None,
) -> Optional[float]:
    """Compute achieved objective value matching solver.solve() for funded allocations."""
    req = snapshot.request
    opt_map = {(o.ad_id, o.scope_id): o for o in snapshot.options}
    used_spec = spec or ConstraintSpec()
    total_obj = 0.0
    for alloc in plan.allocations:
        amt = float(alloc.allocation_usd)
        if amt <= 0:
            continue
        opt = opt_map.get((alloc.ad_variant_id, alloc.scope.scope_id))
        if opt is None or opt.spend_usd <= 0 or not opt.outcome.value or opt.outcome.value <= 0:
            return None
        hist_rate = float(opt.outcome.value) / float(opt.spend_usd)
        is_indiv = solver._is_indivisible_option(opt, used_spec)

        if req.objective in ("cost_per_outcome", "max_confirmed_outcomes"):
            if is_indiv:
                proj_outcomes = math.floor(amt * hist_rate + 1e-9)
                if req.objective == "cost_per_outcome" and used_spec.max_selected_options == 1 and not used_spec.floor_projected_outcomes:
                    total_obj += hist_rate
                elif req.objective == "max_confirmed_outcomes" or used_spec.floor_projected_outcomes:
                    total_obj += float(proj_outcomes)
                else:
                    total_obj += amt * hist_rate
            else:
                total_obj += amt * hist_rate
        elif req.objective == "net_value":
            ov = resolve_outcome_value_usd(opt, req, used_spec)
            if ov is None:
                return None
            unit_net = float(ov) - float(req.incentive_cost_usd or 0.0)
            if is_indiv:
                proj_outcomes = math.floor(amt * hist_rate + 1e-9)
                total_obj += float(proj_outcomes) * unit_net - amt
            else:
                total_obj += amt * (hist_rate * unit_net - 1.0)
    return round(total_obj, 4)


def _check_indivisible_quotes(
    plan: Plan,
    snapshot: Snapshot,
    spec: ConstraintSpec | None,
    option_map: dict[tuple[str, str], OptionStats],
    scope_map: dict[str, object],
    errors: list[str],
) -> None:
    """Reject partial allocations on indivisible options (must equal full required quote)."""
    used_spec = spec or ConstraintSpec()
    req = snapshot.request
    budget_floor = max(0, math.floor(float(req.budget_usd) + 1e-9))

    for alloc in plan.allocations:
        amt = float(alloc.allocation_usd)
        if amt <= 0:
            continue
        opt = option_map.get((alloc.ad_variant_id, alloc.scope.scope_id))
        if opt is None:
            continue
        if not solver._is_indivisible_option(opt, used_spec):
            continue

        ad_cap = solver._effective_ad_cap(opt, used_spec)
        scope_cap = solver._effective_scope_cap(opt.scope_id, scope_map, snapshot.options, used_spec)  # type: ignore[arg-type]
        ub = budget_floor
        if ad_cap is not None:
            ub = min(ub, max(0, math.floor(float(ad_cap) + 1e-9)))
        if scope_cap is not None:
            ub = min(ub, max(0, math.floor(float(scope_cap) + 1e-9)))
        if opt.caps.capacity_units is not None:
            if opt.caps.capacity_units <= 0:
                ub = 0
            elif opt.outcome.value and opt.outcome.value > 0:
                cap_exact = float(opt.caps.capacity_units) * (float(opt.spend_usd) / float(opt.outcome.value))
                ub = min(ub, max(0, math.floor(cap_exact + 1e-9)))

        raw_quote = (
            float(ad_cap)
            if ad_cap is not None
            else (float(req.budget_usd) if used_spec.reserve_full_budget else float(ub))
        )
        q_int = round(raw_quote)
        if abs(raw_quote - q_int) > 1e-6 or q_int <= 0 or q_int > ub:
            errors.append(
                f"Indivisible option ({opt.ad_id}, {opt.scope_id}) has infeasible quote ${raw_quote:.2f} (ub=${ub})."
            )
        elif abs(amt - float(q_int)) > BUDGET_TOLERANCE_USD:
            errors.append(
                f"Indivisible option ({opt.ad_id}, {opt.scope_id}) allocated ${amt:.2f} != required full indivisible quote ${q_int:.2f}."
            )


def evaluate_decision(
    plan: Plan,
    snapshot: Snapshot,
    *,
    spec: ConstraintSpec | None = None,
    dataset_dir: str | Path | None = None,
    check_objective_fit: bool = True,
) -> LayerResult:
    """Run all decision-layer hard-constraint and objective-fit checks."""
    del dataset_dir  # reserved for future extensions
    errors: list[str] = []
    warnings: list[str] = []
    checks_run: list[str] = [
        "case_id_match",
        "budget_reconciliation",
        "eligibility_and_peer_exclusion",
        "confirmed_and_secondary_limit",
        "scope_ad_capacity_caps",
    ]

    if plan.case_id != snapshot.request.case_id:
        errors.append(
            f"Plan case_id {plan.case_id!r} does not match request case_id {snapshot.request.case_id!r}."
        )

    budget_usd = float(snapshot.request.budget_usd)
    if not validators._is_finite(plan.unallocated_budget_usd):
        errors.append(f"unallocated_budget_usd is not finite: {plan.unallocated_budget_usd!r}.")
    elif float(plan.unallocated_budget_usd) < -1e-9:
        errors.append(
            f"unallocated_budget_usd cannot be negative: {plan.unallocated_budget_usd:.2f}."
        )

    total_spend = 0.0
    scope_totals: dict[str, float] = defaultdict(float)
    ad_scope_totals: dict[tuple[str, str], float] = defaultdict(float)
    seen_pairs: set[tuple[str, str]] = set()

    for idx, alloc in enumerate(plan.allocations):
        if not validators._is_finite(alloc.allocation_usd):
            errors.append(
                f"allocations[{idx}] allocation_usd is not finite: {alloc.allocation_usd!r}."
            )
            continue
        amt = float(alloc.allocation_usd)
        if amt < 0:
            errors.append(
                f"allocations[{idx}] ({alloc.ad_variant_id}, {alloc.scope.scope_id}) has negative allocation_usd={amt:.2f}."
            )
        pair = (alloc.ad_variant_id, alloc.scope.scope_id)
        if pair in seen_pairs:
            errors.append(f"Duplicate allocation entry for ({pair[0]}, {pair[1]}).")
        seen_pairs.add(pair)

        total_spend += amt
        scope_totals[alloc.scope.scope_id] += amt
        ad_scope_totals[pair] += amt

    if total_spend > budget_usd + BUDGET_TOLERANCE_USD:
        errors.append(
            f"Total allocated spend ${total_spend:.2f} exceeds budget ${budget_usd:.2f}."
        )

    if validators._is_finite(plan.unallocated_budget_usd):
        reconciled = total_spend + float(plan.unallocated_budget_usd)
        if abs(reconciled - budget_usd) > BUDGET_TOLERANCE_USD:
            errors.append(
                f"Budget reconciliation mismatch: allocations (${total_spend:.2f}) + unallocated (${plan.unallocated_budget_usd:.2f}) = ${reconciled:.2f} != budget ${budget_usd:.2f}."
            )

    option_map: dict[tuple[str, str], OptionStats] = {
        (opt.ad_id, opt.scope_id): opt for opt in snapshot.options
    }
    peer_map: dict[tuple[str, str], OptionStats] = {
        (opt.ad_id, opt.scope_id): opt for opt in snapshot.peer_options
    }
    scope_map = {sc.scope_id: sc for sc in snapshot.scopes}

    for (ad_id, scope_id), amt in ad_scope_totals.items():
        if amt <= 0:
            continue
        opt = option_map.get((ad_id, scope_id))
        if opt is None:
            if (ad_id, scope_id) in peer_map:
                errors.append(
                    f"Funded option ({ad_id}, {scope_id}) is a peer ad; peer ads may never be funded."
                )
            else:
                errors.append(
                    f"Funded option ({ad_id}, {scope_id}) does not exist in campaign snapshot.options."
                )
            continue

        if opt.ad_source != "campaign":
            errors.append(
                f"Funded option ({ad_id}, {scope_id}) has ad_source={opt.ad_source!r}; only 'campaign' ads may be funded."
            )
        if opt.eligible is not True:
            errors.append(
                f"Funded option ({ad_id}, {scope_id}) is ineligible (eligible={opt.eligible!r})."
            )
        if scope_id in scope_map and scope_map[scope_id].eligible is False:
            errors.append(f"Funded scope {scope_id!r} is marked ineligible.")

        if opt.outcome.status != "confirmed":
            errors.append(
                f"Funded option ({ad_id}, {scope_id}) primary outcome status is {opt.outcome.status!r}; must be 'confirmed'."
            )
        if opt.outcome.value is None:
            errors.append(
                f"Funded option ({ad_id}, {scope_id}) has missing primary outcome value."
            )
        elif snapshot.request.objective == "cost_per_outcome" and opt.outcome.value <= 0:
            errors.append(
                f"Funded option ({ad_id}, {scope_id}) has {opt.outcome.value} outcomes; cost_per_outcome requires > 0."
            )

        if opt.secondary.status != "confirmed":
            errors.append(
                f"Funded option ({ad_id}, {scope_id}) secondary status is {opt.secondary.status!r}; must be 'confirmed'."
            )
        if opt.secondary.meets_limit is not True:
            errors.append(
                f"Funded option ({ad_id}, {scope_id}) fails or cannot verify secondary limit (meets_limit={opt.secondary.meets_limit!r})."
            )

        if opt.caps.ad_max_usd is not None and amt > opt.caps.ad_max_usd + BUDGET_TOLERANCE_USD:
            errors.append(
                f"Funded option ({ad_id}, {scope_id}) allocation ${amt:.2f} exceeds ad_max_usd ${opt.caps.ad_max_usd:.2f}."
            )

        if opt.caps.capacity_units is not None:
            if opt.caps.capacity_units <= 0:
                errors.append(
                    f"Funded option ({ad_id}, {scope_id}) allocation ${amt:.2f} exceeds {opt.caps.capacity_units} capacity_units."
                )
            elif opt.outcome.value is not None and opt.outcome.value > 0:
                cpo = opt.spend_usd / opt.outcome.value
                cap_usd = opt.caps.capacity_units * cpo
                if amt > cap_usd + BUDGET_TOLERANCE_USD:
                    errors.append(
                        f"Funded option ({ad_id}, {scope_id}) allocation ${amt:.2f} exceeds capacity cap ${cap_usd:.2f}."
                    )

        if spec is not None:
            pair_key = f"{ad_id}:{scope_id}"
            if scope_id in set(spec.excluded_scopes):
                errors.append(f"Funded scope {scope_id!r} is in ConstraintSpec.excluded_scopes.")
            if ad_id in set(spec.excluded_ads) or pair_key in set(spec.excluded_ads):
                errors.append(f"Funded option ({ad_id}, {scope_id}) is in ConstraintSpec.excluded_ads.")
            if spec.included_scopes is not None and scope_id not in set(spec.included_scopes):
                errors.append(f"Funded scope {scope_id!r} is outside ConstraintSpec.included_scopes.")
            if spec.included_ads is not None and ad_id not in set(spec.included_ads) and pair_key not in set(spec.included_ads):
                errors.append(f"Funded option ({ad_id}, {scope_id}) is outside ConstraintSpec.included_ads.")
            if pair_key in spec.custom_ad_caps and amt > spec.custom_ad_caps[pair_key] + BUDGET_TOLERANCE_USD:
                errors.append(
                    f"Funded option ({ad_id}, {scope_id}) ${amt:.2f} exceeds custom_ad_cap ${spec.custom_ad_caps[pair_key]:.2f}."
                )
            if ad_id in spec.custom_ad_caps and amt > spec.custom_ad_caps[ad_id] + BUDGET_TOLERANCE_USD:
                errors.append(
                    f"Funded option ({ad_id}, {scope_id}) ${amt:.2f} exceeds custom_ad_cap ${spec.custom_ad_caps[ad_id]:.2f}."
                )

    for scope_id, scope_total in scope_totals.items():
        scope_caps: list[float] = []
        if scope_id in scope_map and scope_map[scope_id].max_spend_usd is not None:
            scope_caps.append(float(scope_map[scope_id].max_spend_usd))
        for opt in snapshot.options:
            if opt.scope_id == scope_id and opt.caps.scope_max_usd is not None:
                scope_caps.append(float(opt.caps.scope_max_usd))
        if spec is not None and scope_id in spec.custom_scope_caps:
            scope_caps.append(float(spec.custom_scope_caps[scope_id]))
        if scope_caps:
            cap = min(scope_caps)
            if scope_total > cap + BUDGET_TOLERANCE_USD:
                errors.append(
                    f"Scope {scope_id!r} total allocation ${scope_total:.2f} exceeds scope cap ${cap:.2f}."
                )

    if spec is not None and spec.max_selected_options is not None:
        funded_count = sum(1 for a in plan.allocations if a.allocation_usd > 0)
        if funded_count > spec.max_selected_options:
            errors.append(
                f"Selected {funded_count} funded options exceeding max_selected_options={spec.max_selected_options}."
            )

    checks_run.append("indivisible_quote_enforcement")
    _check_indivisible_quotes(plan, snapshot, spec, option_map, scope_map, errors)

    if snapshot.request.objective == "net_value":
        for (ad_id, scope_id), amt in ad_scope_totals.items():
            if amt <= 0:
                continue
            opt = option_map.get((ad_id, scope_id))
            if opt and opt.spend_usd > 0 and opt.outcome.value and opt.outcome.value > 0:
                ov = resolve_outcome_value_usd(opt, snapshot.request, spec)
                if ov is not None:
                    unit_net = float(ov) - float(snapshot.request.incentive_cost_usd or 0.0)
                    margin = (float(opt.outcome.value) / float(opt.spend_usd)) * unit_net - 1.0
                    if margin < -1e-6:
                        errors.append(
                            f"Funded option ({ad_id}, {scope_id}) has negative net value margin ({margin:.4f}/$)."
                        )

    opt_obj: Optional[float] = None
    plan_obj: Optional[float] = None
    if check_objective_fit and not errors:
        checks_run.append("objective_fit")
        optimal = solver.solve(snapshot, spec)
        opt_obj = optimal.objective_value
        plan_obj = _compute_plan_objective(plan, snapshot, spec)
        if opt_obj is not None and plan_obj is not None and opt_obj > 1e-6:
            ratio = plan_obj / opt_obj
            if ratio < 0.99 - 1e-6:
                warnings.append(
                    f"Objective value {plan_obj:.2f} is below solver optimum {opt_obj:.2f} (ratio={ratio:.3f})."
                )
        elif opt_obj is not None and opt_obj > 0.5 and total_spend <= BUDGET_TOLERANCE_USD:
            warnings.append(
                f"Allocated $0.00 while solver found positive-value allocation (opt_obj={opt_obj:.2f})."
            )

    checks_run.append("degraded_flag_reporting")
    if plan.degraded:
        warnings.append(
            f"Plan flagged degraded=True ({plan.degraded_reason or 'unspecified'})."
        )

    status = combine_layer_status(errors, warnings)
    return LayerResult(
        layer="decision",
        status=status,
        errors=errors,
        warnings=warnings,
        checks_run=checks_run,
        details={
            "total_allocated_usd": round(total_spend, 2),
            "unallocated_budget_usd": round(float(plan.unallocated_budget_usd), 2),
            "budget_usd": round(budget_usd, 2),
            "plan_objective": plan_obj,
            "solver_optimum": opt_obj,
            "degraded": plan.degraded,
        },
    )
