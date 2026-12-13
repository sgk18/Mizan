"""Deterministic hard-constraint and schema validators shared by agent and evaluator."""

from __future__ import annotations

import csv
import io
import json
import math
import re
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

from pydantic import ValidationError

from mizan.schemas import (
    AllocationLine,
    ComparisonEntry,
    ConstraintSpec,
    CreativeRecommendation,
    DecisionMetricEntry,
    EvidenceRef,
    OptionStats,
    Plan,
    Snapshot,
    SolverResult,
)


EXPECTED_HEADER: tuple[str, ...] = (
    "case_id",
    "allocations_json",
    "unallocated_budget_usd",
    "decision_metrics_json",
    "creative_recommendations_json",
    "comparisons_json",
    "evidence_refs_json",
    "rationale",
)

JSON_COLUMNS: tuple[str, ...] = (
    "allocations_json",
    "decision_metrics_json",
    "creative_recommendations_json",
    "comparisons_json",
    "evidence_refs_json",
)

_ROW_MODEL_MAP = {
    "allocations_json": AllocationLine,
    "decision_metrics_json": DecisionMetricEntry,
    "creative_recommendations_json": CreativeRecommendation,
    "comparisons_json": ComparisonEntry,
    "evidence_refs_json": EvidenceRef,
}

BUDGET_TOLERANCE_USD = 0.01
METRIC_TOLERANCE = 0.05

_ZERO_ALLOC_PHRASES_RE = re.compile(
    r"\b(?:no\s+allocation|zero\s+allocation|allocate\s+nothing|hold\s+all\s+spend|spend\s+\$0(?:\.00)?|\$0(?:\.00)?\s+allocated)\b",
    re.IGNORECASE,
)
_FULL_ALLOC_PHRASES_RE = re.compile(
    r"\b(?:fully\s+allocated|full\s+budget\s+allocated)\b",
    re.IGNORECASE,
)
_ZERO_UNALLOC_PHRASES_RE = re.compile(
    r"(?:\b(?:no|zero|nothing)\s+(?:left\s+)?unallocated\b|\$0(?:\.00)?\s+(?:left\s+)?unallocated\b|\bunallocated(?:\s+budget)?\s+(?:is|of|:)?\s*\$0(?:\.00)?\b)",
    re.IGNORECASE,
)
_UNALLOC_AMOUNT_RES = (
    re.compile(
        r"(?:leaves?|leaving|remaining|with)\s+\$([\d,]+(?:\.\d+)?)\s+unallocated\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\bunallocated(?:\s+budget)?(?:\s+(?:is|of|remains?|:))?\s*\$([\d,]+(?:\.\d+)?)",
        re.IGNORECASE,
    ),
    re.compile(
        r"\$([\d,]+(?:\.\d+)?)\s+(?:left\s+)?unallocated\b",
        re.IGNORECASE,
    ),
)
_TOTAL_ALLOC_AMOUNT_RE = re.compile(
    r"\b(?:total\s+allocation|allocating\s+in\s+total|allocate\s+in\s+total|total\s+allocated)(?:\s+(?:is|of|:))?\s*\$([\d,]+(?:\.\d+)?)",
    re.IGNORECASE,
)


@dataclass
class ValidationResult:
    ok: bool
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)


def _is_finite(val: float) -> bool:
    return isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(float(val))


def _parse_money(raw: str) -> Optional[float]:
    try:
        val = float(raw.replace(",", ""))
    except ValueError:
        return None
    return val if math.isfinite(val) else None


def _collect_valid_source_ids(snapshot: Snapshot) -> set[str]:
    ids: set[str] = set()

    def _add(val: Optional[str]) -> None:
        if val and val.strip():
            ids.add(val.strip())

    for s in snapshot.all_source_ids:
        _add(s)

    _add(snapshot.request.case_id)
    _add(snapshot.request.campaign_id)
    if snapshot.brief is not None:
        _add(snapshot.brief.campaign_id)

    for sc in snapshot.scopes:
        _add(sc.scope_id)

    for opt in (*snapshot.options, *snapshot.peer_options):
        _add(opt.ad_id)
        _add(opt.scope_id)
        for s in opt.source_ids:
            _add(s)
        for s in opt.outcome.report_ids:
            _add(s)
        for s in opt.secondary.report_ids:
            _add(s)
        for s in opt.caps.ad_limit_ids:
            _add(s)
        for d in opt.deliveries:
            _add(d.delivery_id)
            _add(d.outcome_report_id)
            _add(d.secondary_report_id)

    for ab in snapshot.ab_tests:
        _add(ab.comparison_id)
        for arm in ab.arms:
            _add(arm.arm_id)
            for s in arm.report_ids:
                _add(s)
            for s in arm.delivery_ids:
                _add(s)
            for s in arm.ad_ids:
                _add(s)
            for s in arm.scope_ids:
                _add(s)

    for vs in snapshot.video_segments:
        _add(vs.segment_report_id)
        _add(vs.delivery_id)
        _add(vs.ad_id)
        _add(vs.scope_id)

    return ids


def _check_rationale(
    plan: Plan,
    total_spend: float,
    strict_rationale_ids: bool,
    errors: list[str],
    warnings: list[str],
) -> None:
    rationale = (plan.rationale or "").strip()
    if not rationale:
        errors.append("Rationale must be non-empty.")
        return

    funded = [a for a in plan.allocations if a.allocation_usd > 0]
    if funded:
        missing_ads = sorted({a.ad_variant_id for a in funded if a.ad_variant_id not in rationale})
        missing_scopes = sorted({a.scope.scope_id for a in funded if a.scope.scope_id not in rationale})
        if missing_ads or missing_scopes:
            parts: list[str] = []
            if missing_ads:
                parts.append(f"ad_ids={missing_ads}")
            if missing_scopes:
                parts.append(f"scope_ids={missing_scopes}")
            msg = f"Rationale does not explicitly mention funded {', '.join(parts)}."
            if strict_rationale_ids:
                errors.append(msg)
            else:
                warnings.append(msg)

    if total_spend > BUDGET_TOLERANCE_USD and _ZERO_ALLOC_PHRASES_RE.search(rationale):
        errors.append(
            f"Rationale claims no/zero allocation while total allocated spend is ${total_spend:.2f}."
        )

    if total_spend <= BUDGET_TOLERANCE_USD and _FULL_ALLOC_PHRASES_RE.search(rationale):
        errors.append("Rationale claims full budget allocation while total allocated spend is $0.00.")

    if plan.unallocated_budget_usd > BUDGET_TOLERANCE_USD and _ZERO_UNALLOC_PHRASES_RE.search(rationale):
        errors.append(
            f"Rationale claims $0/no unallocated budget while unallocated_budget_usd is ${plan.unallocated_budget_usd:.2f}."
        )

    for pat in _UNALLOC_AMOUNT_RES:
        for m in pat.finditer(rationale):
            val = _parse_money(m.group(1))
            if val is not None and abs(val - plan.unallocated_budget_usd) > BUDGET_TOLERANCE_USD:
                errors.append(
                    f"Rationale states unallocated amount ${val:.2f}, contradicting unallocated_budget_usd=${plan.unallocated_budget_usd:.2f}."
                )

    for m in _TOTAL_ALLOC_AMOUNT_RE.finditer(rationale):
        val = _parse_money(m.group(1))
        if val is not None and abs(val - total_spend) > BUDGET_TOLERANCE_USD:
            errors.append(
                f"Rationale states total allocated amount ${val:.2f}, contradicting sum(allocation_usd)=${total_spend:.2f}."
            )


def _check_decision_metrics(
    plan: Plan,
    snapshot: Snapshot,
    option_map: dict[tuple[str, str], OptionStats],
    peer_map: dict[tuple[str, str], OptionStats],
    errors: list[str],
) -> None:
    objective = snapshot.request.objective
    for idx, entry in enumerate(plan.decision_metrics):
        pair = (entry.ad_variant_id, entry.scope.scope_id)
        opt = option_map.get(pair)
        if opt is None:
            if pair in peer_map:
                errors.append(
                    f"decision_metrics[{idx}] ({pair[0]}, {pair[1]}) references a peer option; only campaign options are allowed."
                )
            else:
                errors.append(
                    f"decision_metrics[{idx}] ({pair[0]}, {pair[1]}) does not exist in snapshot.options."
                )
            continue

        if opt.ad_source != "campaign":
            errors.append(
                f"decision_metrics[{idx}] ({pair[0]}, {pair[1]}) has ad_source={opt.ad_source!r}; only 'campaign' options are allowed."
            )

        if opt.outcome.status in ("confirmed", "pending"):
            is_zero_cpo = (
                objective == "cost_per_outcome"
                and opt.outcome.status == "confirmed"
                and opt.outcome.value == 0
            )
            is_unresolved_net_value = (
                objective == "net_value"
                and opt.outcome.status == "confirmed"
                and snapshot.request.outcome_value_usd is None
                and entry.primary.status == "unavailable"
                and entry.primary.value is None
            )
            if is_zero_cpo:
                if entry.primary.status != "unavailable":
                    errors.append(
                        f"decision_metrics[{idx}] ({pair[0]}, {pair[1]}) primary.status is {entry.primary.status!r}, expected 'unavailable' when outcome.value=0 under cost_per_outcome."
                    )
                if entry.primary.value is not None:
                    errors.append(
                        f"decision_metrics[{idx}] ({pair[0]}, {pair[1]}) reports primary.value={entry.primary.value!r} when outcome.value=0 under cost_per_outcome."
                    )
            elif not is_unresolved_net_value and entry.primary.status != opt.outcome.status:
                errors.append(
                    f"decision_metrics[{idx}] ({pair[0]}, {pair[1]}) primary.status is {entry.primary.status!r}, expected {opt.outcome.status!r}."
                )

        if opt.secondary.status in ("confirmed", "pending"):
            if entry.secondary.status != opt.secondary.status:
                errors.append(
                    f"decision_metrics[{idx}] ({pair[0]}, {pair[1]}) secondary.status is {entry.secondary.status!r}, expected {opt.secondary.status!r}."
                )
            if entry.secondary.meets_limit != opt.secondary.meets_limit:
                errors.append(
                    f"decision_metrics[{idx}] ({pair[0]}, {pair[1]}) secondary.meets_limit is {entry.secondary.meets_limit!r}, expected {opt.secondary.meets_limit!r}."
                )

        if (
            opt.outcome.status == "confirmed"
            and entry.primary.status == "confirmed"
            and opt.outcome.value is not None
        ):
            expected_primary: Optional[float] = None
            if objective == "cost_per_outcome":
                if opt.outcome.value > 0:
                    expected_primary = opt.spend_usd / opt.outcome.value
                elif entry.primary.value is not None:
                    errors.append(
                        f"decision_metrics[{idx}] ({pair[0]}, {pair[1]}) reports primary.value={entry.primary.value!r} when outcome.value=0."
                    )
            elif objective == "max_confirmed_outcomes":
                expected_primary = float(opt.outcome.value)
            elif objective == "net_value" and snapshot.request.outcome_value_usd is not None:
                incentive = snapshot.request.incentive_cost_usd or 0.0
                expected_primary = (
                    opt.outcome.value * (snapshot.request.outcome_value_usd - incentive)
                    - opt.spend_usd
                )

            if expected_primary is not None:
                if entry.primary.value is None:
                    errors.append(
                        f"decision_metrics[{idx}] ({pair[0]}, {pair[1]}) confirmed primary.value is missing (expected {expected_primary:.2f})."
                    )
                elif abs(float(entry.primary.value) - expected_primary) > METRIC_TOLERANCE:
                    errors.append(
                        f"decision_metrics[{idx}] ({pair[0]}, {pair[1]}) primary.value={entry.primary.value} differs from snapshot {expected_primary:.2f}."
                    )

        if opt.secondary.status == "confirmed" and entry.secondary.status == "confirmed":
            expected_sec: Optional[float] = None
            if (
                opt.secondary.numerator is not None
                and opt.secondary.denominator is not None
                and opt.secondary.denominator > 0
            ):
                expected_sec = round(100.0 * opt.secondary.numerator / opt.secondary.denominator, 2)
            elif opt.secondary.value_pct is not None:
                expected_sec = float(opt.secondary.value_pct)

            if expected_sec is not None:
                if entry.secondary.value is None:
                    errors.append(
                        f"decision_metrics[{idx}] ({pair[0]}, {pair[1]}) confirmed secondary.value is missing (expected {expected_sec:.2f})."
                    )
                elif abs(float(entry.secondary.value) - expected_sec) > METRIC_TOLERANCE:
                    errors.append(
                        f"decision_metrics[{idx}] ({pair[0]}, {pair[1]}) secondary.value={entry.secondary.value} differs from snapshot {expected_sec:.2f}."
                    )


def _check_comparisons(
    plan: Plan,
    snapshot: Snapshot,
    errors: list[str],
    *,
    solver_res: SolverResult | None = None,
    spec: ConstraintSpec | None = None,
    dataset_dir: str | Path | None = None,
) -> None:
    from mizan.analysis.test_design import design_proposed_test, validate_test_design_arithmetic

    valid_comp_ids = {ab.comparison_id for ab in snapshot.ab_tests}
    used_solver = solver_res or SolverResult(
        allocations=list(plan.allocations),
        unallocated_budget_usd=float(plan.unallocated_budget_usd),
    )
    for idx, comp in enumerate(plan.comparisons):
        if comp.status == "analyzed":
            if not comp.comparison_id or comp.comparison_id not in valid_comp_ids:
                errors.append(
                    f"comparisons[{idx}] analyzed comparison_id {comp.comparison_id!r} not found in snapshot.ab_tests."
                )
        elif comp.status == "proposed":
            if comp.available_for_test_usd is not None:
                if abs(float(comp.available_for_test_usd) - float(plan.unallocated_budget_usd)) > BUDGET_TOLERANCE_USD:
                    errors.append(
                        f"comparisons[{idx}] available_for_test_usd=${comp.available_for_test_usd:.2f} does not match unallocated_budget_usd=${plan.unallocated_budget_usd:.2f}."
                    )
            if comp.estimated_cost_usd is not None and comp.fits_budget is not None:
                avail = (
                    float(comp.available_for_test_usd)
                    if comp.available_for_test_usd is not None
                    else float(plan.unallocated_budget_usd)
                )
                expected_fits = float(comp.estimated_cost_usd) <= avail + BUDGET_TOLERANCE_USD
                if comp.fits_budget != expected_fits:
                    errors.append(
                        f"comparisons[{idx}] fits_budget={comp.fits_budget!r} contradicts estimated_cost_usd=${comp.estimated_cost_usd:.2f} vs available=${avail:.2f}."
                    )
            if spec is not None or "two-proportion" in (comp.decision_rule or "").lower():
                design = design_proposed_test(comp, snapshot, used_solver, spec, dataset_dir=dataset_dir)
                errors.extend(
                    validate_test_design_arithmetic(
                        comp,
                        design,
                        snapshot,
                        used_solver,
                        spec,
                        enforce_explicit_pricing_rule=(spec is not None),
                    )
                )


def check(
    plan: Plan,
    snapshot: Snapshot,
    *,
    strict_rationale_ids: bool = False,
    spec: ConstraintSpec | None = None,
    dataset_dir: str | Path | None = None,
) -> ValidationResult:
    """Run all hard-constraint checks on a Plan against its Snapshot."""
    errors: list[str] = []
    warnings: list[str] = []

    if plan.case_id != snapshot.request.case_id:
        errors.append(
            f"Plan case_id {plan.case_id!r} does not match snapshot request case_id {snapshot.request.case_id!r}."
        )

    budget_usd = float(snapshot.request.budget_usd)
    if not _is_finite(plan.unallocated_budget_usd):
        errors.append(f"unallocated_budget_usd is not finite: {plan.unallocated_budget_usd!r}.")
    elif plan.unallocated_budget_usd < -1e-9:
        errors.append(f"unallocated_budget_usd cannot be negative: {plan.unallocated_budget_usd:.2f}.")

    total_spend = 0.0
    scope_totals: dict[str, float] = defaultdict(float)
    ad_scope_totals: dict[tuple[str, str], float] = defaultdict(float)
    seen_pairs: set[tuple[str, str]] = set()

    for idx, alloc in enumerate(plan.allocations):
        if not _is_finite(alloc.allocation_usd):
            errors.append(f"allocations[{idx}] allocation_usd is not finite: {alloc.allocation_usd!r}.")
            continue
        if alloc.allocation_usd < 0:
            errors.append(
                f"allocations[{idx}] ({alloc.ad_variant_id}, {alloc.scope.scope_id}) has negative allocation_usd={alloc.allocation_usd:.2f}."
            )
        pair = (alloc.ad_variant_id, alloc.scope.scope_id)
        if pair in seen_pairs:
            errors.append(f"Duplicate allocation entry for ({pair[0]}, {pair[1]}).")
        seen_pairs.add(pair)

        amt = float(alloc.allocation_usd)
        total_spend += amt
        scope_totals[alloc.scope.scope_id] += amt
        ad_scope_totals[pair] += amt

    if total_spend > budget_usd + BUDGET_TOLERANCE_USD:
        errors.append(
            f"Total allocated spend ${total_spend:.2f} exceeds request budget ${budget_usd:.2f}."
        )

    if _is_finite(plan.unallocated_budget_usd):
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
        opt = option_map.get((ad_id, scope_id))
        if opt is None:
            if (ad_id, scope_id) in peer_map:
                errors.append(
                    f"Funded option ({ad_id}, {scope_id}) is a peer ad (present in peer_options, not campaign options)."
                )
            else:
                errors.append(
                    f"Funded option ({ad_id}, {scope_id}) does not exist in snapshot.options."
                )
            continue

        if opt.ad_source != "campaign":
            errors.append(
                f"Funded option ({ad_id}, {scope_id}) has ad_source={opt.ad_source!r}; only 'campaign' ads may be funded."
            )
        if opt.eligible is not True:
            errors.append(f"Funded option ({ad_id}, {scope_id}) is ineligible (eligible={opt.eligible!r}).")
        if scope_id in scope_map and scope_map[scope_id].eligible is False:
            errors.append(f"Funded scope {scope_id} is marked ineligible in snapshot.scopes.")

        if opt.outcome.status != "confirmed":
            errors.append(
                f"Funded option ({ad_id}, {scope_id}) primary outcome status is {opt.outcome.status!r}; must be 'confirmed'."
            )
        if opt.outcome.value is None:
            errors.append(f"Funded option ({ad_id}, {scope_id}) has missing primary outcome value.")
        elif snapshot.request.objective == "cost_per_outcome" and opt.outcome.value == 0 and amt > 0:
            errors.append(
                f"Funded option ({ad_id}, {scope_id}) has 0 confirmed outcomes; cost_per_outcome is unavailable so allocation > 0 is not allowed."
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
            if opt.caps.capacity_units <= 0 and amt > 0:
                errors.append(
                    f"Funded option ({ad_id}, {scope_id}) allocation ${amt:.2f} exceeds {opt.caps.capacity_units} capacity_units."
                )
            elif opt.outcome.value is not None and opt.outcome.value > 0:
                cpo = opt.spend_usd / opt.outcome.value
                cap_usd = opt.caps.capacity_units * cpo
                if amt > cap_usd + BUDGET_TOLERANCE_USD:
                    errors.append(
                        f"Funded option ({ad_id}, {scope_id}) allocation ${amt:.2f} exceeds capacity cap ${cap_usd:.2f} ({opt.caps.capacity_units} units * ${cpo:.4f}/outcome)."
                    )

    for scope_id, scope_total in scope_totals.items():
        scope_caps: list[float] = []
        if scope_id in scope_map and scope_map[scope_id].max_spend_usd is not None:
            scope_caps.append(float(scope_map[scope_id].max_spend_usd))
        for opt in snapshot.options:
            if opt.scope_id == scope_id and opt.caps.scope_max_usd is not None:
                scope_caps.append(float(opt.caps.scope_max_usd))
        if scope_caps:
            cap = min(scope_caps)
            if scope_total > cap + BUDGET_TOLERANCE_USD:
                errors.append(
                    f"Scope {scope_id} total allocation ${scope_total:.2f} exceeds scope_max_usd ${cap:.2f}."
                )

    solver_res = SolverResult(
        allocations=list(plan.allocations),
        unallocated_budget_usd=float(plan.unallocated_budget_usd),
    )
    _check_decision_metrics(plan, snapshot, option_map, peer_map, errors)
    _check_comparisons(
        plan,
        snapshot,
        errors,
        solver_res=solver_res,
        spec=spec,
        dataset_dir=dataset_dir,
    )

    if (plan.allocations or plan.decision_metrics) and not plan.evidence_refs:
        errors.append(
            "evidence_refs must be non-empty when allocations or decision_metrics are non-empty."
        )

    valid_source_ids = _collect_valid_source_ids(snapshot)
    for idx, ref in enumerate(plan.evidence_refs):
        sid = (ref.source_id or "").strip()
        if not sid:
            errors.append(f"evidence_refs[{idx}] has empty source_id.")
        elif sid not in valid_source_ids:
            errors.append(
                f"evidence_refs[{idx}] references unknown source_id {ref.source_id!r}."
            )
        if not (ref.detail or "").strip():
            errors.append(f"evidence_refs[{idx}] ({ref.source_id}) has empty detail.")

    for idx, rec in enumerate(plan.creative_recommendations):
        if rec.source_id is not None and rec.source_id.strip() and rec.source_id.strip() not in valid_source_ids:
            warnings.append(
                f"creative_recommendations[{idx}] references unknown source_id {rec.source_id!r}."
            )

    _check_rationale(
        plan=plan,
        total_spend=total_spend,
        strict_rationale_ids=strict_rationale_ids,
        errors=errors,
        warnings=warnings,
    )

    if "what would change this plan:" in (plan.rationale or "").lower():
        from mizan.analysis.counterfactual import (
            analyze_counterfactuals,
            validate_counterfactual_rationale,
        )

        cfs = analyze_counterfactuals(snapshot, spec=spec, solver_result=solver_res)
        errors.extend(validate_counterfactual_rationale(plan.rationale, cfs))

    return ValidationResult(ok=len(errors) == 0, errors=errors, warnings=warnings)


def validate_csv_row(row_dict: dict[str, Any]) -> ValidationResult:
    """Validate one parsed CSV row against the published output contract."""
    errors: list[str] = []
    warnings: list[str] = []

    if None in row_dict:
        errors.append("Row contains extra unnamed columns beyond the header.")

    keys = [k for k in row_dict.keys() if k is not None]
    missing_cols = [c for c in EXPECTED_HEADER if c not in row_dict]
    extra_cols = [c for c in keys if c not in EXPECTED_HEADER]
    if missing_cols:
        errors.append(f"Row missing required columns: {missing_cols}.")
    if extra_cols:
        errors.append(f"Row contains unexpected columns: {extra_cols}.")
    if missing_cols:
        return ValidationResult(ok=False, errors=errors, warnings=warnings)

    case_id = row_dict.get("case_id")
    if not isinstance(case_id, str) or not case_id.strip():
        errors.append("case_id must be a non-empty string.")
        case_label = "<missing>"
    else:
        case_label = case_id.strip()

    raw_unalloc = row_dict.get("unallocated_budget_usd")
    try:
        unalloc_val = float(raw_unalloc)
        if not math.isfinite(unalloc_val) or unalloc_val < 0:
            errors.append(f"[{case_label}] unallocated_budget_usd must be finite and >= 0, got {raw_unalloc!r}.")
    except (TypeError, ValueError):
        errors.append(f"[{case_label}] unallocated_budget_usd is not a valid number: {raw_unalloc!r}.")

    rationale = row_dict.get("rationale")
    if not isinstance(rationale, str) or not rationale.strip():
        errors.append(f"[{case_label}] rationale must be non-empty.")

    for col in JSON_COLUMNS:
        raw = row_dict.get(col)
        if not isinstance(raw, str) or not raw.strip():
            errors.append(f"[{case_label}] {col} must be a non-empty JSON array string.")
            continue
        if "\n" in raw or "\r" in raw:
            errors.append(f"[{case_label}] {col} must be single-line JSON (contains newline/CR).")
        try:
            parsed = json.loads(raw)
        except json.JSONDecodeError as exc:
            errors.append(f"[{case_label}] {col} is invalid JSON: {exc}.")
            continue

        if not isinstance(parsed, list):
            errors.append(f"[{case_label}] {col} must be a JSON array, got {type(parsed).__name__}.")
            continue

        if any(not isinstance(item, dict) for item in parsed):
            errors.append(f"[{case_label}] {col} must be an array of JSON objects.")
            continue

        compact_utf8 = json.dumps(parsed, separators=(",", ":"), ensure_ascii=False)
        compact_ascii = json.dumps(parsed, separators=(",", ":"), ensure_ascii=True)
        if raw != compact_utf8 and raw != compact_ascii:
            errors.append(
                f"[{case_label}] {col} must use compact single-line JSON formatting without extra whitespace."
            )

        model_cls = _ROW_MODEL_MAP[col]
        for idx, item in enumerate(parsed):
            try:
                model_obj = model_cls.model_validate(item)
            except ValidationError as exc:
                errors.append(f"[{case_label}] {col}[{idx}] schema error: {exc.errors()[0]['msg']}.")
                continue

            if col == "allocations_json":
                assert isinstance(model_obj, AllocationLine)
                if not _is_finite(model_obj.allocation_usd) or model_obj.allocation_usd < 0:
                    errors.append(
                        f"[{case_label}] allocations_json[{idx}] has invalid allocation_usd={model_obj.allocation_usd!r}."
                    )
            elif col == "evidence_refs_json":
                assert isinstance(model_obj, EvidenceRef)
                if not model_obj.source_id.strip():
                    errors.append(f"[{case_label}] evidence_refs_json[{idx}] has empty source_id.")
                if not model_obj.detail.strip():
                    errors.append(f"[{case_label}] evidence_refs_json[{idx}] has empty detail.")

    return ValidationResult(ok=len(errors) == 0, errors=errors, warnings=warnings)


def validate_output_csv(
    csv_path: str | Path,
    requests_csv_path: str | Path | None = None,
    expected_count: int | None = None,
    *,
    allow_crlf: bool = False,
) -> ValidationResult:
    """Validate an output CSV file for UTF-8, LF line endings, header, schema, and case_id coverage."""
    errors: list[str] = []
    warnings: list[str] = []

    out_path = Path(csv_path)
    if not out_path.exists():
        return ValidationResult(ok=False, errors=[f"Output CSV not found: {out_path}"])

    raw_bytes = out_path.read_bytes()
    if raw_bytes.startswith(b"\xef\xbb\xbf"):
        errors.append("Output CSV contains UTF-8 BOM; plain UTF-8 without BOM is required.")

    try:
        text = raw_bytes.decode("utf-8")
    except UnicodeDecodeError as exc:
        return ValidationResult(ok=False, errors=[f"Output CSV is not valid UTF-8: {exc}"])

    crlf_count = raw_bytes.count(b"\r\n")
    cr_only_count = raw_bytes.count(b"\r") - crlf_count
    if crlf_count > 0 or cr_only_count > 0:
        msg = (
            f"Output CSV uses non-LF line endings (CRLF={crlf_count}, CR={cr_only_count}); "
            "LF (\\n) line endings are required."
        )
        if allow_crlf:
            warnings.append(msg)
        else:
            errors.append(msg)

    if not text:
        return ValidationResult(ok=False, errors=errors + ["Output CSV is empty."], warnings=warnings)

    reader = csv.reader(io.StringIO(text, newline=""))
    parsed_rows = list(reader)
    if not parsed_rows:
        return ValidationResult(ok=False, errors=errors + ["Output CSV is empty."], warnings=warnings)
    header = parsed_rows[0]
    if tuple(header) != EXPECTED_HEADER:
        errors.append(f"Header mismatch: expected {list(EXPECTED_HEADER)}, got {header}.")
        return ValidationResult(ok=False, errors=errors, warnings=warnings)

    data_rows = parsed_rows[1:]
    if expected_count is not None and len(data_rows) != expected_count:
        errors.append(f"Row count mismatch: expected {expected_count}, got {len(data_rows)}.")

    req_budgets: dict[str, float] = {}
    req_case_ids: list[str] = []
    if requests_csv_path is not None:
        req_path = Path(requests_csv_path)
        if not req_path.exists():
            errors.append(f"Requests CSV not found: {req_path}")
        else:
            with req_path.open(newline="", encoding="utf-8") as rf:
                req_reader = csv.DictReader(rf)
                for req_row in req_reader:
                    cid = (req_row.get("case_id") or "").strip()
                    if cid:
                        req_case_ids.append(cid)
                        if "budget_usd" in req_row and req_row["budget_usd"] not in (None, ""):
                            try:
                                req_budgets[cid] = float(req_row["budget_usd"])
                            except ValueError:
                                pass

    seen_case_ids: set[str] = set()
    out_case_ids: list[str] = []

    for row_num, raw_fields in enumerate(data_rows, start=2):
        if len(raw_fields) != len(EXPECTED_HEADER):
            errors.append(
                f"Line {row_num}: expected {len(EXPECTED_HEADER)} columns, got {len(raw_fields)}."
            )
            continue

        row_dict = dict(zip(EXPECTED_HEADER, raw_fields))
        cid = row_dict["case_id"].strip()
        if cid in seen_case_ids:
            errors.append(f"Line {row_num}: duplicate case_id {cid!r}.")
        elif cid:
            seen_case_ids.add(cid)
            out_case_ids.append(cid)

        row_res = validate_csv_row(row_dict)
        errors.extend(row_res.errors)
        warnings.extend(row_res.warnings)

        if row_res.ok and cid in req_budgets:
            allocs = json.loads(row_dict["allocations_json"])
            total_alloc = sum(float(a["allocation_usd"]) for a in allocs)
            unalloc = float(row_dict["unallocated_budget_usd"])
            budget = req_budgets[cid]
            if abs((total_alloc + unalloc) - budget) > BUDGET_TOLERANCE_USD:
                errors.append(
                    f"[{cid}] CSV budget reconciliation mismatch: allocations (${total_alloc:.2f}) + unallocated (${unalloc:.2f}) != budget ${budget:.2f}."
                )

    if req_case_ids:
        req_set = set(req_case_ids)
        out_set = set(out_case_ids)
        missing = [c for c in req_case_ids if c not in out_set]
        extra = sorted(out_set - req_set)
        if missing:
            errors.append(f"Missing {len(missing)} case_ids from requests CSV: {missing[:10]}.")
        if extra:
            errors.append(f"Found {len(extra)} unexpected case_ids not in requests CSV: {extra[:10]}.")

    return ValidationResult(ok=len(errors) == 0, errors=errors, warnings=warnings)
