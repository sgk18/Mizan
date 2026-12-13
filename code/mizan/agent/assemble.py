"""Assemble validated Plan into the 8-column output.csv row format."""

from __future__ import annotations

import csv
import json
import os
from datetime import date, timedelta
from pathlib import Path
from typing import Any, Optional
from uuid import uuid4

from pydantic import BaseModel, ConfigDict, Field

from mizan import metrics, solver, validators
from mizan.analysis import (
    analyze_counterfactuals,
    enrich_comparison_with_design,
    format_counterfactual_sentences,
)
from mizan.creative.describe import wrap_untrusted_text
from mizan.schemas import (
    ABComparisonRecord,
    ComparisonEntry,
    ConstraintSpec,
    CreativeRecommendation,
    DecisionMetricEntry,
    EvidenceRef,
    OptionStats,
    OutputRow,
    Plan,
    Request,
    Snapshot,
    SolverResult,
)


class PlannerDraft(BaseModel):
    """Structured output produced by the Planner agent (numbers come from plain code)."""

    model_config = ConfigDict(extra="forbid")

    constraints: ConstraintSpec = Field(default_factory=ConstraintSpec)
    creative_recommendations: list[CreativeRecommendation] = Field(default_factory=list)
    comparisons: list[ComparisonEntry] = Field(default_factory=list)
    evidence_refs: list[EvidenceRef] = Field(default_factory=list)
    rationale: str


def wrap_snapshot_summary_untrusted(raw: str, snapshot: Snapshot) -> str:
    """Wrap untrusted DB text fields inside describe_snapshot output."""
    if snapshot.brief and snapshot.brief.title:
        title = snapshot.brief.title
        raw = raw.replace(
            f"Brief: {title}",
            f"Brief: {wrap_untrusted_text('brief_title', title)}",
        )
    for opt in snapshot.options:
        if opt.caps.limit_reason:
            raw = raw.replace(
                opt.caps.limit_reason,
                wrap_untrusted_text("ad_limit_reason", opt.caps.limit_reason),
            )
    seen_peer_labels: set[tuple[str, str]] = set()
    for p in snapshot.peer_options:
        pair = (p.ad_id, p.brand)
        if p.brand and pair not in seen_peer_labels:
            seen_peer_labels.add(pair)
            raw = raw.replace(
                f"{p.ad_id} ({p.brand})",
                f"{p.ad_id} ({wrap_untrusted_text('peer_brand', p.brand)})",
            )
    return raw


def _clean_number(val: float) -> int | float:
    rounded = round(float(val), 2)
    if abs(rounded - round(rounded)) < 1e-9:
        return int(round(rounded))
    return rounded


def _format_money_str(val: float) -> str:
    cleaned = _clean_number(val)
    if isinstance(cleaned, int):
        return str(cleaned)
    return f"{cleaned:.2f}"


def build_decision_metrics(
    snapshot: Snapshot,
    spec: ConstraintSpec | None = None,
) -> list[DecisionMetricEntry]:
    """Build deterministic decision_metrics entries via Team 2 mizan.metrics."""
    if hasattr(metrics, "build_decision_metrics"):
        built = metrics.build_decision_metrics(snapshot, spec)
        return [DecisionMetricEntry.model_validate(item) for item in built]
    entries: list[DecisionMetricEntry] = []
    for opt in snapshot.options:
        if not opt.eligible:
            continue
        raw_entry = metrics.option_to_decision_metric(opt, snapshot.request, spec)
        entries.append(DecisionMetricEntry.model_validate(raw_entry))
    return entries


def _format_analyzed_finding(ab: ABComparisonRecord, req: Request) -> str:
    arm_parts: list[str] = []
    for arm in ab.arms:
        if arm.outcome_status == "confirmed" and arm.qualifying_outcomes is not None:
            if arm.qualifying_outcomes > 0:
                cpo_str = f"${arm.spend_usd / arm.qualifying_outcomes:.2f}/outcome"
            else:
                cpo_str = "0 outcomes (CPO unavailable)"
            out_str = f"{arm.qualifying_outcomes} outcomes ({cpo_str})"
        else:
            out_str = f"outcomes {arm.outcome_status}"

        if arm.secondary_status == "confirmed" and arm.secondary_rate_pct is not None:
            limit_tag = "meets limit" if arm.meets_limit else "fails limit"
            if arm.secondary_numerator is not None and arm.secondary_denominator is not None:
                sec_str = (
                    f"{arm.secondary_rate_pct:.2f}% ({arm.secondary_numerator}/{arm.secondary_denominator}, {limit_tag})"
                )
            else:
                sec_str = f"{arm.secondary_rate_pct:.2f}% ({limit_tag})"
        else:
            sec_str = f"secondary {arm.secondary_status}"
        arm_parts.append(f"{arm.arm_id} (${arm.spend_usd:.2f} spend, {out_str}, {sec_str})")

    isolation_note = (
        "Comparison isolates a single creative change."
        if ab.isolates_creative
        else "Variants differ in multiple ways; credit applies to the full ad as tested, not a single element."
    )
    return f"{'; '.join(arm_parts)}. {isolation_note}"


def compute_proposed_test_feasibility(
    snapshot: Snapshot,
    solver_result: SolverResult,
    spec: ConstraintSpec,
) -> dict[str, Any]:
    """Compute test cost, available rollout remainder, budget fit, and deadline fit deterministically."""
    avail = round(float(solver_result.unallocated_budget_usd), 2)
    est_cost: Optional[float] = None
    fits_budget: Optional[bool] = None
    fits_deadline: Optional[bool] = None

    tp = spec.test_pricing
    if tp is not None and tp.arm_cost_usd is not None:
        num_arms = max(1, int(tp.num_arms))
        est_cost = round(num_arms * float(tp.arm_cost_usd) + float(tp.one_time_fees_usd or 0.0), 2)
        fits_budget = est_cost <= avail + validators.BUDGET_TOLERANCE_USD

    if (
        spec.test_deadline
        and tp is not None
        and tp.delivery_days is not None
    ):
        try:
            as_of_dt = date.fromisoformat(snapshot.request.as_of.strip())
            deadline_dt = date.fromisoformat(spec.test_deadline.strip())
            reporting_days = int(tp.reporting_days) if tp.reporting_days is not None else 0
            total_days = int(tp.delivery_days) + reporting_days
            result_dt = as_of_dt + timedelta(days=total_days)
            fits_deadline = result_dt <= deadline_dt
        except ValueError:
            fits_deadline = None

    return {
        "estimated_cost_usd": _clean_number(est_cost) if est_cost is not None else None,
        "available_for_test_usd": _clean_number(avail) if est_cost is not None else None,
        "fits_budget": fits_budget,
        "fits_deadline": fits_deadline,
    }


def enrich_comparisons(
    comparisons: list[ComparisonEntry],
    snapshot: Snapshot,
    solver_result: SolverResult,
    spec: ConstraintSpec,
) -> list[ComparisonEntry]:
    """Enforce recorded IDs/metrics for analyzed comparisons and deterministic math for proposed tests."""
    ab_map = {ab.comparison_id: ab for ab in snapshot.ab_tests}
    feasibility = compute_proposed_test_feasibility(snapshot, solver_result, spec)
    out: list[ComparisonEntry] = []

    for comp in comparisons:
        if comp.status == "analyzed":
            ab_rec = ab_map.get(comp.comparison_id) if comp.comparison_id else None
            arms = list(comp.arms)
            finding = (comp.finding or "").strip()
            if ab_rec is not None:
                expected_arms = [a.arm_id for a in ab_rec.arms]
                if not arms or set(arms) != set(expected_arms):
                    arms = expected_arms
                if not finding:
                    finding = _format_analyzed_finding(ab_rec, snapshot.request)
            out.append(
                ComparisonEntry(
                    status="analyzed",
                    comparison_id=comp.comparison_id,
                    arms=arms,
                    varied=list(comp.varied),
                    held_fixed=list(comp.held_fixed),
                    finding=finding or None,
                    decision_rule=None,
                    estimated_cost_usd=None,
                    available_for_test_usd=None,
                    fits_budget=None,
                    fits_deadline=None,
                )
            )
        else:
            out.append(
                ComparisonEntry(
                    status="proposed",
                    comparison_id=None,
                    arms=list(comp.arms),
                    varied=list(comp.varied),
                    held_fixed=list(comp.held_fixed),
                    finding=None,
                    decision_rule=(comp.decision_rule or "").strip() or None,
                    estimated_cost_usd=feasibility["estimated_cost_usd"],
                    available_for_test_usd=feasibility["available_for_test_usd"],
                    fits_budget=feasibility["fits_budget"],
                    fits_deadline=feasibility["fits_deadline"],
                )
            )
    return out


def _dedup_evidence_refs(refs: list[EvidenceRef]) -> list[EvidenceRef]:
    seen: set[tuple[str, str]] = set()
    out: list[EvidenceRef] = []
    for ref in refs:
        sid = ref.source_id.strip()
        det = ref.detail.strip()
        if not sid or not det:
            continue
        key = (sid, det)
        if key not in seen:
            seen.add(key)
            out.append(EvidenceRef(source_id=sid, detail=det))
    return out


def _fallback_evidence_refs(snapshot: Snapshot, decision_metrics: list[DecisionMetricEntry]) -> list[EvidenceRef]:
    """Build deterministic evidence refs from Snapshot when Planner omitted them."""
    req = snapshot.request
    refs: list[EvidenceRef] = [
        EvidenceRef(
            source_id=req.case_id,
            detail=f"Objective {req.objective}, budget ${req.budget_usd:.2f}, as_of {req.as_of}.",
        )
    ]
    seen_scopes: set[str] = set()
    opt_map = {(o.ad_id, o.scope_id): o for o in snapshot.options}
    for dm in decision_metrics:
        opt = opt_map.get((dm.ad_variant_id, dm.scope.scope_id))
        if opt is None:
            continue
        if opt.scope_id not in seen_scopes:
            seen_scopes.add(opt.scope_id)
            cap_str = f"${opt.caps.scope_max_usd:.0f}" if opt.caps.scope_max_usd is not None else "uncapped"
            refs.append(EvidenceRef(source_id=opt.scope_id, detail=f"Eligible scope {opt.scope_id} (cap {cap_str})."))
        if opt.outcome.report_ids:
            refs.append(
                EvidenceRef(
                    source_id=opt.outcome.report_ids[0],
                    detail=f"Outcome for {opt.ad_id} in {opt.scope_id}: {opt.outcome.value} ({opt.outcome.status}).",
                )
            )
        if opt.secondary.report_ids:
            refs.append(
                EvidenceRef(
                    source_id=opt.secondary.report_ids[0],
                    detail=f"Secondary {opt.secondary.metric} for {opt.ad_id} in {opt.scope_id}: {opt.secondary.status}.",
                )
            )
        for lid in opt.caps.ad_limit_ids:
            refs.append(EvidenceRef(source_id=lid, detail=f"Active ad limit for {opt.ad_id} in {opt.scope_id}."))
        if opt.deliveries:
            d0 = opt.deliveries[0]
            refs.append(
                EvidenceRef(
                    source_id=d0.delivery_id,
                    detail=f"{opt.ad_id} ran in {opt.scope_id} with ${opt.spend_usd:.2f} pooled spend.",
                )
            )
    for ab in snapshot.ab_tests:
        refs.append(
            EvidenceRef(
                source_id=ab.comparison_id,
                detail=f"Completed A/B comparison reported {ab.reported_on} (isolates_creative={ab.isolates_creative}).",
            )
        )
    return _dedup_evidence_refs(refs)


def apply_post_llm_analytics(
    plan: Plan,
    snapshot: Snapshot,
    *,
    spec: ConstraintSpec | None = None,
    solver_result: SolverResult | None = None,
    dataset_dir: str | Path | None = None,
) -> Plan:
    """Apply deterministic counterfactual rationale and test-design enrichments after LLM calls."""
    used_spec = spec or ConstraintSpec()
    used_solver = solver_result or SolverResult(
        allocations=list(plan.allocations),
        unallocated_budget_usd=float(plan.unallocated_budget_usd),
    )

    updated_comparisons: list[ComparisonEntry] = []
    for comp in plan.comparisons:
        if comp.status == "proposed":
            updated_comparisons.append(
                enrich_comparison_with_design(
                    comp,
                    snapshot,
                    used_solver,
                    used_spec,
                    dataset_dir=dataset_dir,
                )
            )
        else:
            updated_comparisons.append(comp)

    rationale = plan.rationale
    if "what would change this plan:" not in (rationale or "").lower():
        cfs = analyze_counterfactuals(snapshot, spec=used_spec, solver_result=used_solver)
        cf_text = format_counterfactual_sentences(cfs, max_sentences=2)
        if cf_text:
            marker = " [Deterministic fallback:"
            if marker in rationale:
                head, tail = rationale.split(marker, 1)
                rationale = f"{head.rstrip()} {cf_text}{marker}{tail}"
            else:
                rationale = f"{rationale.rstrip()} {cf_text}".strip()

    return plan.model_copy(
        update={
            "comparisons": updated_comparisons,
            "rationale": rationale,
        }
    )


def assemble_plan(
    draft: PlannerDraft,
    snapshot: Snapshot,
    solver_result: SolverResult,
    *,
    degraded: bool = False,
    degraded_reason: Optional[str] = None,
    dataset_dir: str | Path | None = None,
    include_analytics: bool = True,
) -> Plan:
    """Merge PlannerDraft + deterministic SolverResult + Snapshot into a Plan."""
    decision_metrics = build_decision_metrics(snapshot, draft.constraints)
    comparisons = enrich_comparisons(draft.comparisons, snapshot, solver_result, draft.constraints)

    valid_ids = validators._collect_valid_source_ids(snapshot)
    filtered_refs = [
        ref for ref in _dedup_evidence_refs(draft.evidence_refs) if ref.source_id in valid_ids
    ]
    fallback_refs = _fallback_evidence_refs(snapshot, decision_metrics)
    if solver_result.allocations or decision_metrics or not filtered_refs:
        seen_sids = {r.source_id for r in filtered_refs}
        for fref in fallback_refs:
            if fref.source_id not in seen_sids:
                filtered_refs.append(fref)
                seen_sids.add(fref.source_id)

    rationale = " ".join((draft.rationale or "").splitlines()).strip()
    if not rationale:
        rationale = _build_degraded_rationale(snapshot, solver_result, "Empty planner rationale")

    plan = Plan(
        case_id=snapshot.request.case_id,
        allocations=list(solver_result.allocations),
        unallocated_budget_usd=round(float(solver_result.unallocated_budget_usd), 2),
        decision_metrics=decision_metrics,
        creative_recommendations=list(draft.creative_recommendations),
        comparisons=comparisons,
        evidence_refs=filtered_refs,
        rationale=rationale,
        degraded=degraded,
        degraded_reason=degraded_reason,
    )
    if include_analytics:
        plan = apply_post_llm_analytics(
            plan,
            snapshot,
            spec=draft.constraints,
            solver_result=solver_result,
            dataset_dir=dataset_dir,
        )
    return plan


def _describe_pending_sensitivity(snapshot: Snapshot) -> str:
    pending_opts = [
        o for o in snapshot.options
        if o.eligible and (o.outcome.status == "pending" or o.secondary.status == "pending")
    ]
    if not pending_opts:
        return ""
    notes: list[str] = []
    for o in pending_opts[:3]:
        settle = o.outcome.settles_on or o.secondary.settles_on or "after cutoff"
        notes.append(f"{o.ad_id} in {o.scope_id} (settles {settle})")
    suffix = f" (+{len(pending_opts) - 3} more)" if len(pending_opts) > 3 else ""
    return (
        f" Pending options excluded until settled ({', '.join(notes)}{suffix}); "
        "allocations could shift once pending reports settle."
    )


def _build_degraded_rationale(
    snapshot: Snapshot,
    solver_result: SolverResult,
    reason: str,
) -> str:
    total_alloc = sum(a.allocation_usd for a in solver_result.allocations)
    unalloc = float(solver_result.unallocated_budget_usd)
    if solver_result.allocations:
        alloc_parts = [
            f"{a.ad_variant_id} in {a.scope.scope_id} (${_format_money_str(a.allocation_usd)})"
            for a in solver_result.allocations
        ]
        base = (
            f"Recommended rollout allocates ${_format_money_str(total_alloc)} across "
            f"{', '.join(alloc_parts)}, leaving ${_format_money_str(unalloc)} unallocated."
        )
    else:
        base = (
            f"No eligible confirmed option satisfied all limits and caps; "
            f"${_format_money_str(unalloc)} remains unallocated."
        )
    pending_note = _describe_pending_sensitivity(snapshot)
    short_reason = (reason or "LLM fallback").splitlines()[0].split(" - [")[0].strip()
    if len(short_reason) > 100:
        short_reason = short_reason[:97].rstrip() + "..."
    return f"{base}{pending_note} [Deterministic fallback: {short_reason}]"


def build_degraded_plan(
    snapshot: Snapshot,
    reason: str,
    *,
    spec: ConstraintSpec | None = None,
    solver_result: SolverResult | None = None,
    dataset_dir: str | Path | None = None,
    include_analytics: bool = True,
) -> Plan:
    """Construct a deterministic, validator-passing fallback Plan."""
    used_spec = spec or ConstraintSpec()
    used_solver = solver_result or solver.solve(snapshot, used_spec)
    decision_metrics = build_decision_metrics(snapshot, used_spec)
    comparisons = [
        ComparisonEntry(
            status="analyzed",
            comparison_id=ab.comparison_id,
            arms=[a.arm_id for a in ab.arms],
            varied=[ab.changed_element],
            held_fixed=[ab.held_fixed],
            finding=_format_analyzed_finding(ab, snapshot.request),
        )
        for ab in snapshot.ab_tests
    ]
    evidence_refs = _fallback_evidence_refs(snapshot, decision_metrics)
    rationale = _build_degraded_rationale(snapshot, used_solver, reason)
    plan = Plan(
        case_id=snapshot.request.case_id,
        allocations=list(used_solver.allocations),
        unallocated_budget_usd=round(float(used_solver.unallocated_budget_usd), 2),
        decision_metrics=decision_metrics,
        creative_recommendations=[],
        comparisons=comparisons,
        evidence_refs=evidence_refs,
        rationale=rationale,
        degraded=True,
        degraded_reason=reason,
    )
    if include_analytics:
        plan = apply_post_llm_analytics(
            plan,
            snapshot,
            spec=used_spec,
            solver_result=used_solver,
            dataset_dir=dataset_dir,
        )
    return plan


def _dump_compact(items: list[dict[str, Any]]) -> str:
    return json.dumps(items, separators=(",", ":"), ensure_ascii=False)


def plan_to_output_row(plan: Plan) -> OutputRow:
    """Serialize a validated Plan into an OutputRow matching output.csv contract."""
    alloc_dicts = [
        {
            "ad_variant_id": a.ad_variant_id,
            "scope": {"scope_id": a.scope.scope_id},
            "allocation_usd": _clean_number(a.allocation_usd),
        }
        for a in plan.allocations
    ]

    dm_dicts: list[dict[str, Any]] = []
    for dm in plan.decision_metrics:
        sec_dict: dict[str, Any] = {
            "name": dm.secondary.name,
            "value": dm.secondary.value,
            "unit": dm.secondary.unit,
            "status": dm.secondary.status,
            "operator": dm.secondary.operator,
            "limit": _clean_number(dm.secondary.limit),
            "meets_limit": dm.secondary.meets_limit,
        }
        if dm.secondary.numerator is not None:
            sec_dict["numerator"] = dm.secondary.numerator
        if dm.secondary.denominator is not None:
            sec_dict["denominator"] = dm.secondary.denominator

        entry_dict: dict[str, Any] = {
            "ad_variant_id": dm.ad_variant_id,
            "scope": {"scope_id": dm.scope.scope_id},
        }
        if dm.spend_usd is not None:
            entry_dict["spend_usd"] = _clean_number(dm.spend_usd)
        if dm.qualifying_outcomes is not None:
            entry_dict["qualifying_outcomes"] = dm.qualifying_outcomes
        entry_dict["primary"] = {
            "name": dm.primary.name,
            "value": dm.primary.value,
            "unit": dm.primary.unit,
            "status": dm.primary.status,
        }
        entry_dict["secondary"] = sec_dict
        dm_dicts.append(entry_dict)

    cr_dicts: list[dict[str, Any]] = []
    for cr in plan.creative_recommendations:
        d: dict[str, Any] = {
            "ad_variant_id": cr.ad_variant_id,
            "element": cr.element,
            "proposed_change": cr.proposed_change,
        }
        if cr.reference is not None:
            d["reference"] = cr.reference
        if cr.reason is not None:
            d["reason"] = cr.reason
        if cr.source_id is not None:
            d["source_id"] = cr.source_id
        cr_dicts.append(d)

    comp_dicts: list[dict[str, Any]] = []
    for c in plan.comparisons:
        if c.status == "analyzed":
            d = {
                "status": "analyzed",
                "comparison_id": c.comparison_id,
                "arms": list(c.arms),
                "varied": list(c.varied),
                "held_fixed": list(c.held_fixed),
            }
            if c.finding is not None:
                d["finding"] = c.finding
        else:
            d = {
                "status": "proposed",
                "comparison_id": None,
                "arms": list(c.arms),
                "varied": list(c.varied),
                "held_fixed": list(c.held_fixed),
            }
            if c.estimated_cost_usd is not None:
                d["estimated_cost_usd"] = _clean_number(c.estimated_cost_usd)
            if c.available_for_test_usd is not None:
                d["available_for_test_usd"] = _clean_number(c.available_for_test_usd)
            if c.fits_budget is not None:
                d["fits_budget"] = c.fits_budget
            if c.fits_deadline is not None:
                d["fits_deadline"] = c.fits_deadline
            if c.decision_rule is not None:
                d["decision_rule"] = c.decision_rule
        comp_dicts.append(d)

    ev_dicts = [{"source_id": e.source_id, "detail": e.detail} for e in plan.evidence_refs]
    clean_rationale = " ".join((plan.rationale or "").splitlines()).strip()

    return OutputRow(
        case_id=plan.case_id,
        allocations_json=_dump_compact(alloc_dicts),
        unallocated_budget_usd=_format_money_str(plan.unallocated_budget_usd),
        decision_metrics_json=_dump_compact(dm_dicts),
        creative_recommendations_json=_dump_compact(cr_dicts),
        comparisons_json=_dump_compact(comp_dicts),
        evidence_refs_json=_dump_compact(ev_dicts),
        rationale=clean_rationale,
    )


def write_output_csv(rows: list[OutputRow], output_path: str | Path) -> Path:
    """Atomically write OutputRows as UTF-8 (no BOM) with LF line endings."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_name(f"{out.name}.{uuid4().hex}.tmp")
    with tmp.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(list(validators.EXPECTED_HEADER))
        for r in rows:
            writer.writerow(
                [
                    r.case_id,
                    r.allocations_json,
                    r.unallocated_budget_usd,
                    r.decision_metrics_json,
                    r.creative_recommendations_json,
                    r.comparisons_json,
                    r.evidence_refs_json,
                    r.rationale,
                ]
            )
    os.replace(tmp, out)
    return out
