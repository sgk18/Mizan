"""Acceptance, validator, and property tests for Team 2 (Metrics & Allocation)."""

from __future__ import annotations

import csv
import json
import random

import pytest

from mizan.config import resolve_dataset_dir
from mizan.data import db, snapshot
from mizan.metrics import (
    build_decision_metrics,
    compute_cost_per_outcome,
    compute_net_value,
    compute_net_value_per_outcome,
    evaluate_secondary_limit,
    extract_contribution_from_limit_reason,
    option_to_decision_metric,
    wilson_interval,
)
from mizan.schemas import (
    ConstraintSpec,
    EvidenceRef,
    OptionCaps,
    OptionStats,
    OutcomeSummary,
    Plan,
    Request,
    ScopeInfo,
    SecondarySummary,
    Snapshot,
)
from mizan.solver import compute_sensitivity, solve
from mizan.validators import check


def _load_sample_outputs() -> dict[str, dict[str, str]]:
    path = resolve_dataset_dir() / "sample_output.csv"
    with path.open("r", encoding="utf-8", newline="") as handle:
        return {row["case_id"]: row for row in csv.DictReader(handle)}


def _make_request(
    *,
    case_id: str = "case_t2",
    budget_usd: float = 150.0,
    objective: str = "cost_per_outcome",
    outcome_value_usd: float | None = None,
    incentive_cost_usd: float | None = None,
    secondary_operator: str = "<=",
    secondary_limit_pct: float = 10.0,
) -> Request:
    return Request(
        case_id=case_id,
        campaign_id="campaign_t2",
        question="Synthetic test request.",
        as_of="2026-06-15",
        decision_deadline="2026-06-20",
        budget_usd=budget_usd,
        objective=objective,  # type: ignore[arg-type]
        success_event="qualifying_order",
        outcome_value_usd=outcome_value_usd,
        incentive_cost_usd=incentive_cost_usd,
        secondary_metric="return_rate",
        secondary_operator=secondary_operator,  # type: ignore[arg-type]
        secondary_limit_pct=secondary_limit_pct,
    )


def _make_option(
    *,
    ad_id: str = "ad_a",
    scope_id: str = "scope_1",
    ad_source: str = "campaign",
    eligible: bool = True,
    spend_usd: float = 100.0,
    outcome_val: int | None = 20,
    outcome_status: str = "confirmed",
    sec_num: int | None = 1,
    sec_den: int | None = 25,
    sec_status: str = "confirmed",
    operator: str = "<=",
    limit_pct: float = 10.0,
    scope_max_usd: float | None = None,
    ad_max_usd: float | None = None,
    capacity_units: int | None = None,
    limit_reason: str | None = None,
) -> OptionStats:
    val_pct, meets = evaluate_secondary_limit(sec_num, sec_den, operator, limit_pct, sec_status)
    return OptionStats(
        ad_id=ad_id,
        scope_id=scope_id,
        ad_source=ad_source,  # type: ignore[arg-type]
        brand="TestBrand",
        eligible=eligible,
        spend_usd=spend_usd,
        impressions=1000,
        clicks=100,
        outcome=OutcomeSummary(
            value=outcome_val,
            status=outcome_status,  # type: ignore[arg-type]
            report_ids=["outcome-report_t1"] if outcome_status != "unavailable" else [],
            settles_on="2026-06-25" if outcome_status == "pending" else None,
        ),
        secondary=SecondarySummary(
            metric="return_rate",
            numerator=sec_num,
            denominator=sec_den,
            value_pct=val_pct,
            status=sec_status,  # type: ignore[arg-type]
            report_ids=["secondary-report_t1"] if sec_status != "unavailable" else [],
            settles_on="2026-06-25" if sec_status == "pending" else None,
            operator=operator,  # type: ignore[arg-type]
            limit_pct=limit_pct,
            meets_limit=meets,
        ),
        caps=OptionCaps(
            scope_max_usd=scope_max_usd,
            ad_max_usd=ad_max_usd,
            capacity_units=capacity_units,
            limit_reason=limit_reason,
        ),
        source_ids=[scope_id, ad_id],
    )


def _make_scope(
    scope_id: str = "scope_1",
    *,
    eligible: bool = True,
    max_spend_usd: float | None = None,
) -> ScopeInfo:
    return ScopeInfo(
        scope_id=scope_id,
        case_id="case_t2",
        country="US",
        audience="All",
        platform="Meta",
        channel="Feed",
        eligible=eligible,
        max_spend_usd=max_spend_usd,
    )


def test_metrics_helpers_and_zero_outcome_cpo() -> None:
    assert compute_cost_per_outcome(100.0, 25) == 4.0
    assert compute_cost_per_outcome(75.0, 0) is None
    assert compute_cost_per_outcome(75.0, None) is None

    assert evaluate_secondary_limit(1, 25, "<=", 4.0, "confirmed") == (4.0, True)
    assert evaluate_secondary_limit(1, 25, "<", 4.0, "confirmed") == (4.0, False)
    assert evaluate_secondary_limit(20, 25, ">=", 80.0, "confirmed") == (80.0, True)
    assert evaluate_secondary_limit(20, 25, ">", 80.0, "confirmed") == (80.0, False)
    assert evaluate_secondary_limit(None, 25, "<=", 10.0, "pending") == (None, None)
    assert evaluate_secondary_limit(0, 0, "<=", 10.0, "confirmed") == (None, None)

    ci = wilson_interval(2, 20)
    assert ci is not None
    assert ci[0] < 10.0 < ci[1]
    assert wilson_interval(0, 0) is None

    assert compute_net_value(58.0, 19, 26.0, None) == 436.0
    assert compute_net_value_per_outcome(58.0, 19, 26.0, None) == round(436.0 / 19, 2)
    assert compute_net_value_per_outcome(58.0, 0, 26.0, None) is None

    reason = (
        "Signed account finance terms for this full $135 booking. "
        "Contribution is $9.20 per qualifying order, after merchandise and fulfillment costs."
    )
    assert extract_contribution_from_limit_reason(reason) == 9.20
    assert extract_contribution_from_limit_reason("Approved at $12.50 per order.") == 12.50
    assert extract_contribution_from_limit_reason("Signed terms: Contribution is $14.00 net.") == 14.00

    # Confirmed outcome.value == 0 under cost_per_outcome -> primary.status == "unavailable"
    req = _make_request(objective="cost_per_outcome")
    opt_zero = _make_option(spend_usd=100.0, outcome_val=0, outcome_status="confirmed")
    dm_zero = option_to_decision_metric(opt_zero, req)
    assert dm_zero.primary.status == "unavailable"
    assert dm_zero.primary.value is None
    assert dm_zero.qualifying_outcomes == 0


def test_sample_37_exact_allocation_unallocated_and_metrics() -> None:
    dataset_dir = resolve_dataset_dir()
    sample_reqs = db.load_requests(dataset_dir / "sample_marketing_requests.csv")
    sample_outs = _load_sample_outputs()
    assert len(sample_reqs) == 37

    alloc_matches = 0
    unalloc_matches = 0
    dm_matches = 0

    for req in sample_reqs:
        snap = snapshot.build(req.case_id, requests_csv=dataset_dir / "sample_marketing_requests.csv")
        res = solve(snap)
        dms = build_decision_metrics(snap)

        row = sample_outs[req.case_id]
        exp_alloc = sorted(
            (a["ad_variant_id"], a["scope"]["scope_id"], round(float(a["allocation_usd"]), 2))
            for a in json.loads(row["allocations_json"])
        )
        got_alloc = sorted(
            (a.ad_variant_id, a.scope.scope_id, round(float(a.allocation_usd), 2))
            for a in res.allocations
        )
        if got_alloc == exp_alloc:
            alloc_matches += 1
        if abs(res.unallocated_budget_usd - float(row["unallocated_budget_usd"])) <= 0.01:
            unalloc_matches += 1

        exp_dm = {
            (d["ad_variant_id"], d["scope"]["scope_id"]): (
                None if d["primary"]["value"] is None else round(float(d["primary"]["value"]), 2),
                d["primary"]["status"],
                None if d["secondary"]["value"] is None else round(float(d["secondary"]["value"]), 2),
                d["secondary"]["status"],
                d["secondary"]["meets_limit"],
            )
            for d in json.loads(row["decision_metrics_json"])
        }
        got_dm = {
            (d.ad_variant_id, d.scope.scope_id): (
                None if d.primary.value is None else round(float(d.primary.value), 2),
                d.primary.status,
                None if d.secondary.value is None else round(float(d.secondary.value), 2),
                d.secondary.status,
                d.secondary.meets_limit,
            )
            for d in dms
        }
        if got_dm == exp_dm:
            dm_matches += 1

        plan = Plan(
            case_id=req.case_id,
            allocations=res.allocations,
            unallocated_budget_usd=res.unallocated_budget_usd,
            decision_metrics=dms,
            evidence_refs=[EvidenceRef(source_id=req.case_id, detail="Sample case verification.")],
            rationale=(
                f"Case {req.case_id}: "
                + (", ".join(f"{a.ad_variant_id} {a.scope.scope_id} ${a.allocation_usd:.0f}" for a in res.allocations) or "no spend")
                + f"; unallocated ${res.unallocated_budget_usd:.2f}."
            ),
        )
        v = check(plan, snap)
        assert v.ok, f"Validator failed on {req.case_id}: {v.errors}"

    assert alloc_matches == 37, f"Expected 37/37 alloc matches, got {alloc_matches}"
    assert unalloc_matches == 37, f"Expected 37/37 unalloc matches, got {unalloc_matches}"
    assert dm_matches == 37, f"Expected 37/37 decision_metrics matches, got {dm_matches}"


def test_scored_500_zero_hard_constraint_violations() -> None:
    dataset_dir = resolve_dataset_dir()
    scored_reqs = db.load_requests(dataset_dir / "marketing_requests.csv")
    assert len(scored_reqs) == 500

    cpo_zero_unavail_cases = 0
    nv_missing_val_cases = 0
    full_dm_val_ok = 0

    for req in scored_reqs:
        snap = snapshot.build(req.case_id, requests_csv=dataset_dir / "marketing_requests.csv")
        res = solve(snap)
        dms = build_decision_metrics(snap)

        # Unallocated budget invariant
        total_alloc = sum(a.allocation_usd for a in res.allocations)
        assert abs(res.unallocated_budget_usd - round(req.budget_usd - total_alloc, 2)) <= 1e-6
        assert len(res.details) == len(res.allocations)
        assert len(dms) == sum(1 for o in snap.options if o.ad_source == "campaign" and o.eligible)

        unavail_confirmed = [
            dm
            for dm, opt in zip(
                dms,
                sorted(
                    (o for o in snap.options if o.ad_source == "campaign" and o.eligible),
                    key=lambda o: (o.ad_id, o.scope_id),
                ),
            )
            if opt.outcome.status == "confirmed" and dm.primary.status == "unavailable"
        ]
        if unavail_confirmed:
            if req.objective == "cost_per_outcome":
                cpo_zero_unavail_cases += 1
            elif req.objective == "net_value":
                nv_missing_val_cases += 1

        rationale = (
            f"Case {req.case_id}: "
            + (", ".join(f"{a.ad_variant_id} {a.scope.scope_id} ${a.allocation_usd:.0f}" for a in res.allocations) or "no spend")
            + f"; unallocated ${res.unallocated_budget_usd:.2f}."
        )
        plan_alloc = Plan(
            case_id=req.case_id,
            allocations=res.allocations,
            unallocated_budget_usd=res.unallocated_budget_usd,
            decision_metrics=[],
            evidence_refs=[EvidenceRef(source_id=req.case_id, detail="Scored case allocation check.")],
            rationale=rationale,
        )
        v_alloc = check(plan_alloc, snap)
        assert v_alloc.ok, f"Allocation hard-constraint violation on {req.case_id}: {v_alloc.errors}"

        plan_full = plan_alloc.model_copy(update={"decision_metrics": dms})
        v_full = check(plan_full, snap)
        if v_full.ok:
            full_dm_val_ok += 1
        else:
            # Only expected error on unpatched validators.py line 250 is primary.status=='unavailable'
            assert all("primary.status is 'unavailable'" in err for err in v_full.errors), (
                f"Unexpected validator error on {req.case_id}: {v_full.errors}"
            )

    assert cpo_zero_unavail_cases == 10
    assert nv_missing_val_cases == 6
    assert full_dm_val_ok == 484


def test_order_invariance_shuffling_options_and_scopes() -> None:
    dataset_dir = resolve_dataset_dir()
    for cid in ("case_01", "case_12", "case_16", "case_26", "case_27"):
        snap = snapshot.build(cid, requests_csv=dataset_dir / "sample_marketing_requests.csv")
        baseline = solve(snap)
        rng = random.Random(42)
        for _ in range(5):
            shuffled_opts = list(snap.options)
            shuffled_scopes = list(snap.scopes)
            rng.shuffle(shuffled_opts)
            rng.shuffle(shuffled_scopes)
            perm_snap = snap.model_copy(update={"options": shuffled_opts, "scopes": shuffled_scopes})
            perm_res = solve(perm_snap)
            assert perm_res.allocations == baseline.allocations
            assert perm_res.unallocated_budget_usd == baseline.unallocated_budget_usd
            assert perm_res.details == baseline.details


def test_cap_compliance_and_custom_spec_filters() -> None:
    req = _make_request(budget_usd=200.0)
    scopes = [
        _make_scope("scope_1", max_spend_usd=120.0),
        _make_scope("scope_2", max_spend_usd=90.0),
    ]
    opts = [
        _make_option(ad_id="ad_1", scope_id="scope_1", spend_usd=50.0, outcome_val=25, ad_max_usd=80.0, scope_max_usd=120.0),
        _make_option(ad_id="ad_2", scope_id="scope_1", spend_usd=100.0, outcome_val=20, capacity_units=5, scope_max_usd=120.0),
        _make_option(ad_id="ad_3", scope_id="scope_2", spend_usd=60.0, outcome_val=15, scope_max_usd=90.0),
    ]
    snap = Snapshot(request=req, scopes=scopes, options=opts)
    res = solve(snap)
    alloc_map = {(a.ad_variant_id, a.scope.scope_id): a.allocation_usd for a in res.allocations}
    # ad_1 ($2/out) takes $80 ad_max; ad_2 ($5/out) takes floor(5*5)=$25 capacity cap; ad_3 ($4/out) takes $90 scope_max
    assert alloc_map == {("ad_1", "scope_1"): 80.0, ("ad_2", "scope_1"): 25.0, ("ad_3", "scope_2"): 90.0}
    assert res.unallocated_budget_usd == 5.0
    det_map = {(d.ad_variant_id, d.scope_id): d for d in res.details}
    assert det_map[("ad_2", "scope_1")].reason_code == "capacity_bound"
    assert det_map[("ad_3", "scope_2")].reason_code == "scope_bound"

    # Excluded ad & custom scope cap
    spec = ConstraintSpec(excluded_ads=["ad_1"], custom_scope_caps={"scope_2": 40.0})
    res2 = solve(snap, spec)
    alloc_map2 = {(a.ad_variant_id, a.scope.scope_id): a.allocation_usd for a in res2.allocations}
    assert alloc_map2 == {("ad_2", "scope_1"): 25.0, ("ad_3", "scope_2"): 40.0}
    assert res2.unallocated_budget_usd == 135.0


def test_indivisible_blocks_and_max_selected_options() -> None:
    req = _make_request(budget_usd=150.0, objective="max_confirmed_outcomes")
    scopes = [_make_scope("scope_1")]
    opts = [
        _make_option(
            ad_id="ad_small",
            scope_id="scope_1",
            spend_usd=100.0,
            outcome_val=30,
            ad_max_usd=50.0,
            limit_reason="Signed indivisible booking: $50 total. No partial placement.",
        ),
        _make_option(
            ad_id="ad_big",
            scope_id="scope_1",
            spend_usd=100.0,
            outcome_val=20,
            ad_max_usd=120.0,
            limit_reason="Signed indivisible booking: $120 total. No partial placement.",
        ),
    ]
    snap = Snapshot(request=req, scopes=scopes, options=opts)
    # With max_selected_options=1, ad_big yields floor(120*20/100)=24 > ad_small floor(50*30/100)=15
    res = solve(snap, ConstraintSpec(max_selected_options=1, floor_projected_outcomes=True))
    assert len(res.allocations) == 1
    assert res.allocations[0].ad_variant_id == "ad_big"
    assert res.allocations[0].allocation_usd == 120.0
    assert res.unallocated_budget_usd == 30.0


def test_outcome_value_none_with_limit_reason_and_refuse_negative_net_value() -> None:
    req = _make_request(
        budget_usd=135.0,
        objective="net_value",
        outcome_value_usd=None,
        incentive_cost_usd=0.55,
    )
    scopes = [_make_scope("scope_1", max_spend_usd=135.0)]
    opts_pos = [
        _make_option(
            ad_id="ad_pos",
            scope_id="scope_1",
            spend_usd=1024.2,
            outcome_val=160,
            ad_max_usd=135.0,
            scope_max_usd=135.0,
            limit_reason="Signed account finance terms for this full $135 booking. Contribution is $9.20 per qualifying order.",
        ),
        _make_option(
            ad_id="ad_weak",
            scope_id="scope_1",
            spend_usd=1024.2,
            outcome_val=220,
            ad_max_usd=135.0,
            scope_max_usd=135.0,
            limit_reason="Signed account finance terms for this full $135 booking. Contribution is $6.30 per qualifying order.",
        ),
    ]
    snap_pos = Snapshot(request=req, scopes=scopes, options=opts_pos)
    res_pos = solve(snap_pos)
    # floor(135*160/1024.2)=21 -> 21*(9.20-0.55)-135 = +46.65 vs 28*(6.30-0.55)-135 = +26.00
    assert len(res_pos.allocations) == 1
    assert res_pos.allocations[0].ad_variant_id == "ad_pos"
    assert res_pos.allocations[0].allocation_usd == 135.0
    assert res_pos.unallocated_budget_usd == 0.0

    # When both projections yield net_value <= 0, refuse to fund anything
    opts_neg = [
        _make_option(
            ad_id="ad_neg",
            scope_id="scope_1",
            spend_usd=988.47,
            outcome_val=144,
            ad_max_usd=135.0,
            scope_max_usd=135.0,
            limit_reason="Signed account finance terms for this full $135 booking. Contribution is $5.85 per qualifying order.",
        ),
    ]
    snap_neg = Snapshot(request=req, scopes=scopes, options=opts_neg)
    res_neg = solve(snap_neg)
    assert res_neg.allocations == []
    assert res_neg.unallocated_budget_usd == 135.0

    # Verify ConstraintSpec.ad_outcome_values also works when limit_reason is absent
    opts_spec = [
        _make_option(ad_id="ad_spec", scope_id="scope_1", spend_usd=100.0, outcome_val=20),
    ]
    snap_spec = Snapshot(request=req, scopes=scopes, options=opts_spec)
    spec = ConstraintSpec(ad_outcome_values={"ad_spec": 10.0})
    dm = build_decision_metrics(snap_spec, spec)
    assert dm[0].primary.status == "confirmed"
    # 20 * (10.0 - 0.55) - 100 = 89.0
    assert dm[0].primary.value == 89.0
    res_spec = solve(snap_spec, spec)
    assert len(res_spec.allocations) == 1
    assert res_spec.allocations[0].allocation_usd == 135.0


def test_compute_sensitivity_reports_pending_wilson_and_cap_headroom() -> None:
    req = _make_request(budget_usd=150.0, secondary_limit_pct=10.0)
    scopes = [_make_scope("scope_1", max_spend_usd=150.0)]
    opts = [
        # 2/21 = 9.52% <= 10%, 1 extra event -> 3/22 = 13.64% > 10%, Wilson CI crosses 10%
        _make_option(
            ad_id="ad_funded",
            scope_id="scope_1",
            spend_usd=100.0,
            outcome_val=20,
            sec_num=2,
            sec_den=21,
            ad_max_usd=80.0,
            scope_max_usd=150.0,
        ),
        _make_option(
            ad_id="ad_pending",
            scope_id="scope_1",
            spend_usd=100.0,
            outcome_val=25,
            sec_num=None,
            sec_den=20,
            sec_status="pending",
            scope_max_usd=150.0,
        ),
    ]
    snap = Snapshot(request=req, scopes=scopes, options=opts)
    res = solve(snap)
    notes = compute_sensitivity(snap, res)
    joined = "\n".join(notes)
    assert "Pending (ad_pending, scope_1)" in joined
    assert "Wilson CI" in joined
    assert "Cap headroom (ad_funded, scope_1)" in joined

    # Guard when secondary.value_pct is None while numerator/denominator are set
    opt_no_pct = opts[0].model_copy(
        update={"secondary": opts[0].secondary.model_copy(update={"value_pct": None})}
    )
    snap_no_pct = Snapshot(request=req, scopes=scopes, options=[opt_no_pct, opts[1]])
    notes_no_pct = compute_sensitivity(snap_no_pct, res)
    assert any("9.52%" in n for n in notes_no_pct)
