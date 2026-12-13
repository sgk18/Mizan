"""Unit and dataset-wide acceptance tests for mizan.analysis (Team 8A)."""

from __future__ import annotations

import csv
import json
import math
from pathlib import Path

import pytest

from mizan import metrics, solver
from mizan.analysis import (
    DEFAULT_ALPHA,
    DEFAULT_MDE_REL_LIFT,
    DEFAULT_POWER,
    Counterfactual,
    TestDesign,
    analyze_counterfactuals,
    compute_two_proportion_sample_size,
    design_proposed_test,
    enrich_comparison_with_design,
    format_counterfactual_sentences,
    max_tolerable_events,
    min_failing_events,
    validate_counterfactual_rationale,
    validate_test_design_arithmetic,
)
from mizan.config import resolve_dataset_dir
from mizan.data import db, snapshot
from mizan.schemas import (
    ComparisonEntry,
    ConstraintSpec,
    DeliveryRecord,
    OptionCaps,
    OptionStats,
    OutcomeSummary,
    Request,
    ScopeInfo,
    SecondarySummary,
    Snapshot,
    TestPricing,
)


def _make_request(
    *,
    case_id: str = "case_t8a",
    as_of: str = "2026-06-15",
    decision_deadline: str = "2026-06-30",
    budget_usd: float = 100.0,
    objective: str = "cost_per_outcome",
    success_event: str = "qualifying_order",
    outcome_value_usd: float | None = None,
    secondary_operator: str = "<=",
    secondary_limit_pct: float = 10.0,
) -> Request:
    return Request(
        case_id=case_id,
        campaign_id="campaign_t8a",
        question="Synthetic analytics test request.",
        as_of=as_of,
        decision_deadline=decision_deadline,
        budget_usd=budget_usd,
        objective=objective,  # type: ignore[arg-type]
        success_event=success_event,
        outcome_value_usd=outcome_value_usd,
        secondary_metric="return_rate",
        secondary_operator=secondary_operator,  # type: ignore[arg-type]
        secondary_limit_pct=secondary_limit_pct,
    )


def _make_scope(
    scope_id: str = "scope_1",
    *,
    eligible: bool = True,
    max_spend_usd: float | None = None,
) -> ScopeInfo:
    return ScopeInfo(
        scope_id=scope_id,
        case_id="case_t8a",
        country="US",
        audience="All",
        platform="Meta",
        channel="Feed",
        eligible=eligible,
        max_spend_usd=max_spend_usd,
    )


def _make_option(
    *,
    ad_id: str = "ad_1",
    scope_id: str = "scope_1",
    spend_usd: float = 100.0,
    impressions: int = 4000,
    clicks: int = 200,
    interactions: int | None = 250,
    video_starts: int | None = None,
    outcome_val: int | None = 20,
    outcome_status: str = "confirmed",
    sec_num: int | None = 1,
    sec_den: int | None = 25,
    sec_status: str = "confirmed",
    sec_window_days: int | None = 7,
    operator: str = "<=",
    limit_pct: float = 10.0,
    ad_max_usd: float | None = None,
    scope_max_usd: float | None = None,
    deliveries: list[DeliveryRecord] | None = None,
) -> OptionStats:
    val_pct, meets = metrics.evaluate_secondary_limit(sec_num, sec_den, operator, limit_pct, sec_status)
    return OptionStats(
        ad_id=ad_id,
        scope_id=scope_id,
        ad_source="campaign",
        brand="SyntheticBrand",
        eligible=True,
        spend_usd=spend_usd,
        impressions=impressions,
        clicks=clicks,
        interactions=interactions,
        video_starts=video_starts,
        deliveries=deliveries
        if deliveries is not None
        else [
            DeliveryRecord(
                delivery_id=f"delivery_{ad_id}_{scope_id}",
                scope_id=scope_id,
                ad_id=ad_id,
                delivery_date="2026-06-10",
                impressions=impressions,
                clicks=clicks,
                interactions=interactions,
                video_starts=video_starts,
                spend_usd=spend_usd,
                outcome_count=outcome_val if outcome_status == "confirmed" else None,
                outcome_status=outcome_status,  # type: ignore[arg-type]
                outcome_settles_on="2026-06-18" if outcome_status == "pending" else None,
                secondary_numerator=sec_num if sec_status == "confirmed" else None,
                secondary_denominator=sec_den,
                secondary_window_days=sec_window_days,
                secondary_status=sec_status,  # type: ignore[arg-type]
                secondary_settles_on="2026-06-18" if sec_status == "pending" else None,
            )
        ],
        outcome=OutcomeSummary(
            value=outcome_val,
            status=outcome_status,  # type: ignore[arg-type]
            report_ids=["outcome-report_1"] if outcome_status != "unavailable" else [],
            settles_on="2026-06-18" if outcome_status == "pending" else None,
        ),
        secondary=SecondarySummary(
            metric="return_rate",
            numerator=sec_num if sec_status == "confirmed" else None,
            denominator=sec_den,
            window_days=sec_window_days,
            value_pct=val_pct,
            status=sec_status,  # type: ignore[arg-type]
            report_ids=["secondary-report_1"] if sec_status != "unavailable" else [],
            settles_on="2026-06-18" if sec_status == "pending" else None,
            operator=operator,  # type: ignore[arg-type]
            limit_pct=limit_pct,
            meets_limit=meets,
        ),
        caps=OptionCaps(ad_max_usd=ad_max_usd, scope_max_usd=scope_max_usd),
        source_ids=[scope_id, ad_id],
    )


def _find_g3_cache_path() -> Path | None:
    repo_root = Path(__file__).resolve().parent.parent.parent
    candidates = [
        repo_root / ".cache" / "sample_g3_v2.csv",
        repo_root.parent / "Mizan" / ".cache" / "sample_g3_v2.csv",
    ]
    for cand in candidates:
        if cand.exists():
            return cand
    return None


def test_max_tolerable_and_min_failing_events_all_operators() -> None:
    # <=: 2/25 = 8.0% passes, 3/25 = 12.0% fails
    assert max_tolerable_events(25, 10.0, "<=") == 2
    assert min_failing_events(25, 10.0, "<=") == 3

    # <: 1/25 = 4.0% < 8.0% passes, 2/25 = 8.0% fails strict <
    assert max_tolerable_events(25, 8.0, "<") == 1
    assert min_failing_events(25, 8.0, "<") == 2

    # >=: 15/16 = 93.75% >= 92.0% (1 miss), 14/16 = 87.5% fails (2 misses)
    assert max_tolerable_events(16, 92.0, ">=") == 1
    assert min_failing_events(16, 92.0, ">=") == 2

    # >: 16/16 = 100.0% > 93.75% (0 misses), 15/16 = 93.75% fails strict >
    assert max_tolerable_events(16, 93.75, ">") == 0
    assert min_failing_events(16, 93.75, ">") == 1

    # Boundary: denominator <= 0 returns None
    assert max_tolerable_events(0, 10.0, "<=") is None
    assert min_failing_events(0, 10.0, "<=") is None

    # Every operator matches metrics.evaluate_secondary_limit
    for op in ("<=", "<", ">=", ">"):
        den = 20
        lim = 15.0 if op in ("<=", "<") else 85.0
        mt = max_tolerable_events(den, lim, op)
        mf = min_failing_events(den, lim, op)
        assert mt is not None and mf is not None and mf == mt + 1
        pass_num = mt if op in ("<=", "<") else (den - mt)
        fail_num = mf if op in ("<=", "<") else (den - mf)
        assert metrics.evaluate_secondary_limit(pass_num, den, op, lim, "confirmed")[1] is True
        assert metrics.evaluate_secondary_limit(fail_num, den, op, lim, "confirmed")[1] is False


def test_pending_secondary_counterfactual_re_solves_and_computes_deltas() -> None:
    req = _make_request(budget_usd=100.0)
    # ad_1: CPO = 100/20 = $5.00 (confirmed)
    # ad_2: CPO = 100/40 = $2.50 (better!), but secondary pending
    opt1 = _make_option(ad_id="ad_1", scope_id="scope_1", spend_usd=100.0, outcome_val=20, sec_num=1, sec_den=50)
    opt2 = _make_option(
        ad_id="ad_2",
        scope_id="scope_2",
        spend_usd=100.0,
        outcome_val=40,
        sec_num=None,
        sec_den=40,
        sec_status="pending",
    )
    snap = Snapshot(
        request=req,
        scopes=[_make_scope("scope_1"), _make_scope("scope_2")],
        options=[opt1, opt2],
    )
    base = solver.solve(snap)
    assert base.allocations[0].ad_variant_id == "ad_1"

    cfs = analyze_counterfactuals(snap, solver_result=base)
    pend_cfs = [c for c in cfs if c.kind == "pending_secondary"]
    assert len(pend_cfs) == 1
    cf = pend_cfs[0]
    assert cf.ad_id == "ad_2"
    assert cf.changes_plan is True
    assert cf.base_allocation_usd == 0.0
    assert cf.counterfactual_allocation_usd == 100.0
    assert cf.allocation_delta_usd == 100.0
    assert cf.base_total_outcomes == 20.0
    assert cf.counterfactual_total_outcomes == 40.0
    assert cf.outcomes_delta == 20.0
    assert cf.base_blended_cpo_usd == 5.0
    assert cf.counterfactual_blended_cpo_usd == 2.5
    assert cf.blended_cpo_delta_usd == -2.5


def test_pending_primary_break_even_cpo() -> None:
    req = _make_request(budget_usd=100.0)
    # ad_1 funded at CPO = $5.00 (20 outcomes / $100)
    opt1 = _make_option(ad_id="ad_1", scope_id="scope_1", spend_usd=100.0, outcome_val=20, sec_num=1, sec_den=50)
    # ad_2 pending primary on $80 spend
    opt2 = _make_option(
        ad_id="ad_2",
        scope_id="scope_2",
        spend_usd=80.0,
        outcome_val=None,
        outcome_status="pending",
        sec_num=1,
        sec_den=40,
    )
    # ad_3 pending primary but already fails secondary -> cannot enter
    opt3 = _make_option(
        ad_id="ad_3",
        scope_id="scope_3",
        spend_usd=80.0,
        outcome_val=None,
        outcome_status="pending",
        sec_num=10,
        sec_den=40,
    )
    snap = Snapshot(
        request=req,
        scopes=[_make_scope("scope_1"), _make_scope("scope_2"), _make_scope("scope_3")],
        options=[opt1, opt2, opt3],
    )
    cfs = analyze_counterfactuals(snap)
    by_ad = {c.ad_id: c for c in cfs}
    assert by_ad["ad_2"].kind == "pending_primary"
    assert by_ad["ad_2"].changes_plan is True
    assert by_ad["ad_2"].break_even_cpo_usd == 5.0
    assert by_ad["ad_2"].break_even_outcomes == 16  # ceil(80 / 5)

    assert by_ad["ad_3"].kind == "pending_primary"
    assert by_ad["ad_3"].changes_plan is False
    assert by_ad["ad_3"].break_even_cpo_usd is None


def test_format_cap_and_validate_counterfactual_rationale() -> None:
    cfs = [
        Counterfactual(
            ad_id=f"ad_{i}",
            scope_id=f"scope_{i}",
            kind="pending_secondary",
            changes_plan=True,
            spend_usd=50.0,
            base_allocation_usd=0.0,
            counterfactual_allocation_usd=50.0,
            allocation_delta_usd=50.0,
            base_total_outcomes=10.0,
            counterfactual_total_outcomes=15.0,
            outcomes_delta=5.0,
            base_blended_cpo_usd=5.0,
            counterfactual_blended_cpo_usd=3.33,
            blended_cpo_delta_usd=-1.67,
            secondary_operator="<=",
            secondary_limit_pct=10.0,
        )
        for i in range(1, 5)
    ]
    text = format_counterfactual_sentences(cfs, max_sentences=2)
    assert text.startswith("What would change this plan:")
    # Count sentences after prefix
    body = text.split("What would change this plan:", 1)[1].strip()
    assert len([s for s in body.split(". ") if s.strip()]) == 2
    assert validate_counterfactual_rationale(text, cfs) == []

    # Catch invented number
    bad_text = text + " Also ad_9 would shift by $999.00."
    errs = validate_counterfactual_rationale(bad_text, cfs)
    assert len(errs) == 1
    assert "999.00" in errs[0]


def test_test_design_power_volume_lag_and_pricing_branches() -> None:
    # Verify two-proportion sample size math against explicit z-constants
    p1 = 0.10
    p2 = 0.12
    pbar = 0.11
    expected_n = math.ceil(
        (1.959964 * math.sqrt(2 * pbar * (1 - pbar)) + 0.841621 * math.sqrt(p1 * (1 - p1) + p2 * (1 - p2))) ** 2
        / ((p2 - p1) ** 2)
    )
    assert compute_two_proportion_sample_size(p1) == expected_n
    assert compute_two_proportion_sample_size(p1, mde_rel_lift=0.30) < expected_n

    req = _make_request(budget_usd=150.0, as_of="2026-06-15")
    # 2 distinct delivery days -> 4000 imps/day, 200 clicks/day; 20 outcomes / 400 clicks = 0.05 rate
    delivs = [
        DeliveryRecord(
            delivery_id="delivery_syn_1",
            scope_id="scope_1",
            ad_id="ad_1",
            delivery_date="2026-06-10",
            impressions=4000,
            clicks=200,
            spend_usd=50.0,
            outcome_count=10,
            outcome_status="confirmed",
            secondary_numerator=1,
            secondary_denominator=20,
            secondary_window_days=5,
            secondary_status="confirmed",
        ),
        DeliveryRecord(
            delivery_id="delivery_syn_2",
            scope_id="scope_1",
            ad_id="ad_1",
            delivery_date="2026-06-11",
            impressions=4000,
            clicks=200,
            spend_usd=50.0,
            outcome_count=10,
            outcome_status="confirmed",
            secondary_numerator=1,
            secondary_denominator=20,
            secondary_window_days=5,
            secondary_status="confirmed",
            secondary_settles_on="2026-06-16",  # 5-day lag from delivery_date when DB has no rows
        ),
    ]
    opt = _make_option(
        ad_id="ad_1",
        scope_id="scope_1",
        spend_usd=100.0,
        impressions=8000,
        clicks=400,
        outcome_val=20,
        sec_num=2,
        sec_den=40,
        sec_window_days=5,
        ad_max_usd=90.0,
        deliveries=delivs,
    )
    snap = Snapshot(request=req, scopes=[_make_scope("scope_1")], options=[opt])
    res = solver.solve(snap)
    assert res.unallocated_budget_usd == 60.0

    comp = ComparisonEntry(
        status="proposed",
        comparison_id=None,
        arms=["ad_1 control", "ad_1 new copy"],
        varied=["headline"],
        held_fixed=["audience", "placement"],
        decision_rule="Switch if the new copy lowers cost per order.",
    )

    # 1. Price-absent: cost fields MUST remain None
    design_no_price = design_proposed_test(comp, snap, res, spec=None)
    enriched_no_price = enrich_comparison_with_design(comp, snap, res, spec=None, design=design_no_price)
    assert design_no_price.rate_denominator == "clicks"
    assert design_no_price.rate_unit == "outcomes per click"
    assert design_no_price.alpha == DEFAULT_ALPHA
    assert design_no_price.power == DEFAULT_POWER
    assert design_no_price.mde_rel_lift == DEFAULT_MDE_REL_LIFT
    assert design_no_price.active_days_observed == 2
    assert design_no_price.reporting_lag_days == 5
    assert design_no_price.estimated_cost_usd is None
    assert design_no_price.available_for_test_usd is None
    assert design_no_price.fits_budget is None
    assert enriched_no_price.estimated_cost_usd is None
    assert enriched_no_price.available_for_test_usd is None
    assert enriched_no_price.fits_budget is None
    assert enriched_no_price.fits_deadline is None
    assert "Power design (" in (enriched_no_price.decision_rule or "")
    assert validate_test_design_arithmetic(enriched_no_price, design_no_price, snap, res, spec=None) == []

    # Validator catches invented price when spec has no pricing
    tampered_comp = enriched_no_price.model_copy(update={"estimated_cost_usd": 50.0})
    assert any("must be None" in e for e in validate_test_design_arithmetic(tampered_comp, design_no_price, snap, res, None))

    # 2. Price-present + deadline: cost and deadline fields populated accurately
    spec_priced = ConstraintSpec(
        test_pricing=TestPricing(arm_cost_usd=25.0, num_arms=2, one_time_fees_usd=5.0, delivery_days=2, reporting_days=5),
        test_deadline="2026-06-25",
    )
    design_priced = design_proposed_test(comp, snap, res, spec=spec_priced)
    enriched_priced = enrich_comparison_with_design(comp, snap, res, spec=spec_priced, design=design_priced)
    assert enriched_priced.estimated_cost_usd == 55  # 2*25 + 5
    assert enriched_priced.available_for_test_usd == 60  # 150 - 90
    assert enriched_priced.fits_budget is True
    assert enriched_priced.fits_deadline is True  # 2026-06-15 + (2 + 5) days = 2026-06-22 <= 2026-06-25
    assert validate_test_design_arithmetic(enriched_priced, design_priced, snap, res, spec=spec_priced) == []

    # Validator catches arithmetic tampering
    bad_design = design_priced.model_copy(update={"sample_size_per_arm": (design_priced.sample_size_per_arm or 0) + 10})
    assert len(validate_test_design_arithmetic(enriched_priced, bad_design, snap, res, spec=spec_priced)) >= 1


def test_test_design_video_denominator_and_unsettled_db_lag() -> None:
    req = _make_request(
        case_id="case_vid",
        success_event="video_completion",
        budget_usd=100.0,
    )
    opt = _make_option(
        ad_id="ad_v",
        scope_id="scope_1",
        impressions=5000,
        clicks=50,
        interactions=100,
        video_starts=1000,
        outcome_val=100,  # > clicks (50), valid on video_starts (1000)
        sec_window_days=3,
    )
    snap = Snapshot(request=req, scopes=[_make_scope("scope_1")], options=[opt])
    res = solver.solve(snap)
    design = design_proposed_test(None, snap, res)
    assert design.rate_denominator == "video_starts"
    assert design.rate_unit == "outcomes per video_start"
    assert design.baseline_rate == pytest.approx(0.10, abs=1e-6)

    # Real DB unsettled lag check: find one case with unsettled report in dataset
    reqs = db.load_requests(resolve_dataset_dir() / "sample_marketing_requests.csv")
    found_unsettled = False
    for r in reqs[:15]:
        s = snapshot.build(r.case_id, requests_csv=resolve_dataset_dir() / "sample_marketing_requests.csv")
        if any(o.secondary.status == "pending" for o in s.options):
            sr = solver.solve(s)
            d = design_proposed_test(None, s, sr)
            if d.reporting_lag_source == "unsettled_reports":
                assert d.reporting_lag_days > 0
                found_unsettled = True
                break
    assert found_unsettled


def test_all_37_samples_counterfactuals_and_g3_proposed_comparisons() -> None:
    dataset_dir = resolve_dataset_dir()
    reqs = db.load_requests(dataset_dir / "sample_marketing_requests.csv")
    assert len(reqs) == 37

    sentence_cases = 0
    val_failures = 0
    for req in reqs:
        snap = snapshot.build(req.case_id, requests_csv=dataset_dir / "sample_marketing_requests.csv")
        res = solver.solve(snap)
        cfs = analyze_counterfactuals(snap, solver_result=res)
        sent = format_counterfactual_sentences(cfs, max_sentences=2)
        if sent:
            sentence_cases += 1
            assert sent.startswith("What would change this plan:")
        errs = validate_counterfactual_rationale(sent, cfs)
        if errs:
            val_failures += 1

    assert val_failures == 0
    assert sentence_cases >= 30

    g3_path = _find_g3_cache_path()
    if g3_path is None:
        pytest.skip(".cache/sample_g3_v2.csv not present in worktree checkout")

    with g3_path.open("r", encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))

    proposed_count = 0
    computed_count = 0
    with_price_count = 0
    without_price_count = 0
    for row in rows:
        cid = row["case_id"]
        comps = [ComparisonEntry.model_validate(c) for c in json.loads(row["comparisons_json"])]
        for comp in comps:
            if comp.status != "proposed":
                continue
            proposed_count += 1
            snap = snapshot.build(cid, requests_csv=dataset_dir / "sample_marketing_requests.csv")
            res = solver.solve(snap)
            spec: ConstraintSpec | None = None
            if comp.estimated_cost_usd is not None:
                with_price_count += 1
                num_arms = max(1, len(comp.arms))
                spec = ConstraintSpec(
                    test_pricing=TestPricing(
                        arm_cost_usd=float(comp.estimated_cost_usd) / float(num_arms),
                        num_arms=num_arms,
                    )
                )
            else:
                without_price_count += 1

            design = design_proposed_test(comp, snap, res, spec)
            enriched = enrich_comparison_with_design(comp, snap, res, spec, design=design)
            if design.sample_size_per_arm is not None:
                computed_count += 1
            if spec is None:
                assert enriched.estimated_cost_usd is None
                assert enriched.available_for_test_usd is None
                assert enriched.fits_budget is None
            else:
                assert enriched.estimated_cost_usd is not None
                assert enriched.available_for_test_usd is not None
                assert enriched.fits_budget is not None
            assert validate_test_design_arithmetic(enriched, design, snap, res, spec) == []

    assert proposed_count == 3
    assert computed_count == 3
    assert with_price_count == 1
    assert without_price_count == 2
