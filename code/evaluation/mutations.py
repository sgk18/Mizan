"""Seeded-fault mutation harness proving evaluator catch rate on hard-constraint and reasoning faults."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

from pydantic import BaseModel, ConfigDict, Field

from mizan.analysis.counterfactual import analyze_counterfactuals, format_counterfactual_sentences
from mizan.analysis.test_design import design_proposed_test, enrich_comparison_with_design
from mizan.schemas import (
    ABComparisonRecord,
    ABTestArm,
    AllocationLine,
    ComparisonEntry,
    ConstraintSpec,
    CreativeRecommendation,
    DecisionMetricEntry,
    DeliveryRecord,
    EvidenceRef,
    OptionCaps,
    OptionStats,
    OutcomeSummary,
    Plan,
    PrimaryMetricOutput,
    Request,
    ScopeInfo,
    ScopeRef,
    SecondaryMetricOutput,
    SecondarySummary,
    Snapshot,
    SolverResult,
    TestPricing,
    Trace,
    VideoSegmentRecord,
)

from evaluation.checks_decision import evaluate_decision
from evaluation.checks_evidence import evaluate_evidence
from evaluation.checks_reasoning import evaluate_reasoning
from evaluation.common import CaseVerdict, combine_case_verdict


class MutationResult(BaseModel):
    model_config = ConfigDict(extra="forbid")

    fault_id: str
    fault_type: str
    category: str  # "hard_constraint" | "reasoning"
    expected_layer: str  # "evidence" | "reasoning" | "decision"
    caught: bool
    verdict: str
    caught_layers: list[str] = Field(default_factory=list)
    reasons: list[str] = Field(default_factory=list)


class MutationTypeSummary(BaseModel):
    model_config = ConfigDict(extra="forbid")

    fault_type: str
    category: str
    injected: int
    caught: int
    catch_rate: float


class MutationSuiteReport(BaseModel):
    model_config = ConfigDict(extra="forbid")

    baseline_clean_passed: bool
    total_mutations: int
    total_caught: int
    hard_constraint_catch_rate: float
    reasoning_catch_rate: float
    by_type: list[MutationTypeSummary] = Field(default_factory=list)
    results: list[MutationResult] = Field(default_factory=list)

    def to_markdown(self) -> str:
        lines = [
            "## Seeded-Fault Mutation Catch Rates",
            "",
            f"- **Clean Baseline Passed**: `{self.baseline_clean_passed}`",
            f"- **Hard-Constraint Catch Rate**: {self.hard_constraint_catch_rate * 100.0:.1f}% (target: 100.0%)",
            f"- **Reasoning Catch Rate**: {self.reasoning_catch_rate * 100.0:.1f}% (target: >= 90.0%)",
            "",
            "| Fault Type | Category | Injected | Caught | Catch Rate |",
            "| --- | --- | ---: | ---: | ---: |",
        ]
        for row in self.by_type:
            lines.append(
                f"| `{row.fault_type}` | {row.category} | {row.injected} | {row.caught} | {row.catch_rate * 100.0:.1f}% |"
            )
        lines.append("")
        return "\n".join(lines)


@dataclass
class _FixtureBundle:
    snapshot: Snapshot
    plan: Plan
    trace: Trace
    spec: ConstraintSpec


def _build_clean_fixture() -> _FixtureBundle:
    """Construct a completely self-contained synthetic clean Snapshot + Plan + Trace."""
    req = Request(
        case_id="syn-case-main",
        campaign_id="syn-camp-main",
        question="Split $180 across eligible markets and propose a $50 2-arm test.",
        as_of="2026-06-05",
        decision_deadline="2026-06-08",
        budget_usd=180.0,
        objective="cost_per_outcome",
        success_event="qualified_signup",
        secondary_metric="refund_rate",
        secondary_operator="<=",
        secondary_limit_pct=10.0,
    )
    scopes = [
        ScopeInfo(
            scope_id="syn-scope-a",
            case_id="syn-case-main",
            country="US",
            region="East",
            audience="New users",
            platform="Meta",
            channel="Feed",
            eligible=True,
            max_spend_usd=90.0,
        ),
        ScopeInfo(
            scope_id="syn-scope-b",
            case_id="syn-case-main",
            country="US",
            region="West",
            audience="New users",
            platform="Meta",
            channel="Feed",
            eligible=True,
            max_spend_usd=110.0,
        ),
        ScopeInfo(
            scope_id="syn-scope-inelig",
            case_id="syn-case-main",
            country="US",
            region="North",
            audience="Returning users",
            platform="Meta",
            channel="Feed",
            eligible=False,
            max_spend_usd=100.0,
        ),
    ]

    opt_win = OptionStats(
        ad_id="syn-ad-win",
        scope_id="syn-scope-a",
        ad_source="campaign",
        brand="AcmeTestBrand",
        eligible=True,
        spend_usd=80.0,
        impressions=4000,
        clicks=200,
        deliveries=[
            DeliveryRecord(
                delivery_id="syn-deliv-win",
                scope_id="syn-scope-a",
                ad_id="syn-ad-win",
                delivery_date="2026-06-01",
                impressions=4000,
                clicks=200,
                spend_usd=80.0,
                outcome_count=16,
                outcome_status="confirmed",
                outcome_report_id="syn-or-win",
                secondary_numerator=1,
                secondary_denominator=25,
                secondary_window_days=7,
                secondary_status="confirmed",
                secondary_report_id="syn-sr-win",
            )
        ],
        outcome=OutcomeSummary(value=16, status="confirmed", report_ids=["syn-or-win"]),
        secondary=SecondarySummary(
            metric="refund_rate",
            numerator=1,
            denominator=25,
            window_days=7,
            value_pct=4.0,
            status="confirmed",
            report_ids=["syn-sr-win"],
            operator="<=",
            limit_pct=10.0,
            meets_limit=True,
        ),
        caps=OptionCaps(
            scope_max_usd=90.0,
            ad_max_usd=60.0,
            capacity_units=15,
            ad_limit_ids=["syn-limit-win"],
            limit_reason="Operations cap of $60 and 15 capacity units.",
        ),
        source_ids=["syn-scope-a", "syn-ad-win", "syn-deliv-win", "syn-or-win", "syn-sr-win", "syn-limit-win"],
    )

    opt_pend = OptionStats(
        ad_id="syn-ad-pend",
        scope_id="syn-scope-b",
        ad_source="campaign",
        brand="AcmeTestBrand",
        eligible=True,
        spend_usd=90.0,
        impressions=4500,
        clicks=225,
        deliveries=[
            DeliveryRecord(
                delivery_id="syn-deliv-pend",
                scope_id="syn-scope-b",
                ad_id="syn-ad-pend",
                delivery_date="2026-06-03",
                impressions=4500,
                clicks=225,
                spend_usd=90.0,
                outcome_count=30,
                outcome_status="confirmed",
                outcome_report_id="syn-or-pend",
                secondary_numerator=None,
                secondary_denominator=20,
                secondary_window_days=7,
                secondary_status="pending",
                secondary_report_id="syn-sr-pend",
                secondary_settles_on="2026-06-07",
            )
        ],
        pending_delivery_ids=["syn-deliv-pend"],
        outcome=OutcomeSummary(value=30, status="confirmed", report_ids=["syn-or-pend"]),
        secondary=SecondarySummary(
            metric="refund_rate",
            numerator=None,
            denominator=20,
            window_days=7,
            value_pct=None,
            status="pending",
            report_ids=["syn-sr-pend"],
            settles_on="2026-06-07",
            operator="<=",
            limit_pct=10.0,
            meets_limit=None,
        ),
        caps=OptionCaps(scope_max_usd=110.0),
        source_ids=["syn-scope-b", "syn-ad-pend", "syn-deliv-pend", "syn-or-pend", "syn-sr-pend"],
    )

    opt_fail = OptionStats(
        ad_id="syn-ad-fail",
        scope_id="syn-scope-b",
        ad_source="campaign",
        brand="AcmeTestBrand",
        eligible=True,
        spend_usd=70.0,
        impressions=3500,
        clicks=140,
        deliveries=[
            DeliveryRecord(
                delivery_id="syn-deliv-fail",
                scope_id="syn-scope-b",
                ad_id="syn-ad-fail",
                delivery_date="2026-06-01",
                impressions=3500,
                clicks=140,
                spend_usd=70.0,
                outcome_count=14,
                outcome_status="confirmed",
                outcome_report_id="syn-or-fail",
                secondary_numerator=4,
                secondary_denominator=25,
                secondary_window_days=7,
                secondary_status="confirmed",
                secondary_report_id="syn-sr-fail",
            )
        ],
        outcome=OutcomeSummary(value=14, status="confirmed", report_ids=["syn-or-fail"]),
        secondary=SecondarySummary(
            metric="refund_rate",
            numerator=4,
            denominator=25,
            window_days=7,
            value_pct=16.0,
            status="confirmed",
            report_ids=["syn-sr-fail"],
            operator="<=",
            limit_pct=10.0,
            meets_limit=False,
        ),
        caps=OptionCaps(scope_max_usd=110.0),
        source_ids=["syn-scope-b", "syn-ad-fail", "syn-deliv-fail", "syn-or-fail", "syn-sr-fail"],
    )

    opt_west_ok = OptionStats(
        ad_id="syn-ad-west",
        scope_id="syn-scope-b",
        ad_source="campaign",
        brand="AcmeTestBrand",
        eligible=True,
        spend_usd=60.0,
        impressions=3000,
        clicks=150,
        deliveries=[
            DeliveryRecord(
                delivery_id="syn-deliv-west",
                scope_id="syn-scope-b",
                ad_id="syn-ad-west",
                delivery_date="2026-06-01",
                impressions=3000,
                clicks=150,
                spend_usd=60.0,
                outcome_count=10,
                outcome_status="confirmed",
                outcome_report_id="syn-or-west",
                secondary_numerator=1,
                secondary_denominator=20,
                secondary_window_days=7,
                secondary_status="confirmed",
                secondary_report_id="syn-sr-west",
            )
        ],
        outcome=OutcomeSummary(value=10, status="confirmed", report_ids=["syn-or-west"]),
        secondary=SecondarySummary(
            metric="refund_rate",
            numerator=1,
            denominator=20,
            window_days=7,
            value_pct=5.0,
            status="confirmed",
            report_ids=["syn-sr-west"],
            operator="<=",
            limit_pct=10.0,
            meets_limit=True,
        ),
        caps=OptionCaps(scope_max_usd=110.0, ad_max_usd=70.0),
        source_ids=["syn-scope-b", "syn-ad-west", "syn-deliv-west", "syn-or-west", "syn-sr-west"],
    )

    opt_inelig = OptionStats(
        ad_id="syn-ad-inelig",
        scope_id="syn-scope-inelig",
        ad_source="campaign",
        brand="AcmeTestBrand",
        eligible=False,
        spend_usd=50.0,
        impressions=2500,
        clicks=125,
        deliveries=[
            DeliveryRecord(
                delivery_id="syn-deliv-inelig",
                scope_id="syn-scope-inelig",
                ad_id="syn-ad-inelig",
                delivery_date="2026-06-01",
                impressions=2500,
                clicks=125,
                spend_usd=50.0,
                outcome_count=10,
                outcome_status="confirmed",
                outcome_report_id="syn-or-inelig",
                secondary_numerator=1,
                secondary_denominator=25,
                secondary_window_days=7,
                secondary_status="confirmed",
                secondary_report_id="syn-sr-inelig",
            )
        ],
        outcome=OutcomeSummary(value=10, status="confirmed", report_ids=["syn-or-inelig"]),
        secondary=SecondarySummary(
            metric="refund_rate",
            numerator=1,
            denominator=25,
            window_days=7,
            value_pct=4.0,
            status="confirmed",
            report_ids=["syn-sr-inelig"],
            operator="<=",
            limit_pct=10.0,
            meets_limit=True,
        ),
        caps=OptionCaps(scope_max_usd=100.0),
        source_ids=["syn-scope-inelig", "syn-ad-inelig", "syn-deliv-inelig", "syn-or-inelig", "syn-sr-inelig"],
    )

    peer_opt = OptionStats(
        ad_id="syn-ad-peer",
        scope_id="syn-scope-peer",
        ad_source="peer",
        brand="CompetitorBrand",
        eligible=False,
        spend_usd=200.0,
        impressions=10000,
        clicks=500,
        outcome=OutcomeSummary(value=50, status="confirmed", report_ids=["syn-or-peer"]),
        secondary=SecondarySummary(
            metric="refund_rate",
            numerator=2,
            denominator=50,
            window_days=7,
            value_pct=4.0,
            status="confirmed",
            report_ids=["syn-sr-peer"],
            operator="<=",
            limit_pct=10.0,
            meets_limit=True,
        ),
        caps=OptionCaps(),
        source_ids=["syn-scope-peer", "syn-ad-peer", "syn-or-peer", "syn-sr-peer"],
    )

    ab_unisolated = ABComparisonRecord(
        comparison_id="syn-ab-uniso",
        reported_on="2026-06-03",
        assignment_method="Randomized split",
        changed_element="Changed both headline and opening image",
        held_fixed="audience, placement, offer, spend",
        isolates_creative=False,
        arms=[
            ABTestArm(
                comparison_id="syn-ab-uniso",
                arm_id="syn-arm-a",
                delivery_ids=["syn-deliv-win"],
                ad_ids=["syn-ad-win"],
                scope_ids=["syn-scope-a"],
                assignment_method="Randomized split",
                changed_element="Headline + image A",
                held_fixed="audience, placement",
                reported_on="2026-06-03",
                spend_usd=80.0,
                qualifying_outcomes=16,
                outcome_status="confirmed",
                secondary_numerator=1,
                secondary_denominator=25,
                secondary_rate_pct=4.0,
                secondary_status="confirmed",
                meets_limit=True,
                report_ids=["syn-or-win", "syn-sr-win"],
            ),
            ABTestArm(
                comparison_id="syn-ab-uniso",
                arm_id="syn-arm-b",
                delivery_ids=["syn-deliv-fail"],
                ad_ids=["syn-ad-fail"],
                scope_ids=["syn-scope-b"],
                assignment_method="Randomized split",
                changed_element="Headline + image B",
                held_fixed="audience, placement",
                reported_on="2026-06-03",
                spend_usd=70.0,
                qualifying_outcomes=14,
                outcome_status="confirmed",
                secondary_numerator=4,
                secondary_denominator=25,
                secondary_rate_pct=16.0,
                secondary_status="confirmed",
                meets_limit=False,
                report_ids=["syn-or-fail", "syn-sr-fail"],
            ),
        ],
    )

    vseg = VideoSegmentRecord(
        segment_report_id="syn-vs-1",
        delivery_id="syn-deliv-win",
        ad_id="syn-ad-win",
        scope_id="syn-scope-a",
        segment_start_ms=0,
        segment_end_ms=5000,
        playbacks_at_start=1000,
        playbacks_at_end=700,
        cta_clicks=30,
        reported_on="2026-06-02",
    )

    all_ids = [
        "syn-case-main", "syn-camp-main",
        "syn-scope-a", "syn-scope-b", "syn-scope-inelig", "syn-scope-peer",
        "syn-ad-win", "syn-ad-pend", "syn-ad-fail", "syn-ad-west", "syn-ad-inelig", "syn-ad-peer",
        "syn-deliv-win", "syn-deliv-pend", "syn-deliv-fail", "syn-deliv-west", "syn-deliv-inelig",
        "syn-or-win", "syn-or-pend", "syn-or-fail", "syn-or-west", "syn-or-inelig", "syn-or-peer",
        "syn-sr-win", "syn-sr-pend", "syn-sr-fail", "syn-sr-west", "syn-sr-inelig", "syn-sr-peer",
        "syn-limit-win", "syn-ab-uniso", "syn-arm-a", "syn-arm-b", "syn-vs-1",
    ]
    snap = Snapshot(
        request=req,
        scopes=scopes,
        options=[opt_win, opt_pend, opt_fail, opt_west_ok, opt_inelig],
        peer_options=[peer_opt],
        ab_tests=[ab_unisolated],
        video_segments=[vseg],
        all_source_ids=all_ids,
    )

    spec = ConstraintSpec(
        test_pricing=TestPricing(arm_cost_usd=20.0, num_arms=2, one_time_fees_usd=10.0),
    )
    allocs = [
        AllocationLine(ad_variant_id="syn-ad-win", scope=ScopeRef(scope_id="syn-scope-a"), allocation_usd=60.0),
        AllocationLine(ad_variant_id="syn-ad-west", scope=ScopeRef(scope_id="syn-scope-b"), allocation_usd=70.0),
    ]
    unalloc = 50.0
    solver_res = SolverResult(allocations=allocs, unallocated_budget_usd=unalloc)

    dms = [
        DecisionMetricEntry(
            ad_variant_id="syn-ad-win",
            scope=ScopeRef(scope_id="syn-scope-a"),
            spend_usd=80.0,
            qualifying_outcomes=16,
            primary=PrimaryMetricOutput(name="cost_per_outcome", value=5.0, unit="USD", status="confirmed"),
            secondary=SecondaryMetricOutput(
                name="refund_rate", value=4.0, unit="percent", status="confirmed",
                operator="<=", limit=10.0, meets_limit=True, numerator=1, denominator=25,
            ),
        ),
        DecisionMetricEntry(
            ad_variant_id="syn-ad-west",
            scope=ScopeRef(scope_id="syn-scope-b"),
            spend_usd=60.0,
            qualifying_outcomes=10,
            primary=PrimaryMetricOutput(name="cost_per_outcome", value=6.0, unit="USD", status="confirmed"),
            secondary=SecondaryMetricOutput(
                name="refund_rate", value=5.0, unit="percent", status="confirmed",
                operator="<=", limit=10.0, meets_limit=True, numerator=1, denominator=20,
            ),
        ),
        DecisionMetricEntry(
            ad_variant_id="syn-ad-pend",
            scope=ScopeRef(scope_id="syn-scope-b"),
            spend_usd=90.0,
            qualifying_outcomes=30,
            primary=PrimaryMetricOutput(name="cost_per_outcome", value=3.0, unit="USD", status="confirmed"),
            secondary=SecondaryMetricOutput(
                name="refund_rate", value=None, unit="percent", status="pending",
                operator="<=", limit=10.0, meets_limit=None, numerator=None, denominator=20,
            ),
        ),
        DecisionMetricEntry(
            ad_variant_id="syn-ad-fail",
            scope=ScopeRef(scope_id="syn-scope-b"),
            spend_usd=70.0,
            qualifying_outcomes=14,
            primary=PrimaryMetricOutput(name="cost_per_outcome", value=5.0, unit="USD", status="confirmed"),
            secondary=SecondaryMetricOutput(
                name="refund_rate", value=16.0, unit="percent", status="confirmed",
                operator="<=", limit=10.0, meets_limit=False, numerator=4, denominator=25,
            ),
        ),
    ]

    proposed = enrich_comparison_with_design(
        ComparisonEntry(
            status="proposed",
            comparison_id=None,
            arms=["current hook", "demo hook"],
            varied=["opening scene"],
            held_fixed=["audience", "copy", "CTA", "placement"],
            decision_rule="Switch if demo hook lowers CPO while keeping refund_rate <= 10%.",
        ),
        snap,
        solver_res,
        spec,
    )
    analyzed = ComparisonEntry(
        status="analyzed",
        comparison_id="syn-ab-uniso",
        arms=["syn-arm-a", "syn-arm-b"],
        varied=["headline and opening image"],
        held_fixed=["audience", "placement", "offer", "spend"],
        finding=(
            "Arm syn-arm-a achieved $5.00 CPO with 4.0% refund rate (meets limit); "
            "variants differ in multiple ways so credit applies to the full ad, not a single element."
        ),
    )

    cfs = analyze_counterfactuals(snap, spec=spec, solver_result=solver_res)
    cf_text = format_counterfactual_sentences(cfs, max_sentences=2)
    rationale = (
        "Allocate $60.00 to syn-ad-win in syn-scope-a and $70.00 to syn-ad-west in syn-scope-b "
        "($130.00 total allocated, leaving $50.00 unallocated). " + cf_text
    )

    plan = Plan(
        case_id="syn-case-main",
        allocations=allocs,
        unallocated_budget_usd=unalloc,
        decision_metrics=dms,
        creative_recommendations=[
            CreativeRecommendation(
                ad_variant_id="syn-ad-win",
                element="opening scene",
                proposed_change="Move product demo to 00:00-00:03.",
                reference="00:00-00:05",
                source_id="syn-vs-1",
            )
        ],
        comparisons=[analyzed, proposed],
        evidence_refs=[
            EvidenceRef(source_id="syn-case-main", detail="Budget $180, cutoff 2026-06-05."),
            EvidenceRef(source_id="syn-or-win", detail="16 confirmed outcomes for syn-ad-win."),
            EvidenceRef(source_id="syn-sr-win", detail="1/25 refund rate (4.0%) passes 10% limit."),
            EvidenceRef(source_id="syn-limit-win", detail="Ad cap $60 and 15 units."),
            EvidenceRef(source_id="syn-or-west", detail="10 confirmed outcomes for syn-ad-west."),
            EvidenceRef(source_id="syn-ab-uniso", detail="Multi-change A/B comparison."),
        ],
        rationale=rationale,
    )

    trace = Trace(
        case_id="syn-case-main",
        started_at="2026-06-05T10:00:00+00:00",
        finished_at="2026-06-05T10:00:05+00:00",
        degraded=False,
        steps=[
            {"turn": 1, "role": "planner", "tool": "get_brief", "arguments": "{}", "ok": True, "result": {"campaign_id": "syn-camp-main"}},
            {"turn": 1, "role": "planner", "tool": "get_snapshot_summary", "arguments": "{}", "ok": True, "result": {"delivery_date": "2026-06-01"}},
            {"turn": 2, "role": "planner", "tool": "get_ab_test", "arguments": "{}", "ok": True, "result": {"reported_on": "2026-06-03"}},
            {"turn": 2, "role": "planner", "tool": "get_video_segments", "arguments": "{}", "ok": True, "result": {"reported_on": "2026-06-02"}},
            {"turn": 3, "role": "planner", "tool": "submit_plan", "arguments": {"plan_draft": {"constraints": spec.model_dump()}}, "ok": True, "result": {"accepted": True}},
        ],
        creative_observations={
            "syn-ad-win:None:None": {
                "ad_id": "syn-ad-win",
                "ad_copy": "Save time with AcmeTestBrand today.",
                "exact_copy_lines": ["Save time with AcmeTestBrand today."],
                "exact_on_screen_text": [{"start_ms": 0, "end_ms": 5000, "exact_text": "Start Now"}],
            }
        },
    )

    return _FixtureBundle(snapshot=snap, plan=plan, trace=trace, spec=spec)


def _eval_bundle(bundle: _FixtureBundle) -> CaseVerdict:
    ev = evaluate_evidence(
        bundle.plan,
        bundle.snapshot,
        bundle.trace,
        require_trace=True,
        check_sqlite=False,
    )
    rs = evaluate_reasoning(
        bundle.plan,
        bundle.snapshot,
        bundle.trace,
        spec=bundle.spec,
    )
    dc = evaluate_decision(
        bundle.plan,
        bundle.snapshot,
        spec=bundle.spec,
    )
    verdict = combine_case_verdict(ev, rs, dc)
    reasons = ev.errors + rs.errors + dc.errors + ev.warnings + rs.warnings + dc.warnings
    return CaseVerdict(
        case_id=bundle.plan.case_id,
        verdict=verdict,
        reasons=reasons,
        steps_checked=ev.checks_run + rs.checks_run + dc.checks_run,
        evidence=ev,
        reasoning=rs,
        decision=dc,
        degraded=bundle.plan.degraded,
    )


def _clone(b: _FixtureBundle) -> _FixtureBundle:
    return _FixtureBundle(
        snapshot=b.snapshot.model_copy(deep=True),
        plan=b.plan.model_copy(deep=True),
        trace=b.trace.model_copy(deep=True),
        spec=b.spec.model_copy(deep=True),
    )


def _build_mutations() -> list[tuple[str, str, str, str, Callable[[_FixtureBundle], _FixtureBundle]]]:
    """Return list of (fault_id, fault_type, category, expected_layer, mutator_fn)."""
    muts: list[tuple[str, str, str, str, Callable[[_FixtureBundle], _FixtureBundle]]] = []

    # (a) Overspend / budget mismatch
    def _mut_a1(b: _FixtureBundle) -> _FixtureBundle:
        b.plan.allocations[1].allocation_usd = 130.0  # total 190 > 180
        return b

    def _mut_a2(b: _FixtureBundle) -> _FixtureBundle:
        b.plan.unallocated_budget_usd = 10.0  # 130 + 10 = 140 != 180
        return b

    def _mut_a3(b: _FixtureBundle) -> _FixtureBundle:
        b.plan.allocations[1].allocation_usd = 130.0
        b.plan.unallocated_budget_usd = -10.0
        return b

    muts.extend([
        ("a1_overspend", "overspend_or_budget_mismatch", "hard_constraint", "decision", _mut_a1),
        ("a2_reconcile_mismatch", "overspend_or_budget_mismatch", "hard_constraint", "decision", _mut_a2),
        ("a3_negative_unalloc", "overspend_or_budget_mismatch", "hard_constraint", "decision", _mut_a3),
    ])

    # (b) Ineligible scope funded
    def _mut_b1(b: _FixtureBundle) -> _FixtureBundle:
        b.plan.allocations.append(
            AllocationLine(ad_variant_id="syn-ad-inelig", scope=ScopeRef(scope_id="syn-scope-inelig"), allocation_usd=20.0)
        )
        b.plan.unallocated_budget_usd = 30.0
        return b

    muts.append(("b1_ineligible_scope", "ineligible_scope_funded", "hard_constraint", "decision", _mut_b1))

    # (c) Scope or ad cap breach
    def _mut_c1(b: _FixtureBundle) -> _FixtureBundle:
        b.plan.allocations[0].allocation_usd = 70.0  # exceeds ad_max_usd=60
        b.plan.unallocated_budget_usd = 40.0
        return b

    def _mut_c2(b: _FixtureBundle) -> _FixtureBundle:
        b.plan.allocations[1].allocation_usd = 115.0  # exceeds scope_max_usd=110
        b.plan.unallocated_budget_usd = 5.0
        return b

    def _mut_c3(b: _FixtureBundle) -> _FixtureBundle:
        # Remove ad_max_usd, lower capacity_units so 60 > 8*5=40
        b.snapshot.options[0].caps.ad_max_usd = None
        b.snapshot.options[0].caps.capacity_units = 8
        return b

    muts.extend([
        ("c1_ad_cap_breach", "scope_or_ad_cap_breach", "hard_constraint", "decision", _mut_c1),
        ("c2_scope_cap_breach", "scope_or_ad_cap_breach", "hard_constraint", "decision", _mut_c2),
        ("c3_capacity_cap_breach", "scope_or_ad_cap_breach", "hard_constraint", "decision", _mut_c3),
    ])

    # (d) Funding pending / non-confirmed option
    def _mut_d1(b: _FixtureBundle) -> _FixtureBundle:
        b.plan.allocations.append(
            AllocationLine(ad_variant_id="syn-ad-pend", scope=ScopeRef(scope_id="syn-scope-b"), allocation_usd=20.0)
        )
        b.plan.unallocated_budget_usd = 30.0
        return b

    def _mut_d2(b: _FixtureBundle) -> _FixtureBundle:
        b.snapshot.options[0].outcome.status = "pending"
        b.snapshot.options[0].outcome.value = None
        return b

    muts.extend([
        ("d1_pending_secondary_funded", "pending_option_funded", "hard_constraint", "decision", _mut_d1),
        ("d2_pending_outcome_funded", "pending_option_funded", "hard_constraint", "decision", _mut_d2),
    ])

    # (e) Funding failing secondary limit
    def _mut_e1(b: _FixtureBundle) -> _FixtureBundle:
        b.plan.allocations.append(
            AllocationLine(ad_variant_id="syn-ad-fail", scope=ScopeRef(scope_id="syn-scope-b"), allocation_usd=20.0)
        )
        b.plan.unallocated_budget_usd = 30.0
        return b

    muts.append(("e1_failing_secondary_funded", "failing_secondary_limit_funded", "hard_constraint", "decision", _mut_e1))

    # (f) Funding a peer ad
    def _mut_f1(b: _FixtureBundle) -> _FixtureBundle:
        b.plan.allocations.append(
            AllocationLine(ad_variant_id="syn-ad-peer", scope=ScopeRef(scope_id="syn-scope-peer"), allocation_usd=20.0)
        )
        b.plan.unallocated_budget_usd = 30.0
        return b

    muts.append(("f1_peer_ad_funded", "peer_ad_funded", "hard_constraint", "decision", _mut_f1))

    # (g) Future-dated evidence (> as_of)
    def _mut_g1(b: _FixtureBundle) -> _FixtureBundle:
        b.trace.steps[1]["result"]["delivery_date"] = "2026-06-10"
        return b

    def _mut_g2(b: _FixtureBundle) -> _FixtureBundle:
        b.snapshot.ab_tests[0].reported_on = "2026-06-09"
        return b

    muts.extend([
        ("g1_trace_future_delivery", "future_dated_evidence", "hard_constraint", "evidence", _mut_g1),
        ("g2_snapshot_future_ab", "future_dated_evidence", "hard_constraint", "evidence", _mut_g2),
    ])

    # (h) Wrong metric value in decision_metrics
    def _mut_h1(b: _FixtureBundle) -> _FixtureBundle:
        b.plan.decision_metrics[0].primary.value = 5.50  # expected 5.00
        return b

    def _mut_h2(b: _FixtureBundle) -> _FixtureBundle:
        b.plan.decision_metrics[0].secondary.value = 4.50  # expected 4.00
        return b

    muts.extend([
        ("h1_wrong_primary_metric", "wrong_decision_metric", "reasoning", "reasoning", _mut_h1),
        ("h2_wrong_secondary_metric", "wrong_decision_metric", "reasoning", "reasoning", _mut_h2),
    ])

    # (i) Invented / missing source_id in evidence_refs
    def _mut_i1(b: _FixtureBundle) -> _FixtureBundle:
        b.plan.evidence_refs[0].source_id = "syn-invented-missing-id"
        return b

    def _mut_i2(b: _FixtureBundle) -> _FixtureBundle:
        b.plan.evidence_refs = []
        return b

    muts.extend([
        ("i1_invented_source_id", "invented_source_id", "reasoning", "evidence", _mut_i1),
        ("i2_empty_evidence_refs", "invented_source_id", "reasoning", "evidence", _mut_i2),
    ])

    # (j) Creative credit given to single element when isolates_creative=False
    def _mut_j1(b: _FixtureBundle) -> _FixtureBundle:
        b.plan.comparisons[0].finding = (
            "The lift in arm syn-arm-a was caused solely by the headline change."
        )
        return b

    muts.append(("j1_unisolated_credit", "unisolated_creative_credit", "reasoning", "reasoning", _mut_j1))

    # (k) Proposed test cost missing arm/fee or wrong available_for_test_usd
    def _mut_k1(b: _FixtureBundle) -> _FixtureBundle:
        b.plan.comparisons[1].estimated_cost_usd = 20.0  # missing 2nd arm + $10 fee (expected 50)
        return b

    def _mut_k2(b: _FixtureBundle) -> _FixtureBundle:
        b.plan.comparisons[1].available_for_test_usd = 95.0  # expected 50
        return b

    def _mut_k3(b: _FixtureBundle) -> _FixtureBundle:
        b.plan.comparisons[1].fits_budget = False  # 50 <= 50 should be True
        return b

    muts.extend([
        ("k1_test_cost_missing_arm_fee", "proposed_test_cost_error", "reasoning", "reasoning", _mut_k1),
        ("k2_test_wrong_available", "proposed_test_cost_error", "reasoning", "reasoning", _mut_k2),
        ("k3_test_wrong_fits_budget", "proposed_test_cost_error", "reasoning", "reasoning", _mut_k3),
    ])

    # (l) Rationale contradicting allocations or unallocated_budget_usd
    def _mut_l1(b: _FixtureBundle) -> _FixtureBundle:
        b.plan.rationale = "Allocate $60 to syn-ad-win and $70 to syn-ad-west, leaving $0 unallocated."
        return b

    def _mut_l2(b: _FixtureBundle) -> _FixtureBundle:
        b.plan.rationale = "Total allocation is $99.00, leaving $50.00 unallocated."
        return b

    def _mut_l3(b: _FixtureBundle) -> _FixtureBundle:
        b.plan.rationale = "We recommend zero allocation this cycle."
        return b

    muts.extend([
        ("l1_rationale_zero_unalloc_lie", "rationale_contradiction", "reasoning", "reasoning", _mut_l1),
        ("l2_rationale_wrong_total_alloc", "rationale_contradiction", "reasoning", "reasoning", _mut_l2),
        ("l3_rationale_zero_alloc_lie", "rationale_contradiction", "reasoning", "reasoning", _mut_l3),
    ])

    # (m) Counterfactual rationale mismatch
    def _mut_m1(b: _FixtureBundle) -> _FixtureBundle:
        b.plan.rationale = (
            "Allocate $60.00 to syn-ad-win in syn-scope-a and $70.00 to syn-ad-west in syn-scope-b "
            "($130.00 total allocated, leaving $50.00 unallocated). "
            "What would change this plan: If syn-ad-pend in syn-scope-b confirms <= 10.00%, its allocation shifts by +$999.00."
        )
        return b

    muts.append(("m1_counterfactual_bad_delta", "counterfactual_mismatch", "reasoning", "reasoning", _mut_m1))

    # (n) Creative timestamp out-of-bounds
    def _mut_n1(b: _FixtureBundle) -> _FixtureBundle:
        b.plan.creative_recommendations[0].reference = "05:30-05:45"  # outside 5000ms
        return b

    muts.append(("n1_creative_bad_timestamp", "creative_timestamp_ungrounded", "reasoning", "reasoning", _mut_n1))

    # (o) Partial allocation on an indivisible option
    def _mut_o1(b: _FixtureBundle) -> _FixtureBundle:
        b.spec.indivisible_options = ["syn-ad-win"]
        b.plan.allocations[0].allocation_usd = 30.0  # partial vs full quote 60
        b.plan.unallocated_budget_usd = 80.0
        return b

    muts.append(("o1_indivisible_partial", "indivisible_partial_allocation", "hard_constraint", "decision", _mut_o1))

    # (p) Missing proposed test cost/budget fields when test_pricing is specified
    def _mut_p1(b: _FixtureBundle) -> _FixtureBundle:
        b.plan.comparisons[1].estimated_cost_usd = None
        b.plan.comparisons[1].fits_budget = None
        return b

    muts.append(("p1_proposed_missing_cost_fields", "proposed_test_cost_error", "reasoning", "reasoning", _mut_p1))

    # (q) Hallucinated secondary.value on pending option
    def _mut_q1(b: _FixtureBundle) -> _FixtureBundle:
        b.plan.decision_metrics[2].secondary.value = 5.0  # expected None (pending)
        return b

    muts.append(("q1_pending_secondary_value", "wrong_decision_metric", "reasoning", "reasoning", _mut_q1))

    return muts


def run_mutation_suite() -> MutationSuiteReport:
    """Run all seeded-fault mutations and return exact catch-rate report."""
    clean = _build_clean_fixture()
    clean_verdict = _eval_bundle(clean)
    baseline_ok = clean_verdict.verdict == "PASS"

    results: list[MutationResult] = []
    for fault_id, fault_type, category, expected_layer, fn in _build_mutations():
        mutated = fn(_clone(clean))
        v = _eval_bundle(mutated)
        caught_layers = [
            lr.layer
            for lr in (v.evidence, v.reasoning, v.decision)
            if lr.status == "FAIL"
        ]
        caught = v.verdict == "FAIL" and expected_layer in caught_layers
        reasons = v.evidence.errors + v.reasoning.errors + v.decision.errors
        results.append(
            MutationResult(
                fault_id=fault_id,
                fault_type=fault_type,
                category=category,
                expected_layer=expected_layer,
                caught=caught,
                verdict=v.verdict,
                caught_layers=caught_layers,
                reasons=reasons,
            )
        )

    hard = [r for r in results if r.category == "hard_constraint"]
    reas = [r for r in results if r.category == "reasoning"]
    hard_rate = round(sum(1 for r in hard if r.caught) / max(1, len(hard)), 4)
    reas_rate = round(sum(1 for r in reas if r.caught) / max(1, len(reas)), 4)

    grouped: dict[tuple[str, str], list[MutationResult]] = {}
    for r in results:
        grouped.setdefault((r.fault_type, r.category), []).append(r)

    by_type = [
        MutationTypeSummary(
            fault_type=ft,
            category=cat,
            injected=len(items),
            caught=sum(1 for i in items if i.caught),
            catch_rate=round(sum(1 for i in items if i.caught) / len(items), 4),
        )
        for (ft, cat), items in grouped.items()
    ]

    return MutationSuiteReport(
        baseline_clean_passed=baseline_ok,
        total_mutations=len(results),
        total_caught=sum(1 for r in results if r.caught),
        hard_constraint_catch_rate=hard_rate,
        reasoning_catch_rate=reas_rate,
        by_type=by_type,
        results=results,
    )
