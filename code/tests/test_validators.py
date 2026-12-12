"""Unit tests for mizan.validators, scripts/validate_output.py, and scripts/no_hardcode_check.py."""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
CODE_DIR = REPO_ROOT / "code"
SCRIPTS_DIR = REPO_ROOT / "scripts"
for _p in (str(CODE_DIR), str(SCRIPTS_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import no_hardcode_check  # noqa: E402
from mizan.schemas import (  # noqa: E402
    ABComparisonRecord,
    ABTestArm,
    AllocationLine,
    DeliveryRecord,
    EvidenceRef,
    OptionCaps,
    OptionStats,
    OutcomeSummary,
    Plan,
    Request,
    ScopeInfo,
    ScopeRef,
    SecondarySummary,
    Snapshot,
    VideoSegmentRecord,
)
from mizan.validators import (  # noqa: E402
    EXPECTED_HEADER,
    check,
    validate_csv_row,
    validate_output_csv,
)


def _make_option(
    ad_id: str = "ad_101",
    scope_id: str = "scope_201",
    *,
    ad_source: str = "campaign",
    eligible: bool = True,
    spend_usd: float = 100.0,
    outcome_val: int | None = 20,
    outcome_status: str = "confirmed",
    sec_num: int | None = 1,
    sec_den: int | None = 25,
    sec_pct: float | None = 4.0,
    sec_status: str = "confirmed",
    meets_limit: bool | None = True,
    scope_max_usd: float | None = 120.0,
    ad_max_usd: float | None = None,
    capacity_units: int | None = None,
) -> OptionStats:
    return OptionStats(
        ad_id=ad_id,
        scope_id=scope_id,
        ad_source=ad_source,
        brand="TestBrand",
        eligible=eligible,
        spend_usd=spend_usd,
        impressions=1000,
        clicks=50,
        deliveries=[
            DeliveryRecord(
                delivery_id="delivery_901",
                scope_id=scope_id,
                ad_id=ad_id,
                delivery_date="2026-05-01",
                impressions=1000,
                clicks=50,
                spend_usd=spend_usd,
                outcome_count=outcome_val,
                outcome_status=outcome_status,
                outcome_report_id="outcome-report_901",
                secondary_numerator=sec_num,
                secondary_denominator=sec_den,
                secondary_status=sec_status,
                secondary_report_id="secondary-report_901",
            )
        ],
        outcome=OutcomeSummary(
            value=outcome_val,
            status=outcome_status,
            report_ids=["outcome-report_901"],
        ),
        secondary=SecondarySummary(
            metric="return_rate",
            numerator=sec_num,
            denominator=sec_den,
            value_pct=sec_pct,
            status=sec_status,
            report_ids=["secondary-report_901"],
            operator="<=",
            limit_pct=10.0,
            meets_limit=meets_limit,
        ),
        caps=OptionCaps(
            scope_max_usd=scope_max_usd,
            ad_max_usd=ad_max_usd,
            capacity_units=capacity_units,
            ad_limit_ids=["ad-limit_901"] if ad_max_usd is not None else [],
        ),
        source_ids=[scope_id, ad_id, "delivery_901", "outcome-report_901", "secondary-report_901"],
    )


def _make_snapshot(
    *,
    budget_usd: float = 150.0,
    options: list[OptionStats] | None = None,
    peer_options: list[OptionStats] | None = None,
    scopes: list[ScopeInfo] | None = None,
    all_source_ids: list[str] | None = None,
) -> Snapshot:
    opts = options if options is not None else [_make_option()]
    peers = peer_options if peer_options is not None else []
    scs = scopes if scopes is not None else [
        ScopeInfo(
            scope_id="scope_201",
            case_id="case_901",
            country="US",
            region="West",
            audience="All",
            platform="Social",
            channel="Feed",
            eligible=True,
            max_spend_usd=120.0,
        )
    ]
    src_ids = all_source_ids if all_source_ids is not None else [
        "case_901",
        "scope_201",
        "ad_101",
        "delivery_901",
        "outcome-report_901",
        "secondary-report_901",
    ]
    return Snapshot(
        request=Request(
            case_id="case_901",
            campaign_id="campaign_99",
            question="Allocate budget.",
            as_of="2026-06-01",
            decision_deadline="2026-06-05",
            budget_usd=budget_usd,
            objective="cost_per_outcome",
            success_event="fulfilled_order",
            secondary_metric="return_rate",
            secondary_operator="<=",
            secondary_limit_pct=10.0,
        ),
        scopes=scs,
        options=opts,
        peer_options=peers,
        all_source_ids=src_ids,
    )


def _make_plan(
    *,
    case_id: str = "case_901",
    allocations: list[AllocationLine] | None = None,
    unallocated: float = 50.0,
    evidence_refs: list[EvidenceRef] | None = None,
    rationale: str = "Fund ad_101 in scope_201 with $100, leaving $50 unallocated due to scope cap.",
) -> Plan:
    allocs = (
        allocations
        if allocations is not None
        else [AllocationLine(ad_variant_id="ad_101", scope=ScopeRef(scope_id="scope_201"), allocation_usd=100.0)]
    )
    refs = (
        evidence_refs
        if evidence_refs is not None
        else [EvidenceRef(source_id="outcome-report_901", detail="20 confirmed outcomes on $100 spend.")]
    )
    return Plan(
        case_id=case_id,
        allocations=allocs,
        unallocated_budget_usd=unallocated,
        evidence_refs=refs,
        rationale=rationale,
    )


def test_valid_plan_passes() -> None:
    snap = _make_snapshot()
    plan = _make_plan()
    res = check(plan, snap)
    assert res.ok is True
    assert res.errors == []
    assert res.warnings == []


def test_valid_zero_allocation_plan_passes() -> None:
    snap = _make_snapshot(budget_usd=150.0)
    plan = _make_plan(
        allocations=[],
        unallocated=150.0,
        rationale="Hold spend; leave $150 unallocated until pending reports settle.",
    )
    res = check(plan, snap)
    assert res.ok is True
    assert res.errors == []


def test_rationale_missing_ids_warns_by_default_and_errors_when_strict() -> None:
    snap = _make_snapshot()
    plan = _make_plan(rationale="Fund the West feed placement with $100, leaving $50 unallocated.")
    res_default = check(plan, snap)
    assert res_default.ok is True
    assert len(res_default.warnings) == 1

    res_strict = check(plan, snap, strict_rationale_ids=True)
    assert res_strict.ok is False
    assert any("ad_ids" in e and "scope_ids" in e for e in res_strict.errors)


def test_case_id_mismatch_fails() -> None:
    snap = _make_snapshot()
    plan = _make_plan(case_id="case_999")
    res = check(plan, snap)
    assert res.ok is False
    assert any("case_id" in e for e in res.errors)


def test_overspend_and_budget_reconciliation_fail() -> None:
    snap = _make_snapshot(budget_usd=150.0)
    plan = _make_plan(
        allocations=[AllocationLine(ad_variant_id="ad_101", scope=ScopeRef(scope_id="scope_201"), allocation_usd=160.0)],
        unallocated=0.0,
        rationale="Fund ad_101 in scope_201.",
    )
    res = check(plan, snap)
    assert res.ok is False
    assert any("exceeds request budget" in e for e in res.errors)
    assert any("Budget reconciliation mismatch" in e for e in res.errors)


def test_negative_allocation_and_duplicate_pair_fail() -> None:
    snap = _make_snapshot(budget_usd=100.0)
    plan = _make_plan(
        allocations=[
            AllocationLine(ad_variant_id="ad_101", scope=ScopeRef(scope_id="scope_201"), allocation_usd=-10.0),
            AllocationLine(ad_variant_id="ad_101", scope=ScopeRef(scope_id="scope_201"), allocation_usd=10.0),
        ],
        unallocated=100.0,
        rationale="Fund ad_101 in scope_201.",
    )
    res = check(plan, snap)
    assert res.ok is False
    assert any("negative allocation_usd" in e for e in res.errors)
    assert any("Duplicate allocation" in e for e in res.errors)


def test_ineligible_option_and_ineligible_scope_fail() -> None:
    opt = _make_option(eligible=False)
    sc = ScopeInfo(
        scope_id="scope_201",
        country="US",
        audience="All",
        platform="Social",
        channel="Feed",
        eligible=False,
        max_spend_usd=120.0,
    )
    snap = _make_snapshot(options=[opt], scopes=[sc])
    plan = _make_plan()
    res = check(plan, snap)
    assert res.ok is False
    assert any("ineligible" in e for e in res.errors)
    assert any("marked ineligible in snapshot.scopes" in e for e in res.errors)


def test_peer_ad_funded_fails() -> None:
    peer_opt = _make_option(ad_id="ad_peer_1", scope_id="scope_201", ad_source="peer")
    snap = _make_snapshot(options=[], peer_options=[peer_opt])
    plan = _make_plan(
        allocations=[AllocationLine(ad_variant_id="ad_peer_1", scope=ScopeRef(scope_id="scope_201"), allocation_usd=50.0)],
        unallocated=100.0,
        rationale="Fund ad_peer_1 in scope_201.",
    )
    res = check(plan, snap)
    assert res.ok is False
    assert any("peer ad" in e for e in res.errors)

    # Also test ad_source="peer" placed directly in options
    snap2 = _make_snapshot(options=[peer_opt], peer_options=[])
    res2 = check(plan, snap2)
    assert res2.ok is False
    assert any("ad_source='peer'" in e for e in res2.errors)


def test_scope_cap_breach_across_multiple_ads_fails() -> None:
    opt1 = _make_option(ad_id="ad_101", scope_id="scope_201", scope_max_usd=100.0)
    opt2 = _make_option(ad_id="ad_102", scope_id="scope_201", scope_max_usd=100.0)
    snap = _make_snapshot(
        budget_usd=200.0,
        options=[opt1, opt2],
        scopes=[
            ScopeInfo(
                scope_id="scope_201",
                country="US",
                audience="All",
                platform="Social",
                channel="Feed",
                eligible=True,
                max_spend_usd=100.0,
            )
        ],
    )
    plan = _make_plan(
        allocations=[
            AllocationLine(ad_variant_id="ad_101", scope=ScopeRef(scope_id="scope_201"), allocation_usd=60.0),
            AllocationLine(ad_variant_id="ad_102", scope=ScopeRef(scope_id="scope_201"), allocation_usd=50.0),
        ],
        unallocated=90.0,
        rationale="Fund ad_101 and ad_102 in scope_201.",
    )
    res = check(plan, snap)
    assert res.ok is False
    assert any("exceeds scope_max_usd" in e for e in res.errors)


def test_ad_max_usd_and_capacity_units_breach_fail() -> None:
    # spend=100, outcomes=20 -> cpo=$5; capacity_units=10 -> max $50; ad_max_usd=80
    opt = _make_option(spend_usd=100.0, outcome_val=20, ad_max_usd=80.0, capacity_units=10, scope_max_usd=200.0)
    snap = _make_snapshot(budget_usd=200.0, options=[opt], scopes=[])
    plan = _make_plan(
        allocations=[AllocationLine(ad_variant_id="ad_101", scope=ScopeRef(scope_id="scope_201"), allocation_usd=90.0)],
        unallocated=110.0,
        rationale="Fund ad_101 in scope_201.",
    )
    res = check(plan, snap)
    assert res.ok is False
    assert any("exceeds ad_max_usd" in e for e in res.errors)
    assert any("exceeds capacity cap" in e for e in res.errors)


def test_zero_capacity_units_breach_fails() -> None:
    opt = _make_option(capacity_units=0, ad_max_usd=None, scope_max_usd=200.0)
    snap = _make_snapshot(budget_usd=150.0, options=[opt], scopes=[])
    plan = _make_plan(
        allocations=[AllocationLine(ad_variant_id="ad_101", scope=ScopeRef(scope_id="scope_201"), allocation_usd=10.0)],
        unallocated=140.0,
        rationale="Fund ad_101 in scope_201.",
    )
    res = check(plan, snap)
    assert res.ok is False
    assert any("0 capacity_units" in e for e in res.errors)


def test_pending_outcome_and_pending_secondary_fail() -> None:
    opt_pending_primary = _make_option(outcome_status="pending", outcome_val=None)
    snap1 = _make_snapshot(options=[opt_pending_primary])
    res1 = check(_make_plan(), snap1)
    assert res1.ok is False
    assert any("primary outcome status is 'pending'" in e for e in res1.errors)

    opt_pending_sec = _make_option(sec_status="pending", sec_num=None, sec_pct=None, meets_limit=None)
    snap2 = _make_snapshot(options=[opt_pending_sec])
    res2 = check(_make_plan(), snap2)
    assert res2.ok is False
    assert any("secondary status is 'pending'" in e for e in res2.errors)


def test_failing_secondary_limit_funded_fails() -> None:
    opt = _make_option(sec_pct=15.0, meets_limit=False)
    snap = _make_snapshot(options=[opt])
    res = check(_make_plan(), snap)
    assert res.ok is False
    assert any("secondary limit" in e for e in res.errors)


def test_invalid_source_id_fails_and_snapshot_ids_succeed() -> None:
    snap = _make_snapshot(all_source_ids=["case_901"])
    snap.ab_tests = [
        ABComparisonRecord(
            comparison_id="ab-test_901",
            reported_on="2026-05-10",
            assignment_method="random",
            changed_element="opening",
            held_fixed="audience",
            arms=[
                ABTestArm(
                    comparison_id="ab-test_901",
                    arm_id="arm_901",
                    assignment_method="random",
                    changed_element="opening",
                    held_fixed="audience",
                    reported_on="2026-05-10",
                    spend_usd=50.0,
                    qualifying_outcomes=10,
                    outcome_status="confirmed",
                    secondary_status="confirmed",
                    report_ids=["outcome-report_902"],
                )
            ],
        )
    ]
    snap.video_segments = [
        VideoSegmentRecord(
            segment_report_id="video-segment_901",
            delivery_id="delivery_901",
            ad_id="ad_101",
            scope_id="scope_201",
            segment_start_ms=0,
            segment_end_ms=3000,
            playbacks_at_start=100,
            playbacks_at_end=80,
            reported_on="2026-05-10",
        )
    ]

    valid_plan = _make_plan(
        evidence_refs=[
            EvidenceRef(source_id="case_901", detail="Budget $150."),
            EvidenceRef(source_id="ab-test_901", detail="Completed test."),
            EvidenceRef(source_id="video-segment_901", detail="Video opening segment."),
        ]
    )
    assert check(valid_plan, snap).ok is True

    bad_plan = _make_plan(
        evidence_refs=[EvidenceRef(source_id="outcome-report_9999", detail="Hallucinated source.")]
    )
    res = check(bad_plan, snap)
    assert res.ok is False
    assert any("unknown source_id" in e for e in res.errors)


def test_rationale_empty_and_contradictions_fail() -> None:
    snap = _make_snapshot(budget_usd=150.0)

    res_empty = check(_make_plan(rationale="   "), snap)
    assert res_empty.ok is False
    assert any("non-empty" in e for e in res_empty.errors)

    res_wrong_unalloc = check(
        _make_plan(
            rationale="Fund ad_101 in scope_201 with $100, leaving $0 unallocated."
        ),
        snap,
    )
    assert res_wrong_unalloc.ok is False
    assert any("unallocated" in e for e in res_wrong_unalloc.errors)

    res_zero_phrase = check(
        _make_plan(rationale="Hold all spend for ad_101 in scope_201."),
        snap,
    )
    assert res_zero_phrase.ok is False
    assert any("no/zero allocation" in e for e in res_zero_phrase.errors)


def test_validate_csv_row_valid_and_invalid() -> None:
    good_row = {
        "case_id": "case_901",
        "allocations_json": json.dumps(
            [{"ad_variant_id": "ad_101", "scope": {"scope_id": "scope_201"}, "allocation_usd": 100}],
            separators=(",", ":"),
        ),
        "unallocated_budget_usd": "50",
        "decision_metrics_json": "[]",
        "creative_recommendations_json": "[]",
        "comparisons_json": "[]",
        "evidence_refs_json": json.dumps(
            [{"source_id": "case_901", "detail": "Budget $150"}],
            separators=(",", ":"),
        ),
        "rationale": "Fund ad_101 in scope_201.",
    }
    assert validate_csv_row(good_row).ok is True

    # Non-compact JSON (spaces after colon/comma)
    spaced_row = dict(good_row)
    spaced_row["allocations_json"] = json.dumps(
        [{"ad_variant_id": "ad_101", "scope": {"scope_id": "scope_201"}, "allocation_usd": 100}]
    )
    res_spaced = validate_csv_row(spaced_row)
    assert res_spaced.ok is False
    assert any("compact single-line JSON" in e for e in res_spaced.errors)

    # Bad JSON syntax
    bad_json_row = dict(good_row)
    bad_json_row["evidence_refs_json"] = "[{broken"
    assert validate_csv_row(bad_json_row).ok is False

    # JSON object instead of array of objects
    obj_row = dict(good_row)
    obj_row["comparisons_json"] = "{}"
    assert validate_csv_row(obj_row).ok is False


def test_validate_output_csv_lf_vs_crlf_and_coverage(tmp_path: Path) -> None:
    req_path = tmp_path / "requests.csv"
    req_path.write_text(
        "case_id,campaign_id,question,as_of,decision_deadline,budget_usd,objective,success_event,outcome_value_usd,incentive_cost_usd,secondary_metric,secondary_operator,secondary_limit_pct\n"
        "case_901,campaign_99,Q?,2026-06-01,2026-06-05,150.0,cost_per_outcome,order,,,return_rate,<=,10.0\n",
        encoding="utf-8",
        newline="\n",
    )

    out_lf = tmp_path / "out_lf.csv"
    with out_lf.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(EXPECTED_HEADER)
        writer.writerow([
            "case_901",
            '[{"ad_variant_id":"ad_101","scope":{"scope_id":"scope_201"},"allocation_usd":100}]',
            "50",
            "[]",
            "[]",
            "[]",
            '[{"source_id":"case_901","detail":"Budget $150"}]',
            "Fund ad_101 in scope_201.",
        ])
    res_lf = validate_output_csv(out_lf, req_path)
    assert res_lf.ok is True, res_lf.errors

    # CRLF version must fail by default
    out_crlf = tmp_path / "out_crlf.csv"
    out_crlf.write_bytes(out_lf.read_bytes().replace(b"\n", b"\r\n"))
    res_crlf = validate_output_csv(out_crlf, req_path)
    assert res_crlf.ok is False
    assert any("CRLF" in e for e in res_crlf.errors)

    res_crlf_allowed = validate_output_csv(out_crlf, req_path, allow_crlf=True)
    assert res_crlf_allowed.ok is True
    assert any("CRLF" in w for w in res_crlf_allowed.warnings)

    # Budget mismatch in CSV against requests.csv
    out_bad_budget = tmp_path / "out_bad_budget.csv"
    out_bad_budget.write_bytes(out_lf.read_bytes().replace(b'"50"', b'"99"').replace(b",50,", b",99,"))
    res_bad_budget = validate_output_csv(out_bad_budget, req_path)
    assert res_bad_budget.ok is False
    assert any("budget reconciliation mismatch" in e.lower() for e in res_bad_budget.errors)


def test_sample_output_csv_validation() -> None:
    sample_out = REPO_ROOT / "dataset" / "sample_output.csv"
    sample_req = REPO_ROOT / "dataset" / "sample_marketing_requests.csv"

    # Strict check reports ONLY the CRLF line ending issue in upstream sample_output.csv
    strict_res = validate_output_csv(sample_out, sample_req, expected_count=37, allow_crlf=False)
    assert strict_res.ok is False
    assert len(strict_res.errors) == 1
    assert "CRLF" in strict_res.errors[0]

    # With allow_crlf=True, all schema/JSON/header/case_id/budget checks pass across all 37 rows
    schema_res = validate_output_csv(sample_out, sample_req, expected_count=37, allow_crlf=True)
    assert schema_res.ok is True, schema_res.errors
    assert len(schema_res.warnings) == 1


def test_no_hardcode_check_passes_repo_and_catches_violations(tmp_path: Path) -> None:
    briefs_dir = REPO_ROOT / "dataset" / "campaign_briefs"
    repo_findings = no_hardcode_check.scan_codebase(CODE_DIR, briefs_dir)
    assert repo_findings == []

    fake_code = tmp_path / "code"
    (fake_code / "mizan").mkdir(parents=True)
    (fake_code / "tests").mkdir(parents=True)
    # Legitimate Python uses of cursor/target should NOT trigger
    (fake_code / "mizan" / "clean.py").write_text(
        'def query(conn):\n    cursor = conn.cursor()\n    msg = "target audience check"\n    return cursor, msg\n',
        encoding="utf-8",
    )
    assert no_hardcode_check.scan_codebase(fake_code, briefs_dir) == []

    # Tests folder should be excluded
    (fake_code / "tests" / "test_ok.py").write_text('x = "case_01"\n', encoding="utf-8")
    assert no_hardcode_check.scan_codebase(fake_code, briefs_dir) == []

    # Hardcoded ID and brand in code/ should be flagged
    (fake_code / "mizan" / "bad.py").write_text(
        'CASE = "case_01"\nBRAND = "Starbucks"\nCAP_BRAND = "Target"\n',
        encoding="utf-8",
    )
    bad_findings = no_hardcode_check.scan_codebase(fake_code, briefs_dir)
    assert len(bad_findings) == 3
    kinds = {f.kind for f in bad_findings}
    assert kinds == {"hardcoded_id", "brand_name"}
