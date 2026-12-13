"""Unit and integration tests for Mizan Team 5 evaluator and QA suite."""

from __future__ import annotations

import csv
import json
import sqlite3
import sys
from pathlib import Path
from unittest.mock import patch

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
CODE_DIR = REPO_ROOT / "code"
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

from mizan.agent.assemble import plan_to_output_row, write_output_csv  # noqa: E402
from mizan.schemas import (  # noqa: E402
    ComparisonEntry,
    ConstraintSpec,
    CreativeRecommendation,
    EvidenceRef,
    Plan,
    Trace,
)

from evaluation.checks_decision import evaluate_decision  # noqa: E402
from evaluation.checks_evidence import clear_sqlite_index_cache, evaluate_evidence  # noqa: E402
from evaluation.checks_reasoning import evaluate_reasoning  # noqa: E402
from evaluation.golden_diff import compare_against_golden  # noqa: E402
from evaluation.judge import JudgeVerdict, run_judge  # noqa: E402
from evaluation.main import evaluate_run, main as eval_main, run_consistency_check  # noqa: E402
from evaluation.mutations import _build_clean_fixture, run_mutation_suite  # noqa: E402
from evaluation.usage_report import build_usage_summary, format_usage_report_markdown, write_usage_report  # noqa: E402


def _create_mini_sqlite_dataset(tmp_path: Path) -> Path:
    """Create a minimal read-only SQLite + requests dataset in tmp_path."""
    ds = tmp_path / "dataset"
    ds.mkdir(parents=True, exist_ok=True)
    briefs_dir = ds / "campaign_briefs"
    briefs_dir.mkdir(exist_ok=True)
    (briefs_dir / "campaign_900.md").write_text(
        "# TestBrand · Signup Drive\n\n"
        "- **Campaign ID** `campaign_900`\n"
        "- **Primary metric** Cost per signup.\n"
        "- **Qualifying outcome** Confirmed signup.\n"
        "- **Total budget** USD 200\n"
        "- **Testing allowance** USD 50\n"
        "- **Decision deadline** 2026-06-08\n\n"
        "## What the campaign is about\n\n"
        "Target adults in US and drive qualified signups.\n",
        encoding="utf-8",
    )

    with (ds / "requests.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow([
            "case_id", "campaign_id", "question", "as_of", "decision_deadline",
            "budget_usd", "objective", "success_event", "outcome_value_usd",
            "incentive_cost_usd", "secondary_metric", "secondary_operator",
            "secondary_limit_pct",
        ])
        w.writerow([
            "case_900", "campaign_900", "Split $100 across eligible options.",
            "2026-06-05", "2026-06-08", "100.0", "cost_per_outcome",
            "qualified_signup", "", "", "refund_rate", "<=", "10.0",
        ])

    con = sqlite3.connect(ds / "case_scopes.sqlite")
    con.execute(
        "CREATE TABLE case_scopes (scope_id TEXT, case_id TEXT, country TEXT, region TEXT, "
        "audience TEXT, platform TEXT, channel TEXT, device TEXT, os TEXT, language TEXT, "
        "age_band TEXT, eligible INTEGER, max_spend_usd REAL)"
    )
    con.execute(
        "INSERT INTO case_scopes VALUES ('scope_900', 'case_900', 'US', 'East', 'All', 'Meta', 'Feed', NULL, NULL, NULL, NULL, 1, 100.0)"
    )
    con.commit()
    con.close()

    con = sqlite3.connect(ds / "ads.sqlite")
    con.execute("CREATE TABLE ads (ad_id TEXT, campaign_id TEXT, ad_copy TEXT, cta TEXT, media_path TEXT, ad_source TEXT, brand TEXT)")
    con.execute("INSERT INTO ads VALUES ('ad_900', 'campaign_900', 'Try TestBrand today', 'Sign Up', '', 'campaign', 'TestBrand')")
    con.commit()
    con.close()

    con = sqlite3.connect(ds / "delivery_report.sqlite")
    con.execute("CREATE TABLE delivery_report (delivery_id TEXT, scope_id TEXT, delivery_date TEXT, impressions INTEGER, clicks INTEGER, interactions INTEGER, video_starts INTEGER, spend_usd REAL, ad_id TEXT)")
    con.execute("INSERT INTO delivery_report VALUES ('delivery_900', 'scope_900', '2026-06-01', 2000, 100, NULL, NULL, 50.0, 'ad_900')")
    con.execute("INSERT INTO delivery_report VALUES ('delivery_999_future', 'scope_900', '2026-06-10', 1000, 50, NULL, NULL, 25.0, 'ad_900')")
    con.commit()
    con.close()

    con = sqlite3.connect(ds / "outcome_reports.sqlite")
    con.execute("CREATE TABLE outcome_reports (report_id TEXT, delivery_id TEXT, event TEXT, stage TEXT, count INTEGER, reported_on TEXT, settles_on TEXT, measurement_definition TEXT)")
    con.execute("INSERT INTO outcome_reports VALUES ('outcome-report_900', 'delivery_900', 'qualified_signup', 'outcome', 10, '2026-06-04', NULL, 'confirmed')")
    con.execute("INSERT INTO outcome_reports VALUES ('outcome-report_999_future', 'delivery_900', 'qualified_signup', 'outcome', 20, '2026-06-09', NULL, 'confirmed')")
    con.commit()
    con.close()

    con = sqlite3.connect(ds / "secondary_reports.sqlite")
    con.execute("CREATE TABLE secondary_reports (report_id TEXT, delivery_id TEXT, metric TEXT, numerator INTEGER, denominator INTEGER, window_days INTEGER, reported_on TEXT, settles_on TEXT)")
    con.execute("INSERT INTO secondary_reports VALUES ('secondary-report_900', 'delivery_900', 'refund_rate', 1, 25, 7, '2026-06-04', NULL)")
    con.commit()
    con.close()

    con = sqlite3.connect(ds / "ad_limits.sqlite")
    con.execute("CREATE TABLE ad_limits (limit_id TEXT, scope_id TEXT, ad_id TEXT, max_spend_usd REAL, remaining_capacity INTEGER, effective_on TEXT, reported_on TEXT, reason TEXT)")
    con.execute("INSERT INTO ad_limits VALUES ('ad-limit_900', 'scope_900', 'ad_900', 80.0, NULL, '2026-06-02', '2026-06-02', 'Cap $80')")
    con.execute("INSERT INTO ad_limits VALUES ('ad-limit_999_future', 'scope_900', 'ad_900', 40.0, NULL, '2026-06-08', '2026-06-06', 'Future cap')")
    con.commit()
    con.close()

    con = sqlite3.connect(ds / "ab_tests.sqlite")
    con.execute("CREATE TABLE ab_tests (comparison_id TEXT, arm_id TEXT, delivery_id TEXT, assignment_method TEXT, changed_element TEXT, held_fixed TEXT, reported_on TEXT)")
    con.commit()
    con.close()

    con = sqlite3.connect(ds / "video_segment_metrics.sqlite")
    con.execute("CREATE TABLE video_segment_metrics (segment_report_id TEXT, delivery_id TEXT, segment_start_ms INTEGER, segment_end_ms INTEGER, playbacks_at_start INTEGER, playbacks_at_end INTEGER, cta_clicks INTEGER, reported_on TEXT)")
    con.commit()
    con.close()

    return ds


def test_seeded_mutation_suite_catch_rates() -> None:
    report = run_mutation_suite()
    assert report.baseline_clean_passed is True
    assert report.hard_constraint_catch_rate == 1.0
    assert report.reasoning_catch_rate >= 0.90
    assert report.total_caught == report.total_mutations
    assert report.total_mutations >= 24


def test_evidence_sqlite_future_dated_and_trace_checks(tmp_path: Path) -> None:
    clear_sqlite_index_cache()
    ds = _create_mini_sqlite_dataset(tmp_path)
    from mizan.data import snapshot as snap_mod

    snap = snap_mod.build("case_900", dataset_dir=ds, requests_csv=ds / "requests.csv")
    clean_bundle = _build_clean_fixture()
    base_plan = Plan(
        case_id="case_900",
        allocations=[],
        unallocated_budget_usd=100.0,
        decision_metrics=[],
        creative_recommendations=[],
        comparisons=[],
        evidence_refs=[EvidenceRef(source_id="outcome-report_900", detail="10 signups confirmed.")],
        rationale="Hold $100.00 unallocated.",
    )
    ok_trace = Trace(
        case_id="case_900",
        started_at="2026-06-05T00:00:00+00:00",
        steps=[
            {"turn": 1, "role": "planner", "tool": "get_brief", "arguments": "{}", "ok": True, "result": {}},
            {"turn": 1, "role": "planner", "tool": "get_snapshot_summary", "arguments": "{}", "ok": True, "result": {}},
        ],
    )
    res_ok = evaluate_evidence(base_plan, snap, ok_trace, dataset_dir=ds, require_trace=True, check_sqlite=True)
    assert res_ok.status == "PASS", res_ok.errors

    # Future-dated outcome report in SQLite
    bad_plan_future_or = base_plan.model_copy(
        update={"evidence_refs": [EvidenceRef(source_id="outcome-report_999_future", detail="Future outcomes")]}
    )
    res_future_or = evaluate_evidence(bad_plan_future_or, snap, ok_trace, dataset_dir=ds, require_trace=True, check_sqlite=True)
    assert res_future_or.status == "FAIL"
    assert any("future-dated" in e.lower() for e in res_future_or.errors)

    # Future-dated ad_limit (effective_on > as_of) in SQLite
    bad_plan_future_lim = base_plan.model_copy(
        update={"evidence_refs": [EvidenceRef(source_id="ad-limit_999_future", detail="Future cap")]}
    )
    res_future_lim = evaluate_evidence(bad_plan_future_lim, snap, ok_trace, dataset_dir=ds, require_trace=True, check_sqlite=True)
    assert res_future_lim.status == "FAIL"
    assert any("future-dated" in e.lower() for e in res_future_lim.errors)

    # Trace missing retrieval when not degraded -> FAIL
    incomplete_trace = Trace(case_id="case_900", started_at="2026-06-05T00:00:00+00:00", steps=[])
    res_incomplete = evaluate_evidence(base_plan, snap, incomplete_trace, dataset_dir=ds, require_trace=True, check_sqlite=True)
    assert res_incomplete.status == "FAIL"

    # Missing trace when require_trace=True -> FAIL; when False -> WARN
    assert evaluate_evidence(base_plan, snap, None, dataset_dir=ds, require_trace=True).status == "FAIL"
    assert evaluate_evidence(base_plan, snap, None, dataset_dir=ds, require_trace=False).status == "WARN"
    assert clean_bundle.plan.case_id == "syn-case-main"


def test_reasoning_tolerance_002_and_creative_quote_and_deadline() -> None:
    b = _build_clean_fixture()

    # 0.01 delta within 0.02 passes
    b_ok = b.plan.model_copy(deep=True)
    b_ok.decision_metrics[0].primary.value = 5.01
    assert evaluate_reasoning(b_ok, b.snapshot, b.trace, spec=b.spec).status == "PASS"

    # 0.03 delta (> 0.02, even though < 0.05) fails reasoning
    b_bad = b.plan.model_copy(deep=True)
    b_bad.decision_metrics[0].primary.value = 5.03
    res_bad = evaluate_reasoning(b_bad, b.snapshot, b.trace, spec=b.spec)
    assert res_bad.status == "FAIL"
    assert any("0.02" in e for e in res_bad.errors)

    # Creative quote mismatch against creative_observations
    b_quote = b.plan.model_copy(deep=True)
    b_quote.creative_recommendations = [
        CreativeRecommendation(
            ad_variant_id="syn-ad-win",
            element="headline",
            proposed_change="Keep existing copy",
            reference='Quoted "Invented fake headline never observed"',
            source_id="syn-ad-win",
        )
    ]
    res_quote = evaluate_reasoning(b_quote, b.snapshot, b.trace, spec=b.spec)
    assert res_quote.status == "FAIL"

    # Proposed test deadline violation
    from mizan.schemas import TestPricing

    b_dl = b.plan.model_copy(deep=True)
    spec_dl = ConstraintSpec(
        test_pricing=TestPricing(arm_cost_usd=20.0, num_arms=2, one_time_fees_usd=10.0, delivery_days=5, reporting_days=5),
        test_deadline="2026-06-08",
    )
    b_dl.comparisons[1] = ComparisonEntry(
        status="proposed",
        comparison_id=None,
        arms=["current", "new"],
        varied=["hook"],
        held_fixed=["audience", "copy"],
        estimated_cost_usd=50.0,
        available_for_test_usd=50.0,
        fits_budget=True,
        fits_deadline=True,  # false! 2026-06-05 + 10d = 2026-06-15 > 2026-06-08
        decision_rule="Switch if better.",
    )
    res_dl = evaluate_reasoning(b_dl, b.snapshot, b.trace, spec=spec_dl)
    assert res_dl.status == "FAIL"

    # Proposed test omitting estimated_cost_usd / fits_deadline when test_pricing/deadline is set -> FAIL
    b_missing_fields = b.plan.model_copy(deep=True)
    b_missing_fields.comparisons[1].estimated_cost_usd = None
    b_missing_fields.comparisons[1].fits_deadline = None
    res_missing = evaluate_reasoning(b_missing_fields, b.snapshot, b.trace, spec=spec_dl)
    assert res_missing.status == "FAIL"

    # Pending secondary.value hallucination & pending qualifying_outcomes hallucination -> FAIL
    b_halluc = b.plan.model_copy(deep=True)
    b_halluc.decision_metrics[2].secondary.value = 3.5
    res_halluc = evaluate_reasoning(b_halluc, b.snapshot, b.trace, spec=b.spec)
    assert res_halluc.status == "FAIL"

    # window_ms dict schema in creative_observations enforces timestamp bounds
    b_wm_snap = b.snapshot.model_copy(update={"video_segments": []})
    b_wm_trace = b.trace.model_copy(deep=True)
    b_wm_trace.creative_observations["syn-ad-win:0:5000"] = {
        "ad_id": "syn-ad-win",
        "window_ms": {"start_ms": 0, "end_ms": 5000},
    }
    b_wm_plan = b.plan.model_copy(deep=True)
    b_wm_plan.creative_recommendations[0].reference = "02:00-02:10"
    res_wm = evaluate_reasoning(b_wm_plan, b_wm_snap, b_wm_trace, spec=b.spec)
    assert res_wm.status == "FAIL"


def test_decision_layer_objective_and_degraded() -> None:
    b = _build_clean_fixture()
    res_clean = evaluate_decision(b.plan, b.snapshot, spec=b.spec)
    assert res_clean.status == "PASS"

    # Degraded plan -> WARN
    deg_plan = b.plan.model_copy(update={"degraded": True, "degraded_reason": "timeout"})
    res_deg = evaluate_decision(deg_plan, b.snapshot, spec=b.spec)
    assert res_deg.status == "WARN"
    assert any("degraded" in w.lower() for w in res_deg.warnings)

    # Suboptimal allocation (allocate 0 when positive optimum exists) -> WARN
    sub_plan = b.plan.model_copy(update={"allocations": [], "unallocated_budget_usd": 180.0})
    res_sub = evaluate_decision(sub_plan, b.snapshot, spec=b.spec)
    assert res_sub.status == "WARN"

    # Indivisible partial allocation -> FAIL
    indiv_spec = b.spec.model_copy(
        update={"indivisible_options": ["syn-ad-win", "syn-ad-west"], "max_selected_options": 1}
    )
    indiv_bad_plan = b.plan.model_copy(deep=True)
    indiv_bad_plan.allocations = [indiv_bad_plan.allocations[0].model_copy(update={"allocation_usd": 30.0})]
    indiv_bad_plan.unallocated_budget_usd = 150.0
    res_indiv_bad = evaluate_decision(indiv_bad_plan, b.snapshot, spec=indiv_spec)
    assert res_indiv_bad.status == "FAIL"

    # Indivisible single-choice optimal allocation passes without false objective warning
    indiv_ok_plan = b.plan.model_copy(deep=True)
    indiv_ok_plan.allocations = [indiv_ok_plan.allocations[0].model_copy(update={"allocation_usd": 60.0})]
    indiv_ok_plan.unallocated_budget_usd = 120.0
    res_indiv_ok = evaluate_decision(indiv_ok_plan, b.snapshot, spec=indiv_spec)
    assert res_indiv_ok.status == "PASS", res_indiv_ok.warnings


def test_consistency_check_flags_divergent_identical_evidence() -> None:
    b = _build_clean_fixture()
    req_a = b.snapshot.request.model_copy(update={"case_id": "syn-case-1"})
    req_b = b.snapshot.request.model_copy(update={"case_id": "syn-case-2"})
    snap_a = b.snapshot.model_copy(update={"request": req_a})
    snap_b = b.snapshot.model_copy(update={"request": req_b})
    plan_a = b.plan.model_copy(update={"case_id": "syn-case-1"})
    plan_b = b.plan.model_copy(update={"case_id": "syn-case-2", "allocations": [b.plan.allocations[0]]})

    out = run_consistency_check([
        (req_a, snap_a, plan_a, b.spec),
        (req_b, snap_b, plan_b, b.spec),
    ])
    assert out["comparable_pairs"] == 1
    assert len(out["inconsistencies"]) == 1

    # With different excluded_scopes in spec, divergence is explained -> 0 inconsistencies
    spec_b = b.spec.model_copy(update={"excluded_scopes": ["syn-scope-b"]})
    out_explained = run_consistency_check([
        (req_a, snap_a, plan_a, b.spec),
        (req_b, snap_b, plan_b, spec_b),
    ])
    assert len(out_explained["inconsistencies"]) == 0

    # With different budgets or max_selected_options, divergence is explained -> 0 inconsistencies
    req_diff_budget = req_b.model_copy(update={"budget_usd": 60.0})
    out_diff_budget = run_consistency_check([
        (req_a, snap_a, plan_a, b.spec),
        (req_diff_budget, snap_b.model_copy(update={"request": req_diff_budget}), plan_b, b.spec),
    ])
    assert len(out_diff_budget["inconsistencies"]) == 0

    spec_single = b.spec.model_copy(update={"max_selected_options": 1})
    out_diff_spec = run_consistency_check([
        (req_a, snap_a, plan_a, b.spec),
        (req_b, snap_b, plan_b, spec_single),
    ])
    assert len(out_diff_spec["inconsistencies"]) == 0


def test_golden_diff_and_usage_report(tmp_path: Path) -> None:
    sample_gold = REPO_ROOT / "dataset" / "sample_output.csv"
    diff_self = compare_against_golden(sample_gold, sample_gold)
    assert diff_self.matched_cases == 37
    assert diff_self.per_column_scores["allocations_exact_match"] == 1.0
    assert diff_self.per_column_scores["allocations_avg_l1_usd"] == 0.0
    assert diff_self.per_column_scores["unallocated_budget_usd_match"] == 1.0
    assert diff_self.per_column_scores["decision_metrics_json_match"] == 1.0

    usage_jsonl = tmp_path / "usage.jsonl"
    entries = [
        {"timestamp": "2026-12-13T01:00:00+00:00", "provider": "openai_compat", "model": "gemini-3.5-flash-lite", "role": "planner", "case_id": "case_900", "input_tokens": 10000, "output_tokens": 500, "cached": False, "latency_ms": 120.0},
        {"timestamp": "2026-12-13T01:00:01+00:00", "provider": "openai_compat", "model": "gemini-3.5-flash-lite", "role": "critic", "case_id": "case_900", "input_tokens": 5000, "output_tokens": 100, "cached": True, "latency_ms": 0.0},
        {"timestamp": "2026-12-13T01:00:02+00:00", "provider": "openai_compat", "model": "gemini-3.5-flash", "role": "vision_describe", "case_id": None, "input_tokens": 2000, "output_tokens": 200, "cached": False, "latency_ms": 300.0},
    ]
    usage_jsonl.write_text("\n".join(json.dumps(e) for e in entries) + "\n", encoding="utf-8")

    summary = build_usage_summary(usage_jsonl, request_count=2)
    assert summary.total_calls == 3
    assert summary.uncached_calls == 2
    assert summary.cached_calls == 1
    assert summary.total_tokens == 17800
    assert summary.avg_tokens_per_request == 8900.0
    # Uncached cost: (10000*0.075 + 500*0.30 + 2000*0.15 + 200*0.60) / 1e6 = (750+150+300+120)/1e6 = 0.00132
    assert abs(summary.estimated_total_cost_usd - 0.00132) < 1e-6

    out_md = tmp_path / "usage_report.md"
    write_usage_report(usage_jsonl, out_md, request_count=2)
    text = out_md.read_text(encoding="utf-8")
    assert "(estimate)" in text
    assert "gemini-3.5-flash-lite" in text
    assert "gemini-3.5-flash" in text
    assert format_usage_report_markdown(summary) == text


def test_judge_and_offline_isolation() -> None:
    b = _build_clean_fixture()
    with patch("evaluation.judge.LLMClient.chat_structured") as mock_chat:
        mock_chat.return_value = (
            JudgeVerdict(coherent=False, score=0.4, issues=["Rationale misses nuance"], summary="Needs clarity"),
            [],
        )
        jv = run_judge(b.plan, b.snapshot, b.trace)
        assert jv.coherent is False
        assert mock_chat.called

    # Ensure offline evaluator on sample_output.csv makes ZERO LLM calls
    with patch("evaluation.judge.LLMClient.chat_structured") as mock_chat:
        res = evaluate_run(
            csv_path=REPO_ROOT / "dataset" / "sample_output.csv",
            requests_csv=REPO_ROOT / "dataset" / "sample_marketing_requests.csv",
            traces_dir=None,
            dataset_dir=REPO_ROOT / "dataset",
            with_judge=True,
            offline=True,
        )
        assert not mock_chat.called
        assert len(res["verdicts"]) == 37
        assert all(v.verdict in ("PASS", "WARN") for v in res["verdicts"])


def test_cli_end_to_end(tmp_path: Path) -> None:
    clear_sqlite_index_cache()
    ds = _create_mini_sqlite_dataset(tmp_path)
    from mizan import metrics
    from mizan.data import snapshot as snap_mod

    snap = snap_mod.build("case_900", dataset_dir=ds, requests_csv=ds / "requests.csv")
    dms = metrics.build_decision_metrics(snap)
    plan = Plan(
        case_id="case_900",
        allocations=[{"ad_variant_id": "ad_900", "scope": {"scope_id": "scope_900"}, "allocation_usd": 80.0}],
        unallocated_budget_usd=20.0,
        decision_metrics=dms,
        creative_recommendations=[],
        comparisons=[],
        evidence_refs=[
            EvidenceRef(source_id="case_900", detail="Budget $100"),
            EvidenceRef(source_id="ad-limit_900", detail="Ad cap $80"),
            EvidenceRef(source_id="outcome-report_900", detail="10 signups"),
            EvidenceRef(source_id="secondary-report_900", detail="1/25 refund rate"),
        ],
        rationale="Fund ad_900 in scope_900 for $80.00 up to ad-limit_900, leaving $20.00 unallocated.",
    )
    csv_path = tmp_path / "out.csv"
    write_output_csv([plan_to_output_row(plan)], csv_path)

    traces_dir = tmp_path / "traces"
    traces_dir.mkdir()
    trace = Trace(
        case_id="case_900",
        started_at="2026-06-05T00:00:00+00:00",
        steps=[
            {"turn": 1, "role": "planner", "tool": "get_brief", "arguments": "{}", "ok": True, "result": {}},
            {"turn": 1, "role": "planner", "tool": "get_snapshot_summary", "arguments": "{}", "ok": True, "result": {}},
        ],
    )
    (traces_dir / "case_900.jsonl").write_text(trace.model_dump_json() + "\n", encoding="utf-8")

    usage_jsonl = tmp_path / "usage.jsonl"
    usage_jsonl.write_text(
        json.dumps({"timestamp": "2026-06-05T00:00:00+00:00", "provider": "openai_compat", "model": "gemini-3.5-flash-lite", "role": "planner", "case_id": "case_900", "input_tokens": 1000, "output_tokens": 100, "cached": False, "latency_ms": 50.0}) + "\n",
        encoding="utf-8",
    )

    eval_out = tmp_path / "evaluation.md"
    usage_out = tmp_path / "usage_report.md"
    rc = eval_main([
        "--csv", str(csv_path),
        "--requests", str(ds / "requests.csv"),
        "--traces-dir", str(traces_dir),
        "--dataset-dir", str(ds),
        "--usage-jsonl", str(usage_jsonl),
        "--out", str(eval_out),
        "--usage-out", str(usage_out),
        "--offline",
        "--run-mutations",
        "--require-traces",
        "--strict",
    ])
    assert rc == 0
    eval_text = eval_out.read_text(encoding="utf-8")
    assert "`case_900` | **PASS**" in eval_text
    assert "Seeded-Fault Mutation Catch Rates" in eval_text
    assert usage_out.exists()

    # --strict must return 1 when CSV has CRLF/BOM/duplicate errors even if row content is valid
    crlf_csv = tmp_path / "out_crlf.csv"
    crlf_csv.write_bytes(csv_path.read_bytes().replace(b"\n", b"\r\n"))
    rc_crlf = eval_main([
        "--csv", str(crlf_csv),
        "--requests", str(ds / "requests.csv"),
        "--traces-dir", str(traces_dir),
        "--dataset-dir", str(ds),
        "--out", str(tmp_path / "eval_crlf.md"),
        "--usage-out", "",
        "--offline",
        "--strict",
    ])
    assert rc_crlf == 1


def test_extract_spec_from_trace_normalizes_empty_allowlists_and_falls_back() -> None:
    """extract_spec_from_trace mirrors ToolRuntime._prepare_draft ([] -> None, empty submit_plan falls back)."""
    from evaluation.common import extract_spec_from_trace
    from mizan.schemas import Trace

    trace = Trace(
        case_id="syn-case-norm",
        started_at="2026-06-05T00:00:00+00:00",
        steps=[
            {
                "turn": 1,
                "role": "planner",
                "tool": "run_allocator",
                "ok": True,
                "arguments": json.dumps({
                    "constraints": {
                        "excluded_ads": ["syn-ad-bad"],
                        "included_scopes": ["syn-scope-ok"],
                        "included_ads": [],
                    }
                }),
            },
            {
                "turn": 2,
                "role": "planner",
                "tool": "submit_plan",
                "ok": True,
                "arguments": json.dumps({
                    "plan_draft": {
                        "constraints": {
                            "included_scopes": [],
                            "included_ads": [],
                        }
                    }
                }),
            },
        ],
    )
    spec = extract_spec_from_trace(trace)
    assert spec is not None
    assert spec.excluded_ads == ["syn-ad-bad"]
    assert spec.included_scopes == ["syn-scope-ok"]
    assert spec.included_ads is None

