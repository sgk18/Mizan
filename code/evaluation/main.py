"""Evaluator CLI and three-layer orchestration for Mizan."""

from __future__ import annotations

import argparse
import csv
import sys
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

CODE_DIR = Path(__file__).resolve().parent.parent
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

from mizan import validators  # noqa: E402
from mizan.config import REPO_ROOT, get_settings, resolve_dataset_dir  # noqa: E402
from mizan.data import db, snapshot as snapshot_mod  # noqa: E402
from mizan.llm.client import LLMClient  # noqa: E402
from mizan.schemas import ConstraintSpec, Plan, Request, Snapshot  # noqa: E402

from evaluation.checks_decision import evaluate_decision  # noqa: E402
from evaluation.checks_evidence import evaluate_evidence  # noqa: E402
from evaluation.checks_reasoning import evaluate_reasoning  # noqa: E402
from evaluation.common import (  # noqa: E402
    CaseVerdict,
    LayerResult,
    combine_case_verdict,
    extract_spec_from_trace,
    load_trace,
    row_dict_to_plan,
)
from evaluation.golden_diff import GoldenDiffReport, compare_against_golden  # noqa: E402
from evaluation.judge import run_judge  # noqa: E402
from evaluation.mutations import MutationSuiteReport, run_mutation_suite  # noqa: E402
from evaluation.usage_report import UsageSummary, write_usage_report  # noqa: E402


def _evidence_signature(
    snap: Snapshot,
    spec: ConstraintSpec | None,
) -> tuple[Any, ...]:
    """Summarize confirmed limit-passing options, caps, budget/economics, and ConstraintSpec."""
    req = snap.request
    used_spec = spec or ConstraintSpec()
    scope_caps = {sc.scope_id: sc.max_spend_usd for sc in snap.scopes}
    passing_opts = tuple(
        sorted(
            (
                o.ad_id,
                o.scope_id,
                o.outcome.value,
                round(o.spend_usd, 2),
                o.secondary.numerator,
                o.secondary.denominator,
                o.caps.ad_max_usd,
                o.caps.scope_max_usd,
                o.caps.capacity_units,
                scope_caps.get(o.scope_id),
            )
            for o in snap.options
            if o.ad_source == "campaign"
            and o.eligible is True
            and o.outcome.status == "confirmed"
            and (o.outcome.value or 0) > 0
            and o.secondary.status == "confirmed"
            and o.secondary.meets_limit is True
        )
    )
    return (
        passing_opts,
        round(float(req.budget_usd), 2),
        round(float(req.outcome_value_usd), 4) if req.outcome_value_usd is not None else None,
        round(float(req.incentive_cost_usd), 4) if req.incentive_cost_usd is not None else None,
        tuple(sorted(used_spec.excluded_scopes)),
        tuple(sorted(used_spec.excluded_ads)),
        tuple(sorted(used_spec.included_scopes)) if used_spec.included_scopes is not None else None,
        tuple(sorted(used_spec.included_ads)) if used_spec.included_ads is not None else None,
        tuple(sorted(used_spec.custom_scope_caps.items())),
        tuple(sorted(used_spec.custom_ad_caps.items())),
        tuple(sorted(used_spec.ad_outcome_values.items())),
        tuple(sorted(used_spec.indivisible_options)),
        used_spec.max_selected_options,
        used_spec.reserve_full_budget,
        used_spec.floor_projected_outcomes,
    )


def run_consistency_check(
    records: list[tuple[Request, Snapshot, Plan | None, ConstraintSpec | None]],
) -> dict[str, Any]:
    """Group cases by (campaign_id, objective) and flag divergent funding on matching evidence."""
    clusters: dict[tuple[str, str], list[tuple[Request, Snapshot, Plan | None, ConstraintSpec | None]]] = defaultdict(list)
    for item in records:
        req = item[0]
        clusters[(req.campaign_id, req.objective)].append(item)

    comparable_pairs = 0
    inconsistencies: list[dict[str, str]] = []

    for (campaign_id, objective), items in sorted(clusters.items()):
        by_sig: dict[tuple[Any, ...], list[tuple[Request, Plan]]] = defaultdict(list)
        for req, snap, plan, spec in items:
            if plan is None or req.budget_usd <= 0:
                continue
            sig = _evidence_signature(snap, spec)
            if not sig[0]:
                continue
            by_sig[sig].append((req, plan))

        for sig, group in by_sig.items():
            if len(group) < 2:
                continue
            for i in range(len(group)):
                for j in range(i + 1, len(group)):
                    req_a, plan_a = group[i]
                    req_b, plan_b = group[j]
                    comparable_pairs += 1
                    funded_a = sorted(
                        (a.ad_variant_id, a.scope.scope_id)
                        for a in plan_a.allocations
                        if a.allocation_usd > 0
                    )
                    funded_b = sorted(
                        (a.ad_variant_id, a.scope.scope_id)
                        for a in plan_b.allocations
                        if a.allocation_usd > 0
                    )
                    if funded_a != funded_b:
                        inconsistencies.append(
                            {
                                "campaign_id": campaign_id,
                                "objective": objective,
                                "case_a": req_a.case_id,
                                "case_b": req_b.case_id,
                                "detail": (
                                    f"Matching confirmed evidence but divergent placements: "
                                    f"{req_a.case_id} funded {funded_a} vs {req_b.case_id} funded {funded_b}."
                                ),
                            }
                        )

    return {
        "cluster_count": len(clusters),
        "comparable_pairs": comparable_pairs,
        "inconsistencies": inconsistencies,
    }


def evaluate_run(
    *,
    csv_path: Path,
    requests_csv: Path,
    traces_dir: Path | None,
    dataset_dir: Path | None = None,
    golden_csv: Path | None = None,
    with_judge: bool = False,
    offline: bool = True,
    run_mutations_flag: bool = False,
    require_traces: bool = False,
) -> dict[str, Any]:
    """Execute the full three-layer evaluation across all requests in requests_csv."""
    resolved_ds = resolve_dataset_dir(dataset_dir)
    requests = db.load_requests(csv_path=requests_csv, dataset_dir=resolved_ds)
    csv_validation = validators.validate_output_csv(
        csv_path,
        requests_csv_path=requests_csv,
        expected_count=len(requests),
    )

    rows_by_id: dict[str, dict[str, str]] = {}
    if csv_path.exists():
        with csv_path.open("r", encoding="utf-8", newline="") as f:
            for row in csv.DictReader(f):
                cid = (row.get("case_id") or "").strip()
                if cid and cid not in rows_by_id:
                    rows_by_id[cid] = row

    cfg = get_settings(offline=True if offline else None)
    llm_client = LLMClient(cfg) if (with_judge and not offline) else None

    verdicts: list[CaseVerdict] = []
    consistency_inputs: list[tuple[Request, Snapshot, Plan | None, ConstraintSpec | None]] = []

    for req in requests:
        snap = snapshot_mod.build(req.case_id, dataset_dir=resolved_ds, request=req)
        trace, trace_err = load_trace(req.case_id, traces_dir)
        spec = extract_spec_from_trace(trace)
        row = rows_by_id.get(req.case_id)

        if row is None:
            err = f"Missing output.csv row for {req.case_id}."
            ev_res = LayerResult(layer="evidence", status="FAIL", errors=[err], checks_run=["csv_row_presence"])
            rs_res = LayerResult(layer="reasoning", status="FAIL", errors=[err], checks_run=["csv_row_presence"])
            dc_res = LayerResult(layer="decision", status="FAIL", errors=[err], checks_run=["csv_row_presence"])
            verdicts.append(
                CaseVerdict(
                    case_id=req.case_id,
                    verdict="FAIL",
                    reasons=[err],
                    steps_checked=["csv_row_presence"],
                    evidence=ev_res,
                    reasoning=rs_res,
                    decision=dc_res,
                )
            )
            consistency_inputs.append((req, snap, None, spec))
            continue

        plan, parse_errs = row_dict_to_plan(row, trace=trace)
        if plan is None:
            ev_res = LayerResult(layer="evidence", status="FAIL", errors=parse_errs, checks_run=["csv_schema"])
            rs_res = LayerResult(layer="reasoning", status="FAIL", errors=parse_errs, checks_run=["csv_schema"])
            dc_res = LayerResult(layer="decision", status="FAIL", errors=parse_errs, checks_run=["csv_schema"])
            verdicts.append(
                CaseVerdict(
                    case_id=req.case_id,
                    verdict="FAIL",
                    reasons=parse_errs,
                    steps_checked=["csv_schema"],
                    evidence=ev_res,
                    reasoning=rs_res,
                    decision=dc_res,
                )
            )
            consistency_inputs.append((req, snap, None, spec))
            continue

        ev_res = evaluate_evidence(
            plan,
            snap,
            trace,
            dataset_dir=resolved_ds,
            require_trace=require_traces,
            check_sqlite=True,
        )
        if trace_err:
            ev_res.errors.append(trace_err)
            ev_res.status = "FAIL"

        rs_res = evaluate_reasoning(
            plan,
            snap,
            trace,
            spec=spec,
            dataset_dir=resolved_ds,
        )
        dc_res = evaluate_decision(
            plan,
            snap,
            spec=spec,
            dataset_dir=resolved_ds,
        )

        judge_dict: dict[str, Any] | None = None
        if llm_client is not None:
            jv = run_judge(plan, snap, trace, client=llm_client, settings=cfg)
            judge_dict = jv.model_dump()

        verdict = combine_case_verdict(ev_res, rs_res, dc_res, judge=judge_dict)
        reasons = (
            ev_res.errors
            + rs_res.errors
            + dc_res.errors
            + ev_res.warnings
            + rs_res.warnings
            + dc_res.warnings
        )
        if judge_dict:
            if not judge_dict.get("coherent", True):
                reasons.extend(judge_dict.get("issues") or [judge_dict.get("summary", "Judge flagged issue")])
            else:
                fallback_notes = [
                    str(iss) for iss in (judge_dict.get("issues") or [])
                    if "judge degraded fallback" in str(iss).lower()
                ]
                reasons.extend(fallback_notes)
        if not reasons:
            reasons = ["All evidence, reasoning, and decision checks passed."]

        steps_checked = ev_res.checks_run + rs_res.checks_run + dc_res.checks_run
        if judge_dict is not None:
            steps_checked.append("llm_judge")

        verdicts.append(
            CaseVerdict(
                case_id=req.case_id,
                verdict=verdict,
                reasons=reasons,
                steps_checked=steps_checked,
                evidence=ev_res,
                reasoning=rs_res,
                decision=dc_res,
                degraded=plan.degraded,
                judge=judge_dict,
            )
        )
        consistency_inputs.append((req, snap, plan, spec))

    consistency = run_consistency_check(consistency_inputs)
    if consistency["inconsistencies"]:
        flagged_cases: dict[str, list[str]] = defaultdict(list)
        for inc in consistency["inconsistencies"]:
            flagged_cases[inc["case_a"]].append(inc["detail"])
            flagged_cases[inc["case_b"]].append(inc["detail"])
        for v in verdicts:
            if v.case_id in flagged_cases:
                if v.verdict == "PASS":
                    v.verdict = "WARN"
                if v.reasons == ["All evidence, reasoning, and decision checks passed."]:
                    v.reasons = flagged_cases[v.case_id]
                else:
                    v.reasons.extend(flagged_cases[v.case_id])

    golden_report: GoldenDiffReport | None = None
    if golden_csv and golden_csv.exists():
        golden_report = compare_against_golden(csv_path, golden_csv)

    mutation_report: MutationSuiteReport | None = None
    if run_mutations_flag:
        mutation_report = run_mutation_suite()

    return {
        "csv_path": str(csv_path),
        "requests_csv": str(requests_csv),
        "traces_dir": str(traces_dir) if traces_dir else None,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "offline": offline,
        "with_judge": bool(with_judge and not offline),
        "csv_validation": csv_validation,
        "verdicts": verdicts,
        "consistency": consistency,
        "golden": golden_report,
        "mutations": mutation_report,
    }


def _sanitize_cell(text: str) -> str:
    return " ".join(str(text).replace("|", "/").splitlines()).strip()


def format_evaluation_markdown(eval_data: dict[str, Any]) -> str:
    """Render evaluation results to evaluation.md with summary, checks, and 1 verdict per case."""
    verdicts: list[CaseVerdict] = eval_data["verdicts"]
    csv_val: validators.ValidationResult = eval_data["csv_validation"]
    consistency: dict[str, Any] = eval_data["consistency"]
    golden: GoldenDiffReport | None = eval_data.get("golden")
    mutations: MutationSuiteReport | None = eval_data.get("mutations")

    total = len(verdicts)
    pass_cnt = sum(1 for v in verdicts if v.verdict == "PASS")
    warn_cnt = sum(1 for v in verdicts if v.verdict == "WARN")
    fail_cnt = sum(1 for v in verdicts if v.verdict == "FAIL")
    deg_cnt = sum(1 for v in verdicts if v.degraded)

    ev_pass = sum(1 for v in verdicts if v.evidence.status == "PASS")
    rs_pass = sum(1 for v in verdicts if v.reasoning.status == "PASS")
    dc_pass = sum(1 for v in verdicts if v.decision.status == "PASS")

    lines = [
        "# Mizan Evaluation Report",
        "",
        f"- **Generated At**: `{eval_data['generated_at']}`",
        f"- **Output CSV**: `{eval_data['csv_path']}` (CSV contract valid: `{csv_val.ok}`)",
        f"- **Requests CSV**: `{eval_data['requests_csv']}`",
        f"- **Traces Dir**: `{eval_data['traces_dir']}`",
        f"- **Mode**: `{'offline' if eval_data['offline'] else 'online'}` (LLM judge: `{eval_data['with_judge']}`)",
        "",
        "## Summary Metrics",
        "",
        "| Metric | Count | Rate |",
        "| --- | ---: | ---: |",
        f"| Total Scored Cases | {total} | 100.0% |",
        f"| Overall `PASS` | {pass_cnt} | {100.0 * pass_cnt / max(1, total):.1f}% |",
        f"| Overall `WARN` | {warn_cnt} | {100.0 * warn_cnt / max(1, total):.1f}% |",
        f"| Overall `FAIL` | {fail_cnt} | {100.0 * fail_cnt / max(1, total):.1f}% |",
        f"| Degraded Mode Cases | {deg_cnt} | {100.0 * deg_cnt / max(1, total):.1f}% |",
        f"| Evidence Layer `PASS` | {ev_pass} | {100.0 * ev_pass / max(1, total):.1f}% |",
        f"| Reasoning Layer `PASS` | {rs_pass} | {100.0 * rs_pass / max(1, total):.1f}% |",
        f"| Decision Layer `PASS` | {dc_pass} | {100.0 * dc_pass / max(1, total):.1f}% |",
        "",
    ]

    if not csv_val.ok:
        lines.append("### CSV Contract Errors")
        lines.append("")
        for err in csv_val.errors[:20]:
            lines.append(f"- {err}")
        lines.append("")

    if golden is not None and golden.matched_cases > 0:
        lines.append(golden.to_markdown())

    lines.extend([
        "## Cross-Case Consistency Check",
        "",
        f"- **Clusters (`(campaign_id, objective)`)**: {consistency['cluster_count']}",
        f"- **Comparable Evidence Pairs Checked**: {consistency['comparable_pairs']}",
        f"- **Flagged Unexplained Divergences**: {len(consistency['inconsistencies'])}",
        "",
    ])
    for inc in consistency["inconsistencies"][:20]:
        lines.append(f"- `{inc['case_a']}` vs `{inc['case_b']}` ({inc['campaign_id']}, {inc['objective']}): {inc['detail']}")
    if consistency["inconsistencies"]:
        lines.append("")

    if mutations is not None:
        lines.append(mutations.to_markdown())

    lines.extend([
        "## Per-Case Verdicts",
        "",
        "| case_id | verdict | evidence | reasoning | decision | degraded | steps_checked | reason |",
        "| --- | --- | --- | --- | --- | --- | --- | --- |",
    ])
    for v in verdicts:
        reason_str = _sanitize_cell("; ".join(v.reasons[:3]))
        if len(v.reasons) > 3:
            reason_str += f" (+{len(v.reasons) - 3} more)"
        steps_str = ", ".join(v.steps_checked)
        lines.append(
            f"| `{v.case_id}` | **{v.verdict}** | {v.evidence.status} | "
            f"{v.reasoning.status} | {v.decision.status} | {v.degraded} | "
            f"{_sanitize_cell(steps_str)} | {reason_str} |"
        )
    lines.append("")
    return "\n".join(lines)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Mizan three-layer evaluator and QA runner.")
    p.add_argument("--csv", required=True, help="Path to generated output.csv")
    p.add_argument("--requests", required=True, help="Path to requests CSV (marketing_requests.csv or sample)")
    p.add_argument("--traces-dir", default=str(CODE_DIR / "traces"), help="Path to traces directory")
    p.add_argument("--out", default=str(CODE_DIR / "evaluation" / "evaluation.md"), help="Output evaluation.md path")
    p.add_argument("--usage-out", default=str(CODE_DIR / "evaluation" / "usage_report.md"), help="Output usage_report.md path")
    p.add_argument("--usage-jsonl", default=str(REPO_ROOT / "usage.jsonl"), help="Path to usage.jsonl ledger")
    p.add_argument("--dataset-dir", default=None, help="Optional dataset directory override")
    p.add_argument("--golden", default=None, help="Optional golden sample_output.csv path")
    p.add_argument("--offline", action="store_true", help="Run strictly offline with zero LLM API calls")
    p.add_argument("--with-judge", action="store_true", help="Run optional LLM judge (ignored when --offline)")
    p.add_argument("--run-mutations", action="store_true", help="Run seeded-fault mutation catch-rate suite")
    p.add_argument("--require-traces", action="store_true", help="Fail cases missing trace files")
    p.add_argument("--since-iso", default=None, help="Optional ISO timestamp lower bound for usage_report")
    p.add_argument("--strict", action="store_true", help="Return exit code 1 if any case has verdict FAIL")
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    csv_path = Path(args.csv)
    requests_csv = Path(args.requests)
    traces_dir = Path(args.traces_dir) if args.traces_dir else None
    dataset_dir = resolve_dataset_dir(args.dataset_dir)
    golden_csv = Path(args.golden) if args.golden else (dataset_dir / "sample_output.csv")

    eval_data = evaluate_run(
        csv_path=csv_path,
        requests_csv=requests_csv,
        traces_dir=traces_dir,
        dataset_dir=dataset_dir,
        golden_csv=golden_csv if golden_csv.exists() else None,
        with_judge=bool(args.with_judge),
        offline=bool(args.offline),
        run_mutations_flag=bool(args.run_mutations),
        require_traces=bool(args.require_traces),
    )

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(format_evaluation_markdown(eval_data), encoding="utf-8", newline="\n")

    verdicts: list[CaseVerdict] = eval_data["verdicts"]
    if args.usage_out:
        usage_summary: UsageSummary = write_usage_report(
            Path(args.usage_jsonl),
            Path(args.usage_out),
            request_count=len(verdicts),
            since_iso=args.since_iso,
        )
        print(
            f"USAGE: calls={usage_summary.total_calls} "
            f"tokens={usage_summary.total_tokens} "
            f"est_cost=${usage_summary.estimated_total_cost_usd:.4f}",
            flush=True,
        )

    pass_cnt = sum(1 for v in verdicts if v.verdict == "PASS")
    warn_cnt = sum(1 for v in verdicts if v.verdict == "WARN")
    fail_cnt = sum(1 for v in verdicts if v.verdict == "FAIL")
    print(
        f"EVALUATED {len(verdicts)} case(s): PASS={pass_cnt}, WARN={warn_cnt}, FAIL={fail_cnt} -> {out_path}",
        flush=True,
    )

    muts: MutationSuiteReport | None = eval_data.get("mutations")
    if muts is not None:
        print(
            f"MUTATIONS: {muts.total_caught}/{muts.total_mutations} caught | "
            f"hard={muts.hard_constraint_catch_rate * 100:.1f}% "
            f"reasoning={muts.reasoning_catch_rate * 100:.1f}%",
            flush=True,
        )
        if not muts.baseline_clean_passed or muts.hard_constraint_catch_rate < 1.0 or muts.reasoning_catch_rate < 0.9:
            return 1

    if args.strict and (fail_cnt > 0 or not eval_data["csv_validation"].ok):
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
