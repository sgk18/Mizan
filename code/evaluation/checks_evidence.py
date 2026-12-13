"""Evidence layer checks for Mizan evaluator.

Verifies:
1. Trace tool-retrieval completeness (brief/snapshot/request, A/B, creative/video when applicable, or degraded).
2. Zero cutoff leakage in trace tool results (delivery_date / reported_on / effective_on <= as_of).
3. Non-empty evidence_refs when allocations or decision_metrics are present.
4. Every evidence_ref (plus analyzed comparison_ids and creative source_ids) exists in SQLite/snapshot
   and has date <= as_of.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

from mizan import validators
from mizan.config import resolve_dataset_dir
from mizan.data import db
from mizan.schemas import Plan, Snapshot, Trace

from evaluation.common import LayerResult, combine_layer_status, is_iso_date

_CUTOFF_DATE_KEYS: tuple[str, ...] = ("delivery_date", "reported_on", "effective_on")


@dataclass(frozen=True)
class SourceDateInfo:
    source_kind: str
    date_str: str | None
    case_id: str | None = None


_SQLITE_INDEX_CACHE: dict[Path, dict[str, SourceDateInfo]] = {}


def clear_sqlite_index_cache() -> None:
    """Clear cached SQLite source index (used by unit tests with temporary datasets)."""
    _SQLITE_INDEX_CACHE.clear()


def _load_sqlite_source_index(dataset_dir: str | Path | None = None) -> dict[str, SourceDateInfo]:
    """Load all dataset source IDs and their publication/effective dates into memory."""
    base = resolve_dataset_dir(dataset_dir)
    if base in _SQLITE_INDEX_CACHE:
        return _SQLITE_INDEX_CACHE[base]

    index: dict[str, SourceDateInfo] = {}
    if not base.exists():
        return index

    def _safe_query(db_name: str, sql: str) -> list[dict[str, Any]]:
        try:
            return db.query_all(db_name, sql, dataset_dir=base)
        except FileNotFoundError:
            return []

    for row in _safe_query("case_scopes.sqlite", "SELECT scope_id, case_id FROM case_scopes"):
        sid = str(row["scope_id"])
        cid = str(row["case_id"]) if row.get("case_id") is not None else None
        index[sid] = SourceDateInfo("scope", None, cid)
        if cid:
            index.setdefault(cid, SourceDateInfo("case", None, cid))

    for row in _safe_query("ads.sqlite", "SELECT ad_id FROM ads"):
        index[str(row["ad_id"])] = SourceDateInfo("ad", None)

    for row in _safe_query(
        "delivery_report.sqlite",
        "SELECT delivery_id, delivery_date FROM delivery_report",
    ):
        index[str(row["delivery_id"])] = SourceDateInfo(
            "delivery",
            str(row["delivery_date"]) if row.get("delivery_date") else None,
        )

    for row in _safe_query(
        "outcome_reports.sqlite",
        "SELECT report_id, reported_on FROM outcome_reports",
    ):
        index[str(row["report_id"])] = SourceDateInfo(
            "outcome_report",
            str(row["reported_on"]) if row.get("reported_on") else None,
        )

    for row in _safe_query(
        "secondary_reports.sqlite",
        "SELECT report_id, reported_on FROM secondary_reports",
    ):
        index[str(row["report_id"])] = SourceDateInfo(
            "secondary_report",
            str(row["reported_on"]) if row.get("reported_on") else None,
        )

    for row in _safe_query(
        "ad_limits.sqlite",
        "SELECT limit_id, effective_on, reported_on FROM ad_limits",
    ):
        dates = [str(d) for d in (row.get("effective_on"), row.get("reported_on")) if d]
        max_date = max(dates) if dates else None
        index[str(row["limit_id"])] = SourceDateInfo("ad_limit", max_date)

    ab_dates: dict[str, list[str]] = {}
    for row in _safe_query(
        "ab_tests.sqlite",
        "SELECT comparison_id, reported_on FROM ab_tests",
    ):
        comp_id = str(row["comparison_id"])
        rep = str(row["reported_on"]) if row.get("reported_on") else ""
        ab_dates.setdefault(comp_id, [])
        if rep:
            ab_dates[comp_id].append(rep)
    for comp_id, dates in ab_dates.items():
        index[comp_id] = SourceDateInfo("ab_test", min(dates) if dates else None)

    for row in _safe_query(
        "video_segment_metrics.sqlite",
        "SELECT segment_report_id, reported_on FROM video_segment_metrics",
    ):
        index[str(row["segment_report_id"])] = SourceDateInfo(
            "video_segment",
            str(row["reported_on"]) if row.get("reported_on") else None,
        )

    _SQLITE_INDEX_CACHE[base] = index
    return index


def _scan_payload_for_future_dates(
    obj: Any,
    as_of: str,
    path_prefix: str,
    errors: list[str],
) -> None:
    """Recursively inspect trace step outputs for any record dated strictly after as_of."""
    if isinstance(obj, dict):
        for key in _CUTOFF_DATE_KEYS:
            val = obj.get(key)
            if is_iso_date(val) and str(val).strip() > as_of:
                rec_id = (
                    obj.get("delivery_id")
                    or obj.get("report_id")
                    or obj.get("limit_id")
                    or obj.get("comparison_id")
                    or obj.get("segment_report_id")
                    or obj.get("ad_id")
                    or ""
                )
                label = f"{path_prefix} ({rec_id})" if rec_id else path_prefix
                errors.append(
                    f"Trace cutoff violation at {label}: {key}={val!r} > as_of={as_of!r}."
                )
        for k, v in obj.items():
            if isinstance(v, (dict, list)):
                _scan_payload_for_future_dates(v, as_of, f"{path_prefix}.{k}", errors)
    elif isinstance(obj, list):
        for idx, item in enumerate(obj):
            if isinstance(item, (dict, list)):
                _scan_payload_for_future_dates(item, as_of, f"{path_prefix}[{idx}]", errors)


def _check_snapshot_dates(snapshot: Snapshot, as_of: str, errors: list[str]) -> None:
    """Verify no delivery, A/B test, or video segment inside Snapshot is dated after as_of."""
    for opt in (*snapshot.options, *snapshot.peer_options):
        for d in opt.deliveries:
            if is_iso_date(d.delivery_date) and d.delivery_date > as_of:
                errors.append(
                    f"Snapshot cutoff violation: delivery {d.delivery_id!r} has delivery_date={d.delivery_date!r} > as_of={as_of!r}."
                )
    for ab in snapshot.ab_tests:
        if is_iso_date(ab.reported_on) and ab.reported_on > as_of:
            errors.append(
                f"Snapshot cutoff violation: ab_test {ab.comparison_id!r} has reported_on={ab.reported_on!r} > as_of={as_of!r}."
            )
    for vs in snapshot.video_segments:
        if is_iso_date(vs.reported_on) and vs.reported_on > as_of:
            errors.append(
                f"Snapshot cutoff violation: video_segment {vs.segment_report_id!r} has reported_on={vs.reported_on!r} > as_of={as_of!r}."
            )


def _check_trace_steps(
    plan: Plan,
    snapshot: Snapshot,
    trace: Trace,
    errors: list[str],
    warnings: list[str],
    checks_run: list[str],
) -> None:
    as_of = snapshot.request.as_of.strip()

    checks_run.append("trace_case_alignment")
    if trace.case_id != plan.case_id:
        errors.append(
            f"Trace case_id {trace.case_id!r} does not match plan case_id {plan.case_id!r}."
        )

    is_degraded = bool(trace.degraded or plan.degraded)
    if is_degraded:
        warnings.append(
            f"Case ran in degraded mode: {trace.degraded_reason or plan.degraded_reason or 'unspecified'}."
        )

    called_ok_tools: set[str] = set()
    for step in trace.steps:
        if not isinstance(step, dict):
            continue
        if step.get("ok") is True and step.get("tool"):
            called_ok_tools.add(str(step["tool"]))

    checks_run.append("trace_retrieval_coverage")
    if not is_degraded:
        has_brief_or_req = bool({"get_brief", "get_request"} & called_ok_tools)
        has_perf_or_snap = bool({"get_snapshot_summary", "query_performance"} & called_ok_tools)
        if not has_brief_or_req:
            errors.append("Agent trace did not successfully retrieve campaign brief or request.")
        if not has_perf_or_snap:
            errors.append("Agent trace did not successfully retrieve snapshot summary or performance metrics.")

        has_analyzed = any(c.status == "analyzed" for c in plan.comparisons)
        if snapshot.ab_tests or has_analyzed:
            if "get_ab_test" not in called_ok_tools and "get_snapshot_summary" not in called_ok_tools:
                errors.append(
                    "Completed A/B tests exist, but trace called neither get_ab_test nor get_snapshot_summary."
                )
            elif "get_ab_test" not in called_ok_tools:
                warnings.append(
                    "Completed A/B tests exist; trace retrieved get_snapshot_summary without get_ab_test."
                )

        if plan.creative_recommendations:
            if not ({"inspect_creative", "get_video_segments", "get_ab_test"} & called_ok_tools):
                warnings.append(
                    "Creative recommendations present, but trace has no inspect_creative/get_video_segments/get_ab_test call."
                )

    checks_run.append("trace_as_of_cutoff")
    for idx, step in enumerate(trace.steps):
        if isinstance(step, dict) and "result" in step:
            tool_name = step.get("tool") or f"step_{idx}"
            _scan_payload_for_future_dates(step["result"], as_of, f"trace.{tool_name}", errors)
    if trace.creative_observations:
        _scan_payload_for_future_dates(trace.creative_observations, as_of, "trace.creative_observations", errors)


def evaluate_evidence(
    plan: Plan,
    snapshot: Snapshot,
    trace: Trace | None = None,
    *,
    dataset_dir: str | Path | None = None,
    require_trace: bool = False,
    check_sqlite: bool = True,
) -> LayerResult:
    """Run all evidence-layer checks on a Plan, Snapshot, and optional Trace."""
    errors: list[str] = []
    warnings: list[str] = []
    checks_run: list[str] = []
    as_of = snapshot.request.as_of.strip()

    checks_run.append("snapshot_as_of_cutoff")
    _check_snapshot_dates(snapshot, as_of, errors)

    if trace is None:
        checks_run.append("trace_presence")
        if require_trace:
            errors.append(f"Missing execution trace for {plan.case_id}.")
        else:
            warnings.append("No trace provided; tool-retrieval and trace cutoff checks skipped.")
    else:
        _check_trace_steps(plan, snapshot, trace, errors, warnings, checks_run)

    checks_run.append("evidence_refs_presence")
    if (plan.allocations or plan.decision_metrics) and not plan.evidence_refs:
        errors.append("evidence_refs must be non-empty when allocations or decision_metrics are non-empty.")

    checks_run.append("evidence_refs_source_and_cutoff")
    valid_as_of_ids = validators._collect_valid_source_ids(snapshot)
    sqlite_index: dict[str, SourceDateInfo] = (
        _load_sqlite_source_index(dataset_dir) if check_sqlite else {}
    )

    def _validate_source_id(sid_raw: str | None, context_label: str, *, allow_none: bool = False) -> None:
        sid = (sid_raw or "").strip()
        if not sid:
            if not allow_none:
                errors.append(f"{context_label} has empty source_id.")
            return

        info = sqlite_index.get(sid)
        if info is not None and is_iso_date(info.date_str) and str(info.date_str) > as_of:
            errors.append(
                f"{context_label} cites future-dated {info.source_kind} {sid!r} (date={info.date_str!r} > as_of={as_of!r})."
            )
            return

        if sid not in valid_as_of_ids:
            if info is not None:
                errors.append(
                    f"{context_label} references {info.source_kind} {sid!r} outside case {plan.case_id!r} as-of scope."
                )
            else:
                errors.append(
                    f"{context_label} references unknown/invented source_id {sid!r}."
                )

    for idx, ref in enumerate(plan.evidence_refs):
        _validate_source_id(ref.source_id, f"evidence_refs[{idx}]")
        if not (ref.detail or "").strip():
            errors.append(f"evidence_refs[{idx}] ({ref.source_id}) has empty detail.")

    for idx, cr in enumerate(plan.creative_recommendations):
        if cr.source_id is not None and cr.source_id.strip():
            _validate_source_id(cr.source_id, f"creative_recommendations[{idx}]", allow_none=True)

    for idx, comp in enumerate(plan.comparisons):
        if comp.status == "analyzed" and comp.comparison_id:
            _validate_source_id(comp.comparison_id, f"comparisons[{idx}]")

    status = combine_layer_status(errors, warnings)
    return LayerResult(
        layer="evidence",
        status=status,
        errors=errors,
        warnings=warnings,
        checks_run=checks_run,
        details={
            "evidence_ref_count": len(plan.evidence_refs),
            "trace_present": trace is not None,
            "trace_steps_count": len(trace.steps) if trace is not None else 0,
            "degraded": bool(plan.degraded or (trace.degraded if trace is not None else False)),
        },
    )
