"""As-of snapshot reconstruction, delivery pooling, and status labeling."""

from __future__ import annotations

import re
from collections import defaultdict
from pathlib import Path
from typing import Any, Literal

from mizan.data import briefs, db
from mizan.schemas import (
    ABComparisonRecord,
    ABTestArm,
    DeliveryRecord,
    OptionCaps,
    OptionStats,
    OutcomeSummary,
    Request,
    ScopeInfo,
    SecondarySummary,
    Snapshot,
    StatusLiteral,
    VideoSegmentRecord,
)

_EXPLICIT_WINDOW_DAYS: dict[str, int] = {
    "seven_day_": 7,
}


def eval_operator(value: float, operator: Literal["<=", "<", ">=", ">"], limit: float) -> bool:
    """Evaluate a secondary limit comparison."""
    if operator == "<=":
        return value <= limit
    if operator == "<":
        return value < limit
    if operator == ">=":
        return value >= limit
    if operator == ">":
        return value > limit
    raise ValueError(f"Unsupported secondary operator: {operator!r}")


def _pool_status(statuses: list[StatusLiteral]) -> StatusLiteral:
    """Pool delivery statuses: confirmed only if all confirmed, else weakest status."""
    if not statuses:
        return "unavailable"
    if all(s == "confirmed" for s in statuses):
        return "confirmed"
    for weakest in ("unavailable", "partial_window", "pending", "projected"):
        if weakest in statuses:
            return weakest
    return statuses[0]


def _expected_window_days(metric: str) -> int | None:
    for prefix, days in _EXPLICIT_WINDOW_DAYS.items():
        if metric.startswith(prefix):
            return days
    return None


def _is_partial_outcome_definition(defn: str | None) -> bool:
    if not defn:
        return False
    low = defn.lower()
    return "partial export" in low or "partial window" in low or "partial day" in low


def _select_outcome_report(
    reports: list[dict[str, Any]],
    success_event: str,
    allow_fallback_outcome_stage: bool = False,
) -> dict[str, Any] | None:
    """Pick the latest outcome report on or before as_of (reports are pre-sorted DESC)."""
    for r in reports:
        if r.get("stage") == "outcome" and r["event"] == success_event:
            return r
    if allow_fallback_outcome_stage:
        for r in reports:
            if r.get("stage") == "outcome":
                return r
    return None


def _select_secondary_report(
    reports: list[dict[str, Any]],
    secondary_metric: str,
    allow_fallback_metric: bool = False,
) -> dict[str, Any] | None:
    """Pick the latest secondary report on or before as_of (reports are pre-sorted DESC)."""
    for r in reports:
        if r["metric"] == secondary_metric:
            return r
    if allow_fallback_metric and reports:
        return reports[0]
    return None


def _classify_outcome_report(
    row: dict[str, Any] | None, as_of: str
) -> tuple[int | None, StatusLiteral, str | None, str | None, str | None]:
    if row is None:
        return None, "unavailable", None, None, None
    count = row["count"]
    report_id = row["report_id"]
    settles_on = row["settles_on"]
    defn = row["measurement_definition"]
    if count is None:
        if settles_on is not None and settles_on >= as_of:
            return None, "pending", report_id, settles_on, defn
        return None, "unavailable", report_id, settles_on, defn
    if _is_partial_outcome_definition(defn):
        return int(count), "partial_window", report_id, None, defn
    return int(count), "confirmed", report_id, None, defn


def _classify_secondary_report(
    row: dict[str, Any] | None, as_of: str
) -> tuple[int | None, int | None, int | None, StatusLiteral, str | None, str | None, str | None]:
    if row is None:
        return None, None, None, "unavailable", None, None, None
    metric = row["metric"]
    num = row["numerator"]
    den = row["denominator"]
    wd = row["window_days"]
    report_id = row["report_id"]
    settles_on = row["settles_on"]
    if num is None:
        if settles_on is not None and settles_on >= as_of:
            return None, den, wd, "pending", report_id, settles_on, metric
        return None, den, wd, "unavailable", report_id, settles_on, metric
    if den is None or den == 0:
        return None, den, wd, "unavailable", report_id, settles_on, metric
    expected_wd = _expected_window_days(metric)
    if expected_wd is not None and wd is not None and wd < expected_wd:
        return int(num), int(den), int(wd), "partial_window", report_id, None, metric
    return int(num), int(den), int(wd), "confirmed", report_id, None, metric


def _build_delivery_record(
    d_row: dict[str, Any],
    o_reports: list[dict[str, Any]],
    s_reports: list[dict[str, Any]],
    request: Request,
    allow_peer_fallback: bool = False,
) -> tuple[DeliveryRecord, str | None, str | None]:
    """Construct a DeliveryRecord plus (measurement_definition, actual_secondary_metric)."""
    orow = _select_outcome_report(
        o_reports,
        request.success_event,
        allow_fallback_outcome_stage=allow_peer_fallback,
    )
    srow = _select_secondary_report(
        s_reports,
        request.secondary_metric,
        allow_fallback_metric=allow_peer_fallback,
    )

    o_count, o_status, o_rid, o_settles, o_defn = _classify_outcome_report(orow, request.as_of)
    s_num, s_den, s_wd, s_status, s_rid, s_settles, s_metric = _classify_secondary_report(
        srow, request.as_of
    )

    rec = DeliveryRecord(
        delivery_id=d_row["delivery_id"],
        scope_id=d_row["scope_id"],
        ad_id=d_row["ad_id"],
        delivery_date=d_row["delivery_date"],
        impressions=int(d_row["impressions"]),
        clicks=int(d_row["clicks"]),
        interactions=int(d_row["interactions"]) if d_row["interactions"] is not None else None,
        video_starts=int(d_row["video_starts"]) if d_row["video_starts"] is not None else None,
        spend_usd=float(d_row["spend_usd"]),
        outcome_count=o_count,
        outcome_status=o_status,
        outcome_report_id=o_rid,
        outcome_settles_on=o_settles,
        secondary_numerator=s_num,
        secondary_denominator=s_den,
        secondary_window_days=s_wd,
        secondary_status=s_status,
        secondary_report_id=s_rid,
        secondary_settles_on=s_settles,
    )
    return rec, o_defn, s_metric


def _sum_optional_ints(values: list[int | None]) -> int | None:
    present = [v for v in values if v is not None]
    if not present:
        return None
    return sum(present)


def _dedup_preserve(items: list[str]) -> list[str]:
    seen: set[str] = set()
    out: list[str] = []
    for item in items:
        if item and item not in seen:
            seen.add(item)
            out.append(item)
    return out


def _pool_outcome_summary(
    records: list[DeliveryRecord],
    definitions: list[str | None],
) -> OutcomeSummary:
    status = _pool_status([r.outcome_status for r in records])
    report_ids = _dedup_preserve([r.outcome_report_id for r in records if r.outcome_report_id])
    defn = next((d for d in reversed(definitions) if d), None)
    if status == "confirmed":
        val = sum(r.outcome_count or 0 for r in records)
        return OutcomeSummary(
            value=val,
            status="confirmed",
            report_ids=report_ids,
            settles_on=None,
            measurement_definition=defn,
        )
    settles_on = max(
        (r.outcome_settles_on for r in records if r.outcome_settles_on),
        default=None,
    )
    return OutcomeSummary(
        value=None,
        status=status,
        report_ids=report_ids,
        settles_on=settles_on,
        measurement_definition=defn,
    )


def _pool_secondary_summary(
    records: list[DeliveryRecord],
    actual_metrics: list[str | None],
    request: Request,
) -> SecondarySummary:
    metric_name = next((m for m in actual_metrics if m), request.secondary_metric)
    status = _pool_status([r.secondary_status for r in records])
    report_ids = _dedup_preserve([r.secondary_report_id for r in records if r.secondary_report_id])
    wds = [r.secondary_window_days for r in records if r.secondary_window_days is not None]
    window_days = min(wds) if wds else None

    if status == "confirmed":
        num = sum(r.secondary_numerator or 0 for r in records)
        den = sum(r.secondary_denominator or 0 for r in records)
        if den <= 0:
            return SecondarySummary(
                metric=metric_name,
                numerator=None,
                denominator=den,
                window_days=window_days,
                value_pct=None,
                status="unavailable",
                report_ids=report_ids,
                settles_on=None,
                operator=request.secondary_operator,
                limit_pct=request.secondary_limit_pct,
                meets_limit=None,
            )
        val_pct = round(100.0 * num / den, 2)
        meets: bool | None = None
        if metric_name == request.secondary_metric:
            meets = eval_operator(val_pct, request.secondary_operator, request.secondary_limit_pct)
        return SecondarySummary(
            metric=metric_name,
            numerator=num,
            denominator=den,
            window_days=window_days,
            value_pct=val_pct,
            status="confirmed",
            report_ids=report_ids,
            settles_on=None,
            operator=request.secondary_operator,
            limit_pct=request.secondary_limit_pct,
            meets_limit=meets,
        )

    settles_on = max(
        (r.secondary_settles_on for r in records if r.secondary_settles_on),
        default=None,
    )
    den_present = [r.secondary_denominator for r in records if r.secondary_denominator is not None]
    return SecondarySummary(
        metric=metric_name,
        numerator=None,
        denominator=sum(den_present) if len(den_present) == len(records) and den_present else None,
        window_days=window_days,
        value_pct=None,
        status=status,
        report_ids=report_ids,
        settles_on=settles_on,
        operator=request.secondary_operator,
        limit_pct=request.secondary_limit_pct,
        meets_limit=None,
    )


def _row_to_scope_info(row: dict[str, Any]) -> ScopeInfo:
    elig_raw = row.get("eligible")
    return ScopeInfo(
        scope_id=row["scope_id"],
        case_id=row.get("case_id"),
        country=row["country"],
        region=row.get("region"),
        audience=row["audience"],
        platform=row["platform"],
        channel=row["channel"],
        device=row.get("device"),
        os=row.get("os"),
        language=row.get("language"),
        age_band=row.get("age_band"),
        eligible=bool(elig_raw) if elig_raw is not None else None,
        max_spend_usd=float(row["max_spend_usd"]) if row.get("max_spend_usd") is not None else None,
    )


_QUOTED_TEXT_RE = re.compile(r'[“"][^”"]*[”"]')
_MULTI_CHANGE_RE = re.compile(r"\b(?:both|multiple|several|also|different)\b")
_CHANGE_CLAUSE_RES = (
    re.compile(r"\badded\b"),
    re.compile(r"\bchanged\b"),
    re.compile(r"\breplaced\b"),
    re.compile(r"\bremoved\b"),
)


def _infer_isolates_creative(ab_rows: list[dict[str, Any]]) -> bool:
    """Heuristically determine whether a completed A/B test isolates a single creative change."""
    fixed_texts = " ".join(
        _QUOTED_TEXT_RE.sub('""', r.get("held_fixed") or "") for r in ab_rows
    ).lower()
    if not any(kw in fixed_texts for kw in ("audience", "placement", "eligibility", "market")):
        return False

    for row in ab_rows:
        changed = _QUOTED_TEXT_RE.sub('""', row.get("changed_element") or "").lower()
        if _MULTI_CHANGE_RE.search(changed):
            return False
        clause_hits = sum(1 for pat in _CHANGE_CLAUSE_RES if pat.search(changed))
        if clause_hits >= 2 or len(_CHANGE_CLAUSE_RES[1].findall(changed)) >= 2:
            return False
    return True


def _build_option_stats(
    ad_id: str,
    scope_id: str,
    ad_info: dict[str, Any],
    scope_info: ScopeInfo,
    deliv_rows: list[dict[str, Any]],
    outcome_by_deliv: dict[str, list[dict[str, Any]]],
    secondary_by_deliv: dict[str, list[dict[str, Any]]],
    latest_ad_limit: dict[str, Any] | None,
    request: Request,
    is_peer: bool,
) -> OptionStats:
    records: list[DeliveryRecord] = []
    defns: list[str | None] = []
    sec_metrics: list[str | None] = []

    for d_row in deliv_rows:
        did = d_row["delivery_id"]
        rec, defn, sec_m = _build_delivery_record(
            d_row,
            outcome_by_deliv.get(did, []),
            secondary_by_deliv.get(did, []),
            request,
            allow_peer_fallback=is_peer,
        )
        records.append(rec)
        defns.append(defn)
        sec_metrics.append(sec_m)

    outcome_summary = _pool_outcome_summary(records, defns)
    secondary_summary = _pool_secondary_summary(records, sec_metrics, request)
    pending_ids = [
        r.delivery_id
        for r in records
        if r.outcome_status == "pending" or r.secondary_status == "pending"
    ]

    if is_peer:
        caps = OptionCaps()
        eligible = False
    else:
        ad_limit_ids = [latest_ad_limit["limit_id"]] if latest_ad_limit else []
        caps = OptionCaps(
            scope_max_usd=scope_info.max_spend_usd,
            ad_max_usd=(
                float(latest_ad_limit["max_spend_usd"])
                if latest_ad_limit and latest_ad_limit["max_spend_usd"] is not None
                else None
            ),
            capacity_units=(
                int(latest_ad_limit["remaining_capacity"])
                if latest_ad_limit and latest_ad_limit["remaining_capacity"] is not None
                else None
            ),
            ad_limit_ids=ad_limit_ids,
            limit_reason=(
                str(latest_ad_limit["reason"])
                if latest_ad_limit and latest_ad_limit.get("reason") is not None
                else None
            ),
        )
        eligible = bool(scope_info.eligible)

    source_ids = _dedup_preserve(
        [scope_id, ad_id]
        + [r.delivery_id for r in records]
        + outcome_summary.report_ids
        + secondary_summary.report_ids
        + caps.ad_limit_ids
    )

    return OptionStats(
        ad_id=ad_id,
        scope_id=scope_id,
        ad_source=ad_info["ad_source"],
        brand=ad_info["brand"],
        eligible=eligible,
        spend_usd=round(sum(r.spend_usd for r in records), 2),
        impressions=sum(r.impressions for r in records),
        clicks=sum(r.clicks for r in records),
        interactions=_sum_optional_ints([r.interactions for r in records]),
        video_starts=_sum_optional_ints([r.video_starts for r in records]),
        deliveries=records,
        pending_delivery_ids=pending_ids,
        outcome=outcome_summary,
        secondary=secondary_summary,
        caps=caps,
        source_ids=source_ids,
    )


def build(
    case_id: str,
    dataset_dir: str | Path | None = None,
    request: Request | None = None,
    requests_csv: str | Path | None = None,
) -> Snapshot:
    """Build an as-of Snapshot for `case_id` using only evidence on or before request.as_of."""
    req = request or db.load_request(case_id, csv_path=requests_csv, dataset_dir=dataset_dir)
    as_of = req.as_of
    brief = briefs.load_brief(req.campaign_id, dataset_dir=dataset_dir)

    case_scope_rows = db.fetch_case_scopes(req.case_id, dataset_dir=dataset_dir)
    case_scope_map: dict[str, ScopeInfo] = {
        r["scope_id"]: _row_to_scope_info(r) for r in case_scope_rows
    }
    case_scope_ids = list(case_scope_map.keys())

    # Campaign deliveries within the case's scopes on or before as_of
    deliv_rows = db.fetch_deliveries_for_scopes(case_scope_ids, as_of, dataset_dir=dataset_dir)

    # Peer ads linked to this campaign_id and their deliveries on or before as_of
    peer_ad_rows = db.fetch_campaign_peer_ads(req.campaign_id, dataset_dir=dataset_dir)
    peer_ad_ids = [a["ad_id"] for a in peer_ad_rows]
    peer_deliv_rows = db.fetch_deliveries_for_ads(peer_ad_ids, as_of, dataset_dir=dataset_dir)

    # Load ads catalog for all seen ad_ids
    all_ad_ids = sorted({d["ad_id"] for d in deliv_rows} | set(peer_ad_ids))
    ads_map = db.fetch_ads_by_ids(all_ad_ids, dataset_dir=dataset_dir)

    # Load peer scopes so every peer_option has a ScopeInfo in snapshot.scopes
    peer_scope_ids = sorted({d["scope_id"] for d in peer_deliv_rows if d["scope_id"] not in case_scope_map})
    peer_scope_rows = db.fetch_scopes_by_ids(peer_scope_ids, dataset_dir=dataset_dir)
    peer_scope_map: dict[str, ScopeInfo] = {
        r["scope_id"]: _row_to_scope_info(r) for r in peer_scope_rows
    }

    # Fetch outcome and secondary reports on or before as_of for all campaign + peer deliveries
    all_deliv_ids = sorted({d["delivery_id"] for d in deliv_rows} | {d["delivery_id"] for d in peer_deliv_rows})
    outcome_rows = db.fetch_outcome_reports_for_deliveries(all_deliv_ids, as_of, dataset_dir=dataset_dir)
    secondary_rows = db.fetch_secondary_reports_for_deliveries(all_deliv_ids, as_of, dataset_dir=dataset_dir)

    outcome_by_deliv: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in outcome_rows:
        outcome_by_deliv[row["delivery_id"]].append(row)

    secondary_by_deliv: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in secondary_rows:
        secondary_by_deliv[row["delivery_id"]].append(row)

    # Fetch ad_limits with effective_on <= as_of AND reported_on <= as_of
    ad_limit_rows = db.fetch_ad_limits_for_scopes(case_scope_ids, as_of, dataset_dir=dataset_dir)
    latest_limit_by_pair: dict[tuple[str, str], dict[str, Any]] = {}
    for row in ad_limit_rows:
        pair = (row["ad_id"], row["scope_id"])
        if pair not in latest_limit_by_pair:
            latest_limit_by_pair[pair] = row

    # Group campaign deliveries by (ad_id, scope_id); exclude any peer ads from snapshot.options
    campaign_groups: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    extra_peer_delivs: list[dict[str, Any]] = []
    for d_row in deliv_rows:
        ad_info = ads_map.get(d_row["ad_id"])
        if ad_info is None:
            continue
        if ad_info["ad_source"] == "peer":
            extra_peer_delivs.append(d_row)
            continue
        campaign_groups[(d_row["ad_id"], d_row["scope_id"])].append(d_row)

    options: list[OptionStats] = []
    for (ad_id, scope_id) in sorted(campaign_groups):
        options.append(
            _build_option_stats(
                ad_id=ad_id,
                scope_id=scope_id,
                ad_info=ads_map[ad_id],
                scope_info=case_scope_map[scope_id],
                deliv_rows=campaign_groups[(ad_id, scope_id)],
                outcome_by_deliv=outcome_by_deliv,
                secondary_by_deliv=secondary_by_deliv,
                latest_ad_limit=latest_limit_by_pair.get((ad_id, scope_id)),
                request=req,
                is_peer=False,
            )
        )

    # Build peer_options (never funded)
    peer_groups: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    seen_peer_deliv_ids: set[str] = set()
    for d_row in peer_deliv_rows + extra_peer_delivs:
        did = d_row["delivery_id"]
        if did in seen_peer_deliv_ids:
            continue
        seen_peer_deliv_ids.add(did)
        peer_groups[(d_row["ad_id"], d_row["scope_id"])].append(d_row)

    all_scope_map = {**case_scope_map, **peer_scope_map}
    peer_options: list[OptionStats] = []
    for (ad_id, scope_id) in sorted(peer_groups):
        scope_info = all_scope_map.get(scope_id)
        if scope_info is None:
            continue
        peer_options.append(
            _build_option_stats(
                ad_id=ad_id,
                scope_id=scope_id,
                ad_info=ads_map[ad_id],
                scope_info=scope_info,
                deliv_rows=peer_groups[(ad_id, scope_id)],
                outcome_by_deliv=outcome_by_deliv,
                secondary_by_deliv=secondary_by_deliv,
                latest_ad_limit=None,
                request=req,
                is_peer=True,
            )
        )

    # Build A/B comparisons from case deliveries on or before as_of
    case_deliv_map = {d["delivery_id"]: d for d in deliv_rows}
    case_deliv_ids = list(case_deliv_map.keys())
    ab_rows = db.fetch_ab_tests_for_deliveries(case_deliv_ids, as_of, dataset_dir=dataset_dir)
    ab_by_comp: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in ab_rows:
        ab_by_comp[row["comparison_id"]].append(row)

    ab_tests: list[ABComparisonRecord] = []
    for comp_id in sorted(ab_by_comp):
        comp_rows = ab_by_comp[comp_id]
        arms_by_id: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for row in comp_rows:
            arms_by_id[row["arm_id"]].append(row)

        arm_records: list[ABTestArm] = []
        for arm_id in sorted(arms_by_id):
            a_rows = arms_by_id[arm_id]
            d_rows = [case_deliv_map[r["delivery_id"]] for r in a_rows if r["delivery_id"] in case_deliv_map]
            records: list[DeliveryRecord] = []
            defns: list[str | None] = []
            sec_ms: list[str | None] = []
            for d_row in d_rows:
                did = d_row["delivery_id"]
                rec, defn, sec_m = _build_delivery_record(
                    d_row,
                    outcome_by_deliv.get(did, []),
                    secondary_by_deliv.get(did, []),
                    req,
                    allow_peer_fallback=False,
                )
                records.append(rec)
                defns.append(defn)
                sec_ms.append(sec_m)

            out_sum = _pool_outcome_summary(records, defns)
            sec_sum = _pool_secondary_summary(records, sec_ms, req)
            arm_records.append(
                ABTestArm(
                    comparison_id=comp_id,
                    arm_id=arm_id,
                    delivery_ids=[r.delivery_id for r in records],
                    ad_ids=_dedup_preserve([r.ad_id for r in records]),
                    scope_ids=_dedup_preserve([r.scope_id for r in records]),
                    assignment_method=a_rows[0]["assignment_method"],
                    changed_element=a_rows[0]["changed_element"],
                    held_fixed=a_rows[0]["held_fixed"],
                    reported_on=max(r["reported_on"] for r in a_rows),
                    spend_usd=round(sum(r.spend_usd for r in records), 2),
                    qualifying_outcomes=out_sum.value,
                    outcome_status=out_sum.status,
                    secondary_numerator=sec_sum.numerator,
                    secondary_denominator=sec_sum.denominator,
                    secondary_rate_pct=sec_sum.value_pct,
                    secondary_status=sec_sum.status,
                    meets_limit=sec_sum.meets_limit,
                    report_ids=_dedup_preserve(out_sum.report_ids + sec_sum.report_ids),
                )
            )

        ab_tests.append(
            ABComparisonRecord(
                comparison_id=comp_id,
                reported_on=max(r["reported_on"] for r in comp_rows),
                assignment_method=comp_rows[0]["assignment_method"],
                changed_element=" | ".join(_dedup_preserve([r["changed_element"] for r in comp_rows])),
                held_fixed=" | ".join(_dedup_preserve([r["held_fixed"] for r in comp_rows])),
                isolates_creative=_infer_isolates_creative(comp_rows),
                arms=arm_records,
            )
        )

    # Build video segment metrics for case deliveries with reported_on <= as_of
    vsm_rows = db.fetch_video_segments_for_deliveries(case_deliv_ids, as_of, dataset_dir=dataset_dir)
    video_segments = [
        VideoSegmentRecord(
            segment_report_id=r["segment_report_id"],
            delivery_id=r["delivery_id"],
            ad_id=case_deliv_map[r["delivery_id"]]["ad_id"],
            scope_id=case_deliv_map[r["delivery_id"]]["scope_id"],
            segment_start_ms=int(r["segment_start_ms"]),
            segment_end_ms=int(r["segment_end_ms"]),
            playbacks_at_start=int(r["playbacks_at_start"]),
            playbacks_at_end=int(r["playbacks_at_end"]),
            cta_clicks=int(r["cta_clicks"]) if r["cta_clicks"] is not None else None,
            reported_on=r["reported_on"],
        )
        for r in vsm_rows
        if r["delivery_id"] in case_deliv_map
    ]

    scopes = [case_scope_map[sid] for sid in case_scope_ids] + [
        peer_scope_map[sid] for sid in sorted(peer_scope_map)
    ]

    all_source_ids = _dedup_preserve(
        [req.case_id]
        + [s.scope_id for s in scopes]
        + [sid for opt in options for sid in opt.source_ids]
        + [sid for opt in peer_options for sid in opt.source_ids]
        + [ab.comparison_id for ab in ab_tests]
        + [rid for ab in ab_tests for arm in ab.arms for rid in arm.report_ids]
        + [v.segment_report_id for v in video_segments]
    )

    return Snapshot(
        request=req,
        brief=brief,
        scopes=scopes,
        options=options,
        peer_options=peer_options,
        ab_tests=ab_tests,
        video_segments=video_segments,
        all_source_ids=all_source_ids,
    )


def _compute_primary_display(opt: OptionStats, req: Request) -> str:
    if opt.outcome.status != "confirmed" or opt.outcome.value is None:
        return f"None ({opt.outcome.status})"
    if req.objective == "cost_per_outcome":
        if opt.outcome.value <= 0:
            return "unavailable (0 outcomes)"
        return f"${opt.spend_usd / opt.outcome.value:.2f}"
    if req.objective == "max_confirmed_outcomes":
        return f"{opt.outcome.value}"
    # net_value
    if req.outcome_value_usd is None:
        return f"{opt.outcome.value} outcomes (unit value in request)"
    unit_net = req.outcome_value_usd - (req.incentive_cost_usd or 0.0)
    nv = opt.outcome.value * unit_net - opt.spend_usd
    return f"${nv:.2f}"


def describe_snapshot(
    case_id: str,
    dataset_dir: str | Path | None = None,
    snapshot: Snapshot | None = None,
) -> str:
    """Return a compact human/LLM-readable table summarizing the snapshot."""
    snap = snapshot or build(case_id, dataset_dir=dataset_dir)
    req = snap.request
    lines = [
        f"Case: {req.case_id} | Campaign: {req.campaign_id} | as_of: {req.as_of} | deadline: {req.decision_deadline}",
        f"Budget: ${req.budget_usd:.2f} | Objective: {req.objective} ({req.success_event})",
        f"Secondary limit: {req.secondary_metric} {req.secondary_operator} {req.secondary_limit_pct}%",
    ]
    if req.outcome_value_usd is not None or req.incentive_cost_usd is not None:
        lines.append(
            f"Economics: outcome_value_usd={req.outcome_value_usd}, incentive_cost_usd={req.incentive_cost_usd}"
        )
    if snap.brief:
        lines.append(
            f"Brief: {snap.brief.title} | Total=${snap.brief.total_budget_usd:.0f} | Testing=${snap.brief.testing_allowance_usd}"
        )

    lines.append("")
    lines.append("Scopes:")
    lines.append("scope_id | region | channel | os | lang | eligible | max_spend_usd")
    for s in snap.scopes:
        if s.case_id is None:
            continue
        cap = f"${s.max_spend_usd:.0f}" if s.max_spend_usd is not None else "uncapped"
        lines.append(
            f"{s.scope_id} | {s.region or s.country} | {s.channel} | {s.os or '-'} | {s.language or '-'} | {s.eligible} | {cap}"
        )

    lines.append("")
    lines.append("Campaign Options (pooled per ad_id, scope_id):")
    lines.append("ad_id | scope_id | elig | spend | outcomes | primary | secondary | meets | ad_cap | scope_cap | pending_delivs")
    for opt in snap.options:
        out_str = (
            f"{opt.outcome.value} ({opt.outcome.status})"
            if opt.outcome.value is not None
            else f"- ({opt.outcome.status})"
        )
        if opt.secondary.value_pct is not None:
            sec_str = f"{opt.secondary.value_pct:.2f}% ({opt.secondary.numerator}/{opt.secondary.denominator})"
        else:
            sec_str = f"- ({opt.secondary.status})"
        ad_cap = f"${opt.caps.ad_max_usd:.0f}" if opt.caps.ad_max_usd is not None else "-"
        sc_cap = f"${opt.caps.scope_max_usd:.0f}" if opt.caps.scope_max_usd is not None else "-"
        pend = ",".join(opt.pending_delivery_ids) if opt.pending_delivery_ids else "-"
        lines.append(
            f"{opt.ad_id} | {opt.scope_id} | {opt.eligible} | ${opt.spend_usd:.2f} | {out_str} | "
            f"{_compute_primary_display(opt, req)} | {sec_str} | {opt.secondary.meets_limit} | {ad_cap} | {sc_cap} | {pend}"
        )

    ad_limit_notes = [
        f"{','.join(opt.caps.ad_limit_ids)} ({opt.ad_id}, {opt.scope_id}): {opt.caps.limit_reason}"
        for opt in snap.options
        if opt.caps.limit_reason
    ]
    if ad_limit_notes:
        lines.append("")
        lines.append("Active Ad Limits / Terms (as of cutoff):")
        lines.extend(ad_limit_notes)

    if snap.peer_options:
        lines.append("")
        lines.append("Peer Benchmarks (never funded):")
        for p in snap.peer_options:
            sec_str = f"{p.secondary.value_pct:.2f}% ({p.secondary.metric})" if p.secondary.value_pct is not None else p.secondary.status
            lines.append(
                f"{p.ad_id} ({p.brand}) | {p.scope_id} | spend=${p.spend_usd:.2f} | outcomes={p.outcome.value} ({p.outcome.status}) | sec={sec_str}"
            )

    if snap.ab_tests:
        lines.append("")
        lines.append("Completed A/B Comparisons:")
        for ab in snap.ab_tests:
            lines.append(f"{ab.comparison_id} (reported {ab.reported_on}, isolates_creative={ab.isolates_creative}):")
            for arm in ab.arms:
                cpo = (
                    f"${arm.spend_usd / arm.qualifying_outcomes:.2f}"
                    if arm.outcome_status == "confirmed" and arm.qualifying_outcomes
                    else arm.outcome_status
                )
                lines.append(
                    f"  {arm.arm_id} ads={arm.ad_ids} delivs={arm.delivery_ids} spend=${arm.spend_usd:.2f} "
                    f"outcomes={arm.qualifying_outcomes} cpo={cpo} sec={arm.secondary_rate_pct}% meets={arm.meets_limit}"
                )

    if snap.video_segments:
        lines.append("")
        lines.append("Video Segment Metrics:")
        for v in snap.video_segments:
            rate = (100.0 * v.cta_clicks / v.playbacks_at_start) if (v.cta_clicks is not None and v.playbacks_at_start > 0) else 0.0
            lines.append(
                f"{v.segment_report_id} | {v.delivery_id} ({v.ad_id}) | {v.segment_start_ms}-{v.segment_end_ms}ms | "
                f"start={v.playbacks_at_start} end={v.playbacks_at_end} cta={v.cta_clicks} ({rate:.2f}%)"
            )

    return "\n".join(lines)
