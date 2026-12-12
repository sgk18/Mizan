"""Acceptance, cutoff, pooling, and property tests for Team 1 (Data & Snapshot)."""

from __future__ import annotations

import csv
import json
import sqlite3
from pathlib import Path

import pytest

from mizan.config import resolve_dataset_dir
from mizan.data import briefs, db, snapshot


def _load_sample_outputs() -> dict[str, dict[str, str]]:
    path = resolve_dataset_dir() / "sample_output.csv"
    with path.open("r", encoding="utf-8", newline="") as handle:
        return {row["case_id"]: row for row in csv.DictReader(handle)}


def _option_primary_value(opt, req) -> float | None:
    if opt.outcome.status != "confirmed" or opt.outcome.value is None:
        return None
    if req.objective == "cost_per_outcome":
        if opt.outcome.value <= 0:
            return None
        return round(opt.spend_usd / opt.outcome.value, 2)
    if req.objective == "max_confirmed_outcomes":
        return float(opt.outcome.value)
    if req.objective == "net_value":
        if req.outcome_value_usd is None:
            return None
        unit_net = req.outcome_value_usd - (req.incentive_cost_usd or 0.0)
        return round(opt.outcome.value * unit_net - opt.spend_usd, 2)
    raise ValueError(req.objective)


def _option_primary_status(opt, req) -> str:
    if opt.outcome.status == "confirmed" and req.objective == "cost_per_outcome" and opt.outcome.value == 0:
        return "unavailable"
    return opt.outcome.status


def test_all_30_briefs_parse() -> None:
    loaded = briefs.load_all_briefs()
    assert len(loaded) == 30
    for cid, brief in loaded.items():
        assert brief.campaign_id == cid
        assert brief.title
        assert brief.goal
        assert brief.audience
        assert brief.primary_metric_desc
        assert brief.qualifying_outcome_desc
        assert brief.total_budget_usd > 0
        assert brief.decision_deadline_text


def test_sample_37_reproduces_decision_metrics_exactly() -> None:
    sample_reqs = db.load_requests(
        csv_path=resolve_dataset_dir() / "sample_marketing_requests.csv"
    )
    sample_outs = _load_sample_outputs()
    assert len(sample_reqs) == 37

    matched_cases = 0
    matched_entries = 0
    total_entries = 0

    for req in sample_reqs:
        snap = snapshot.build(req.case_id, request=req)
        assert snap.brief is not None
        opt_map = {(o.ad_id, o.scope_id): o for o in snap.options if o.eligible}

        expected_dm = json.loads(sample_outs[req.case_id]["decision_metrics_json"])
        expected_keys = {(e["ad_variant_id"], e["scope"]["scope_id"]) for e in expected_dm}
        assert set(opt_map.keys()) == expected_keys, f"{req.case_id} key mismatch"

        case_ok = True
        for entry in expected_dm:
            total_entries += 1
            key = (entry["ad_variant_id"], entry["scope"]["scope_id"])
            opt = opt_map[key]

            p_val = _option_primary_value(opt, req)
            p_status = _option_primary_status(opt, req)
            exp_p = entry["primary"]
            assert p_status == exp_p["status"], f"{req.case_id} {key} primary status"
            if exp_p["value"] is None:
                assert p_val is None
            else:
                assert p_val is not None
                assert abs(p_val - float(exp_p["value"])) <= 0.011, (
                    f"{req.case_id} {key} primary value {p_val} != {exp_p['value']}"
                )

            exp_s = entry["secondary"]
            assert opt.secondary.status == exp_s["status"], f"{req.case_id} {key} sec status"
            assert opt.secondary.meets_limit == exp_s["meets_limit"], f"{req.case_id} {key} meets_limit"
            if exp_s["value"] is None:
                assert opt.secondary.value_pct is None
            else:
                assert opt.secondary.value_pct is not None
                assert abs(opt.secondary.value_pct - float(exp_s["value"])) <= 0.011, (
                    f"{req.case_id} {key} sec value {opt.secondary.value_pct} != {exp_s['value']}"
                )
            matched_entries += 1
        if case_ok:
            matched_cases += 1

    assert matched_cases == 37
    assert matched_entries == total_entries == 270


def test_cutoff_moves_settled_to_pending_and_reverts_revisions() -> None:
    # 1. Moving as_of earlier from 2026-06-08 to 2026-06-05 flips settled secondary-report_05 to pending secondary-report_04
    req_base = db.load_request("case_01")
    snap_settled = snapshot.build("case_01", request=req_base.model_copy(update={"as_of": "2026-06-08"}))
    opt_settled = next(o for o in snap_settled.options if o.ad_id == "ad_12" and o.scope_id == "scope_29")
    assert opt_settled.secondary.status == "confirmed"
    assert opt_settled.secondary.value_pct == 0.0
    assert opt_settled.secondary.report_ids == ["secondary-report_05"]

    snap_earlier = snapshot.build("case_01", request=req_base.model_copy(update={"as_of": "2026-06-05"}))
    opt_earlier = next(o for o in snap_earlier.options if o.ad_id == "ad_12" and o.scope_id == "scope_29")
    assert opt_earlier.secondary.status == "pending"
    assert opt_earlier.secondary.value_pct is None
    assert opt_earlier.secondary.report_ids == ["secondary-report_04"]
    assert "delivery_04" in opt_earlier.pending_delivery_ids

    # 2. Moving as_of before ab-test_01 reported_on (2026-06-03) removes the A/B test
    snap_pre_ab = snapshot.build("case_01", request=req_base.model_copy(update={"as_of": "2026-06-02"}))
    assert snap_pre_ab.ab_tests == []

    # 3. Moving as_of earlier in case_161 reverts outcome-report_5217 (83) to outcome-report_1354 (90)
    req_161 = db.load_request("case_161")
    snap_late = snapshot.build("case_161", request=req_161.model_copy(update={"as_of": "2026-09-25"}))
    opt_late = next(o for o in snap_late.options if o.ad_id == "ad_173" and o.scope_id == "scope_208")
    assert opt_late.outcome.value == 113  # 30 + 83

    snap_mid = snapshot.build("case_161", request=req_161.model_copy(update={"as_of": "2026-09-18"}))
    opt_mid = next(o for o in snap_mid.options if o.ad_id == "ad_173" and o.scope_id == "scope_208")
    assert opt_mid.outcome.value == 120  # 30 + 90


def test_ad_limits_respect_effective_on_and_reported_on() -> None:
    # scope_1017 / ad_50 has ad-limit_428 (effective 2026-12-11, $125), ad-limit_429 (effective 2026-12-16, $0),
    # and ad-limit_430 (reported 2026-12-17, effective 2026-12-21, $125).
    # On as_of='2026-12-18', ad-limit_430 is reported_on <= as_of but effective_on > as_of, so ad-limit_429 ($0) MUST win.
    rows = db.fetch_ad_limits_for_scopes(["scope_1017"], as_of="2026-12-18")
    ad50_rows = [r for r in rows if r["ad_id"] == "ad_50"]
    assert ad50_rows[0]["limit_id"] == "ad-limit_429"
    assert ad50_rows[0]["max_spend_usd"] == 0.0
    assert ad50_rows[0]["remaining_capacity"] == 0


def test_pooled_multi_delivery_and_zero_outcomes() -> None:
    # case_107 has (ad_156, scope_160) with 2 deliveries: spend 349.44 + 233.04 = 582.48,
    # outcomes 40 + 128 = 168, sec (48+32)/(600+336) = 80/936 = 8.55% (NOT average of 8.0% and 9.52% = 8.76%)
    snap_107 = snapshot.build("case_107")
    opt = next(o for o in snap_107.options if o.ad_id == "ad_156" and o.scope_id == "scope_160")
    assert len(opt.deliveries) == 2
    assert opt.spend_usd == pytest.approx(582.48, abs=0.01)
    assert opt.outcome.value == 168
    assert opt.outcome.status == "confirmed"
    assert opt.secondary.numerator == 80
    assert opt.secondary.denominator == 936
    assert opt.secondary.value_pct == pytest.approx(8.55, abs=0.01)

    # case_55 has 0 outcomes confirmed on ad_46, scope_338
    snap_55 = snapshot.build("case_55")
    opt_55 = next(o for o in snap_55.options if o.ad_id == "ad_46" and o.scope_id == "scope_338")
    assert opt_55.outcome.status == "confirmed"
    assert opt_55.outcome.value == 0
    desc = snapshot.describe_snapshot("case_55", snapshot=snap_55)
    assert "unavailable (0 outcomes)" in desc


def test_property_cutoff_and_peer_isolation_across_all_537_cases() -> None:
    dataset_dir = resolve_dataset_dir()
    sample_reqs = db.load_requests(csv_path=dataset_dir / "sample_marketing_requests.csv")
    scored_reqs = db.load_requests(csv_path=dataset_dir / "marketing_requests.csv")
    all_reqs = sample_reqs + scored_reqs
    assert len(all_reqs) == 537

    # Index report dates directly from SQLite to verify zero leakage
    with db.open_readonly("outcome_reports.sqlite") as conn:
        outcome_dates = dict(conn.execute("SELECT report_id, reported_on FROM outcome_reports").fetchall())
    with db.open_readonly("secondary_reports.sqlite") as conn:
        sec_dates = dict(conn.execute("SELECT report_id, reported_on FROM secondary_reports").fetchall())
    with db.open_readonly("ad_limits.sqlite") as conn:
        limit_dates = {
            r[0]: (r[1], r[2])
            for r in conn.execute("SELECT limit_id, effective_on, reported_on FROM ad_limits").fetchall()
        }

    for req in all_reqs:
        snap = snapshot.build(req.case_id, request=req)
        as_of = req.as_of

        # Peer ads never appear in snapshot.options; campaign ads never appear in snapshot.peer_options
        assert all(opt.ad_source == "campaign" for opt in snap.options)
        assert all(opt.ad_source == "peer" and opt.eligible is False for opt in snap.peer_options)

        for opt in snap.options + snap.peer_options:
            for d in opt.deliveries:
                assert d.delivery_date <= as_of
                if d.outcome_report_id:
                    assert outcome_dates[d.outcome_report_id] <= as_of
                if d.secondary_report_id:
                    assert sec_dates[d.secondary_report_id] <= as_of
            for lid in opt.caps.ad_limit_ids:
                eff, rep = limit_dates[lid]
                assert eff <= as_of
                assert rep <= as_of

        for ab in snap.ab_tests:
            assert ab.reported_on <= as_of
            for arm in ab.arms:
                assert arm.reported_on <= as_of

        for vs in snap.video_segments:
            assert vs.reported_on <= as_of

    # Also verify describe_snapshot works cleanly on a sample and a scored case
    txt_01 = snapshot.describe_snapshot("case_01")
    assert "case_01" in txt_01 and "ab-test_01" in txt_01
    txt_33 = snapshot.describe_snapshot("case_33")
    assert "Peer Benchmarks" in txt_33 and "ad_91" in txt_33


def test_outcome_stage_guard_and_generic_creative_isolation() -> None:
    # 1. Stage guard: even if a funnel row shares the same event name, only stage='outcome' matches
    funnel_only = [{"report_id": "r1", "event": "ev_x", "stage": "funnel", "count": 99}]
    assert snapshot._select_outcome_report(funnel_only, "ev_x") is None

    mixed = [
        {"report_id": "r_funnel", "event": "ev_x", "stage": "funnel", "count": 99},
        {"report_id": "r_outcome", "event": "ev_x", "stage": "outcome", "count": 12},
    ]
    picked = snapshot._select_outcome_report(mixed, "ev_x")
    assert picked is not None and picked["report_id"] == "r_outcome"

    # 2. Generic creative isolation: single-change passes, multi-change / missing controls fail
    assert snapshot._infer_isolates_creative([
        {
            "changed_element": "The attachment changed from video to image.",
            "held_fixed": "Audience, placement, copy, CTA, offer, and spend held fixed.",
        }
    ]) is True
    assert snapshot._infer_isolates_creative([
        {
            "changed_element": "Changed both the visual layout and the headline.",
            "held_fixed": "Audience, placement, offer, and spend held fixed.",
        }
    ]) is False
    assert snapshot._infer_isolates_creative([
        {
            "changed_element": "Added an opening line. The CTA also changed.",
            "held_fixed": "Audience, placement, and spend held fixed.",
        }
    ]) is False
    snap_01 = snapshot.build("case_01")
    assert snap_01.ab_tests and snap_01.ab_tests[0].isolates_creative is True
    snap_32 = snapshot.build("case_32")
    assert snap_32.ab_tests and snap_32.ab_tests[0].isolates_creative is False
