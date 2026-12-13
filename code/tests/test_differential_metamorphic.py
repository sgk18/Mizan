"""Differential (vs brute-force integer-dollar solver) and Hypothesis metamorphic tests."""

from __future__ import annotations

import contextlib
import csv
import gc
import math
import random
import sqlite3
import sys
from datetime import date, timedelta
from pathlib import Path

import pytest
from hypothesis import HealthCheck, given, settings as h_settings, strategies as st

CODE_DIR = Path(__file__).resolve().parent.parent
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

from mizan.config import resolve_dataset_dir  # noqa: E402
from mizan.data import db, snapshot as snapshot_mod  # noqa: E402
from mizan.metrics import (  # noqa: E402
    compute_cost_per_outcome,
    evaluate_secondary_limit,
    option_to_decision_metric,
    resolve_outcome_value_usd,
)
from mizan.schemas import (  # noqa: E402
    Brief,
    ConstraintSpec,
    DeliveryRecord,
    OptionCaps,
    OptionStats,
    OutcomeSummary,
    Request,
    ScopeInfo,
    SecondarySummary,
    Snapshot,
)
from mizan.solver import solve  # noqa: E402


def _ref_scope_cap(
    scope_id: str,
    scope_map: dict[str, ScopeInfo],
    options: list[OptionStats],
    spec: ConstraintSpec,
) -> float | None:
    """Independent reference scope cap: min over ScopeInfo, OptionCaps, and ConstraintSpec."""
    caps: list[float] = []
    sc = scope_map.get(scope_id)
    if sc is not None and sc.max_spend_usd is not None:
        caps.append(float(sc.max_spend_usd))
    for opt in options:
        if opt.scope_id == scope_id and opt.caps.scope_max_usd is not None:
            caps.append(float(opt.caps.scope_max_usd))
    if scope_id in spec.custom_scope_caps:
        caps.append(float(spec.custom_scope_caps[scope_id]))
    return min(caps) if caps else None


def _ref_ad_cap(opt: OptionStats, spec: ConstraintSpec) -> float | None:
    """Independent reference ad cap: min over OptionCaps and ConstraintSpec (pair or bare ad_id)."""
    caps: list[float] = []
    if opt.caps.ad_max_usd is not None:
        caps.append(float(opt.caps.ad_max_usd))
    pair_key = f"{opt.ad_id}:{opt.scope_id}"
    if pair_key in spec.custom_ad_caps:
        caps.append(float(spec.custom_ad_caps[pair_key]))
    if opt.ad_id in spec.custom_ad_caps:
        caps.append(float(spec.custom_ad_caps[opt.ad_id]))
    return min(caps) if caps else None


def brute_force_solve(
    snap: Snapshot,
    spec: ConstraintSpec | None = None,
) -> tuple[float, dict[tuple[str, str], int]]:
    """Exhaustive whole-dollar grid enumeration reference solver for small instances.

    Enumerates all integer allocations x_i in Z>=0 satisfying:
      - campaign source, option eligibility, scope eligibility
      - ConstraintSpec allow/deny filters (excluded_scopes/ads, included_scopes/ads)
      - confirmed positive outcome & spend > 0
      - confirmed secondary meeting limit
      - sum x_i <= floor(budget_usd)
      - per-scope sum_{i in scope} x_i <= floor(scope_cap)
      - x_i <= floor(ad_cap), x_i <= floor(capacity_units * spend / outcomes)
      - net_value margin_per_dollar > 0
    Returns (best_objective_value, {(ad_id, scope_id): x_i}).
    """
    used_spec = spec or ConstraintSpec()
    req = snap.request
    budget_floor = max(0, math.floor(float(req.budget_usd) + 1e-9))
    if budget_floor <= 0:
        return 0.0, {}

    excluded_scopes = set(used_spec.excluded_scopes)
    excluded_ads = set(used_spec.excluded_ads)
    included_scopes = set(used_spec.included_scopes) if used_spec.included_scopes is not None else None
    included_ads = set(used_spec.included_ads) if used_spec.included_ads is not None else None

    scope_map = {sc.scope_id: sc for sc in snap.scopes}
    eligible_entries: list[tuple[OptionStats, int, float]] = []

    for opt in sorted(snap.options, key=lambda o: (o.ad_id, o.scope_id)):
        pair_key = f"{opt.ad_id}:{opt.scope_id}"
        if opt.ad_source != "campaign" or opt.eligible is not True:
            continue
        sc = scope_map.get(opt.scope_id)
        if sc is not None and sc.eligible is False:
            continue
        if opt.scope_id in excluded_scopes:
            continue
        if opt.ad_id in excluded_ads or pair_key in excluded_ads:
            continue
        if included_scopes is not None and opt.scope_id not in included_scopes:
            continue
        if included_ads is not None and opt.ad_id not in included_ads and pair_key not in included_ads:
            continue
        if opt.outcome.status != "confirmed" or opt.outcome.value is None or opt.outcome.value <= 0:
            continue
        if opt.spend_usd <= 0:
            continue
        if opt.secondary.status != "confirmed" or opt.secondary.meets_limit is not True:
            continue

        ad_cap = _ref_ad_cap(opt, used_spec)
        scope_cap = _ref_scope_cap(opt.scope_id, scope_map, snap.options, used_spec)
        cap_exact: float | None = None
        if opt.caps.capacity_units is not None:
            if opt.caps.capacity_units <= 0:
                cap_exact = 0.0
            else:
                cap_exact = float(opt.caps.capacity_units) * (
                    float(opt.spend_usd) / float(opt.outcome.value)
                )

        ub = budget_floor
        if ad_cap is not None:
            ub = min(ub, max(0, math.floor(ad_cap + 1e-9)))
        if scope_cap is not None:
            ub = min(ub, max(0, math.floor(scope_cap + 1e-9)))
        if cap_exact is not None:
            ub = min(ub, max(0, math.floor(cap_exact + 1e-9)))
        if ub <= 0:
            continue

        hist_rate = float(opt.outcome.value) / float(opt.spend_usd)
        if req.objective in ("cost_per_outcome", "max_confirmed_outcomes"):
            rate = hist_rate
        elif req.objective == "net_value":
            ov = resolve_outcome_value_usd(opt, req, used_spec)
            if ov is None:
                continue
            unit_net = float(ov) - float(req.incentive_cost_usd or 0.0)
            rate = hist_rate * unit_net - 1.0
            if rate <= 0.0:
                continue
        else:
            raise ValueError(f"Unsupported objective: {req.objective}")

        eligible_entries.append((opt, ub, rate))

    if not eligible_entries:
        return 0.0, {}

    scope_caps_floor: dict[str, int] = {}
    for opt, _, _ in eligible_entries:
        sc_cap = _ref_scope_cap(opt.scope_id, scope_map, snap.options, used_spec)
        if sc_cap is not None:
            scope_caps_floor[opt.scope_id] = max(0, math.floor(sc_cap + 1e-9))

    n = len(eligible_entries)
    best_obj = 0.0
    best_vec = [0] * n
    cur_vec = [0] * n
    scope_used: dict[str, int] = {}

    def _dfs(idx: int, rem_budget: int, cur_obj: float) -> None:
        nonlocal best_obj, best_vec
        if idx == n:
            if cur_obj > best_obj + 1e-12:
                best_obj = cur_obj
                best_vec = list(cur_vec)
            return

        opt, ub_i, rate_i = eligible_entries[idx]
        sid = opt.scope_id
        sc_rem = (
            scope_caps_floor[sid] - scope_used.get(sid, 0)
            if sid in scope_caps_floor
            else rem_budget
        )
        max_x = min(ub_i, rem_budget, sc_rem)
        for x in range(max_x + 1):
            cur_vec[idx] = x
            if x > 0:
                scope_used[sid] = scope_used.get(sid, 0) + x
            _dfs(idx + 1, rem_budget - x, cur_obj + rate_i * float(x))
            if x > 0:
                scope_used[sid] -= x
        cur_vec[idx] = 0

    _dfs(0, budget_floor, 0.0)
    allocs = {
        (eligible_entries[i][0].ad_id, eligible_entries[i][0].scope_id): best_vec[i]
        for i in range(n)
        if best_vec[i] > 0
    }
    return best_obj, allocs


def _make_random_instance(rng: random.Random, idx: int) -> Snapshot:
    objective = rng.choice(["cost_per_outcome", "max_confirmed_outcomes", "net_value"])
    budget_usd = float(rng.randint(0, 12))
    op = rng.choice(["<=", "<", ">=", ">"])
    limit_pct = float(rng.choice([5, 10, 15, 50, 80]))
    outcome_val_usd = float(rng.randint(4, 30)) if objective == "net_value" else None
    incentive_usd = float(rng.randint(0, 3)) if objective == "net_value" else None

    req = Request(
        case_id=f"diff_case_{idx}",
        campaign_id="diff_camp",
        question="Synthetic differential instance.",
        as_of="2026-06-15",
        decision_deadline="2026-06-25",
        budget_usd=budget_usd,
        objective=objective,  # type: ignore[arg-type]
        success_event="order",
        outcome_value_usd=outcome_val_usd,
        incentive_cost_usd=incentive_usd,
        secondary_metric="sec_rate",
        secondary_operator=op,  # type: ignore[arg-type]
        secondary_limit_pct=limit_pct,
    )

    n_scopes = rng.randint(1, 3)
    scopes: list[ScopeInfo] = []
    for s_i in range(n_scopes):
        sc_elig = rng.random() > 0.15
        sc_cap = float(rng.randint(1, 10)) if rng.random() > 0.4 else None
        scopes.append(
            ScopeInfo(
                scope_id=f"sc_{s_i}",
                case_id=req.case_id,
                country="US",
                audience="All",
                platform="Meta",
                channel="Feed",
                eligible=sc_elig,
                max_spend_usd=sc_cap,
            )
        )

    n_opts = rng.randint(1, 5)
    options: list[OptionStats] = []
    used_pairs: set[tuple[str, str]] = set()
    for o_i in range(n_opts):
        sid = f"sc_{rng.randrange(n_scopes)}"
        aid = f"ad_{o_i}"
        if (aid, sid) in used_pairs:
            continue
        used_pairs.add((aid, sid))

        ad_source = "peer" if rng.random() < 0.1 else "campaign"
        eligible = False if ad_source == "peer" else (rng.random() > 0.15)
        spend = float(rng.randint(5, 40))

        out_status = rng.choices(
            ["confirmed", "pending", "unavailable", "partial_window"],
            weights=[0.7, 0.15, 0.08, 0.07],
        )[0]
        if out_status == "confirmed":
            # Include zero-outcome instances ~15% of the time
            out_val: int | None = 0 if rng.random() < 0.15 else rng.randint(1, 20)
        else:
            out_val = None if out_status in ("pending", "unavailable") else rng.randint(1, 10)

        sec_status = rng.choices(
            ["confirmed", "pending", "unavailable", "partial_window"],
            weights=[0.75, 0.12, 0.07, 0.06],
        )[0]
        if sec_status == "confirmed":
            sec_den: int | None = rng.randint(5, 40)
            sec_num: int | None = rng.randint(0, sec_den)
        else:
            sec_den = rng.randint(5, 40) if rng.random() > 0.3 else None
            sec_num = None
        sec_val_pct, sec_meets = evaluate_secondary_limit(
            sec_num, sec_den, op, limit_pct, sec_status
        )

        ad_cap = float(rng.randint(1, 10)) if rng.random() > 0.5 else None
        cap_units = rng.randint(0, 12) if rng.random() > 0.7 else None
        opt_scope_cap = float(rng.randint(2, 12)) if rng.random() > 0.8 else None

        options.append(
            OptionStats(
                ad_id=aid,
                scope_id=sid,
                ad_source=ad_source,  # type: ignore[arg-type]
                brand="SyntheticBrand",
                eligible=eligible,
                spend_usd=spend,
                impressions=1000,
                clicks=50,
                outcome=OutcomeSummary(value=out_val, status=out_status),  # type: ignore[arg-type]
                secondary=SecondarySummary(
                    metric="sec_rate",
                    numerator=sec_num,
                    denominator=sec_den,
                    value_pct=sec_val_pct,
                    status=sec_status,  # type: ignore[arg-type]
                    operator=op,  # type: ignore[arg-type]
                    limit_pct=limit_pct,
                    meets_limit=sec_meets,
                ),
                caps=OptionCaps(
                    scope_max_usd=opt_scope_cap,
                    ad_max_usd=ad_cap,
                    capacity_units=cap_units,
                ),
                source_ids=[sid, aid],
            )
        )

    return Snapshot(request=req, scopes=scopes, options=options)


def test_differential_500_instances_against_brute_force() -> None:
    """Compare mizan.solver.solve against brute-force grid enumeration on 500 small instances."""
    rng = random.Random(20261213)
    disagreements: list[str] = []
    objectives_seen: set[str] = set()
    saw_zero_outcome = False
    saw_pending_or_fail = False
    saw_shared_scope_cap = False
    saw_ad_cap = False

    for idx in range(500):
        snap = _make_random_instance(rng, idx)
        objectives_seen.add(snap.request.objective)
        if any(o.outcome.value == 0 for o in snap.options):
            saw_zero_outcome = True
        if any(
            o.outcome.status != "confirmed"
            or o.secondary.status != "confirmed"
            or o.secondary.meets_limit is False
            for o in snap.options
        ):
            saw_pending_or_fail = True
        if len({o.scope_id for o in snap.options}) < len(snap.options):
            saw_shared_scope_cap = True
        if any(o.caps.ad_max_usd is not None for o in snap.options):
            saw_ad_cap = True

        brute_obj, _ = brute_force_solve(snap)
        res = solve(snap)

        # Verify solver feasibility independently
        opt_map = {(o.ad_id, o.scope_id): o for o in snap.options}
        scope_map = {s.scope_id: s for s in snap.scopes}
        total_alloc = 0.0
        scope_totals: dict[str, float] = {}
        solver_raw_obj = 0.0

        for line in res.allocations:
            amt = float(line.allocation_usd)
            assert abs(amt - round(amt)) < 1e-9, f"Non-integer allocation {amt}"
            total_alloc += amt
            key = (line.ad_variant_id, line.scope.scope_id)
            opt = opt_map[key]
            sc = scope_map.get(opt.scope_id)
            assert opt.ad_source == "campaign" and opt.eligible is True
            assert sc is None or sc.eligible is not False
            assert opt.outcome.status == "confirmed" and opt.outcome.value and opt.outcome.value > 0
            assert opt.secondary.status == "confirmed" and opt.secondary.meets_limit is True
            if opt.caps.ad_max_usd is not None:
                assert amt <= opt.caps.ad_max_usd + 1e-9
            if opt.caps.capacity_units is not None:
                assert amt <= opt.caps.capacity_units * (opt.spend_usd / opt.outcome.value) + 1e-9
            scope_totals[opt.scope_id] = scope_totals.get(opt.scope_id, 0.0) + amt

            rate = opt.outcome.value / opt.spend_usd
            if snap.request.objective == "net_value":
                ov = resolve_outcome_value_usd(opt, snap.request)
                assert ov is not None
                rate = rate * (ov - float(snap.request.incentive_cost_usd or 0.0)) - 1.0
            solver_raw_obj += rate * amt

        assert total_alloc <= snap.request.budget_usd + 1e-9
        assert abs((snap.request.budget_usd - total_alloc) - res.unallocated_budget_usd) <= 0.01
        for sid, stot in scope_totals.items():
            sc_cap = _ref_scope_cap(sid, scope_map, snap.options, ConstraintSpec())
            if sc_cap is not None:
                assert stot <= sc_cap + 1e-9

        if abs(solver_raw_obj - brute_obj) > 1e-6 or abs((res.objective_value or 0.0) - round(brute_obj, 4)) > 1e-4:
            disagreements.append(
                f"idx={idx} obj={snap.request.objective}: solver_raw={solver_raw_obj:.6f}, "
                f"solver_rounded={res.objective_value}, brute={brute_obj:.6f}"
            )

    assert objectives_seen == {"cost_per_outcome", "max_confirmed_outcomes", "net_value"}
    assert saw_zero_outcome and saw_pending_or_fail and saw_shared_scope_cap and saw_ad_cap
    assert len(disagreements) == 0, f"{len(disagreements)}/500 disagreements: {disagreements[:5]}"


# ---------------------------------------------------------------------------
# Metamorphic Property Tests (Hypothesis)
# ---------------------------------------------------------------------------


def _sample_requests() -> list[Request]:
    ds = resolve_dataset_dir()
    return db.load_requests(csv_path=ds / "sample_marketing_requests.csv", dataset_dir=ds)


_SAMPLE_REQS = _sample_requests()


@h_settings(max_examples=30, deadline=None)
@given(
    case_idx=st.integers(min_value=0, max_value=len(_SAMPLE_REQS) - 1),
    days_earlier=st.integers(min_value=1, max_value=30),
)
def test_metamorphic_a_as_of_earlier_never_adds_records(case_idx: int, days_earlier: int) -> None:
    """Property (a): Moving as_of earlier never adds delivery, AB test, or video segment records."""
    req = _SAMPLE_REQS[case_idx]
    earlier_dt = date.fromisoformat(req.as_of) - timedelta(days=days_earlier)
    earlier_iso = earlier_dt.isoformat()

    snap_later = snapshot_mod.build(req.case_id, request=req)
    snap_earlier = snapshot_mod.build(
        req.case_id,
        request=req.model_copy(update={"as_of": earlier_iso}),
    )

    later_delivs = {
        d.delivery_id for opt in (snap_later.options + snap_later.peer_options) for d in opt.deliveries
    }
    earlier_delivs = {
        d.delivery_id for opt in (snap_earlier.options + snap_earlier.peer_options) for d in opt.deliveries
    }
    assert earlier_delivs <= later_delivs

    later_ab = {ab.comparison_id for ab in snap_later.ab_tests}
    earlier_ab = {ab.comparison_id for ab in snap_earlier.ab_tests}
    assert earlier_ab <= later_ab

    later_vs = {vs.segment_report_id for vs in snap_later.video_segments}
    earlier_vs = {vs.segment_report_id for vs in snap_earlier.video_segments}
    assert earlier_vs <= later_vs

    for opt in snap_earlier.options + snap_earlier.peer_options:
        for d in opt.deliveries:
            assert d.delivery_date <= earlier_iso


def test_metamorphic_a_as_of_earlier_can_flip_settled_to_pending() -> None:
    """Property (a): Moving as_of earlier flips settled reports back to pending on real & synthetic data."""
    ds = resolve_dataset_dir()
    # Dynamically locate a real case/delivery in dataset/ that transitions pending -> confirmed
    with db.open_readonly("secondary_reports.sqlite", dataset_dir=ds) as conn:
        pair = conn.execute(
            """
            SELECT s1.delivery_id, s1.metric, s1.reported_on AS early_date, s1.settles_on,
                   s2.reported_on AS late_date
            FROM secondary_reports s1
            JOIN secondary_reports s2
              ON s1.delivery_id = s2.delivery_id AND s1.metric = s2.metric
            WHERE s1.numerator IS NULL
              AND s1.settles_on >= s1.reported_on
              AND s2.numerator IS NOT NULL
              AND s1.reported_on < s2.reported_on
            ORDER BY s1.delivery_id
            LIMIT 1
            """
        ).fetchone()
    assert pair is not None, "Expected at least one pending->confirmed transition in secondary_reports.sqlite"
    delivery_id = pair["delivery_id"]
    early_date = pair["early_date"]
    late_date = pair["late_date"]
    sec_metric = pair["metric"]

    with db.open_readonly("delivery_report.sqlite", dataset_dir=ds) as conn:
        drow = conn.execute(
            "SELECT scope_id, ad_id FROM delivery_report WHERE delivery_id = ?",
            (delivery_id,),
        ).fetchone()
    assert drow is not None
    with db.open_readonly("case_scopes.sqlite", dataset_dir=ds) as conn:
        crow = conn.execute(
            "SELECT case_id FROM case_scopes WHERE scope_id = ? LIMIT 1",
            (drow["scope_id"],),
        ).fetchone()
    assert crow is not None

    req_base = db.load_request(crow["case_id"], dataset_dir=ds)
    req_late = req_base.model_copy(update={"as_of": late_date, "secondary_metric": sec_metric})
    req_early = req_base.model_copy(update={"as_of": early_date, "secondary_metric": sec_metric})

    snap_late = snapshot_mod.build(req_base.case_id, request=req_late, dataset_dir=ds)
    snap_early = snapshot_mod.build(req_base.case_id, request=req_early, dataset_dir=ds)

    opt_late = next(
        o for o in snap_late.options if o.ad_id == drow["ad_id"] and o.scope_id == drow["scope_id"]
    )
    opt_early = next(
        o for o in snap_early.options if o.ad_id == drow["ad_id"] and o.scope_id == drow["scope_id"]
    )
    assert opt_late.secondary.status == "confirmed"
    assert opt_early.secondary.status == "pending"


@st.composite
def _snapshot_strategy(
    draw: st.DrawFn,
    *,
    objective: str | None = None,
    integer_only_caps: bool = False,
) -> Snapshot:
    obj = objective or draw(st.sampled_from(["cost_per_outcome", "max_confirmed_outcomes", "net_value"]))
    budget_int = draw(st.integers(min_value=1, max_value=40))
    op = draw(st.sampled_from(["<=", "<", ">=", ">"]))
    limit_pct = float(draw(st.sampled_from([5, 10, 20, 50, 80])))
    ov_usd = float(draw(st.integers(min_value=5, max_value=30))) if obj == "net_value" else None
    inc_usd = float(draw(st.integers(min_value=0, max_value=3))) if obj == "net_value" else None

    req = Request(
        case_id="hyp_case",
        campaign_id="hyp_camp",
        question="Hypothesis snapshot test.",
        as_of="2026-06-15",
        decision_deadline="2026-06-25",
        budget_usd=float(budget_int),
        objective=obj,  # type: ignore[arg-type]
        success_event="order",
        outcome_value_usd=ov_usd,
        incentive_cost_usd=inc_usd,
        secondary_metric="sec_rate",
        secondary_operator=op,  # type: ignore[arg-type]
        secondary_limit_pct=limit_pct,
    )

    n_scopes = draw(st.integers(min_value=1, max_value=3))
    scopes = [
        ScopeInfo(
            scope_id=f"hs_{i}",
            case_id="hyp_case",
            country="US",
            audience="All",
            platform="Meta",
            channel="Feed",
            eligible=True,
            max_spend_usd=float(draw(st.integers(min_value=1, max_value=35)))
            if draw(st.booleans())
            else None,
        )
        for i in range(n_scopes)
    ]

    n_opts = draw(st.integers(min_value=1, max_value=4))
    options: list[OptionStats] = []
    for i in range(n_opts):
        sid = scopes[draw(st.integers(min_value=0, max_value=n_scopes - 1))].scope_id
        if integer_only_caps:
            # Make spend an exact integer multiple of outcome so capacity_cap_exact is integer
            out_val = draw(st.integers(min_value=1, max_value=10))
            cpo_int = draw(st.integers(min_value=1, max_value=10))
            spend = float(out_val * cpo_int)
            cap_units = draw(st.integers(min_value=1, max_value=8)) if draw(st.booleans()) else None
        else:
            out_val = draw(st.integers(min_value=1, max_value=25))
            spend = float(draw(st.integers(min_value=5, max_value=50)))
            cap_units = draw(st.integers(min_value=1, max_value=15)) if draw(st.booleans()) else None

        den = draw(st.integers(min_value=5, max_value=30))
        num = draw(st.integers(min_value=0, max_value=den))
        sec_val_pct, sec_meets = evaluate_secondary_limit(num, den, op, limit_pct, "confirmed")
        ad_cap = float(draw(st.integers(min_value=1, max_value=30))) if draw(st.booleans()) else None

        options.append(
            OptionStats(
                ad_id=f"ha_{i}",
                scope_id=sid,
                ad_source="campaign",
                brand="HypBrand",
                eligible=True,
                spend_usd=spend,
                impressions=1000,
                clicks=50,
                outcome=OutcomeSummary(value=out_val, status="confirmed"),
                secondary=SecondarySummary(
                    metric="sec_rate",
                    numerator=num,
                    denominator=den,
                    value_pct=sec_val_pct,
                    status="confirmed",
                    operator=op,  # type: ignore[arg-type]
                    limit_pct=limit_pct,
                    meets_limit=sec_meets,
                ),
                caps=OptionCaps(ad_max_usd=ad_cap, capacity_units=cap_units),
                source_ids=[sid, f"ha_{i}"],
            )
        )
    return Snapshot(request=req, scopes=scopes, options=options)


@h_settings(max_examples=50, deadline=None, suppress_health_check=[HealthCheck.too_slow])
@given(snap=_snapshot_strategy(), data=st.data())
def test_metamorphic_b_permuting_options_and_scopes_changes_nothing(
    snap: Snapshot, data: st.DataObject
) -> None:
    """Property (b): Permuting snapshot.options and snapshot.scopes order changes nothing in solve()."""
    perm_options = data.draw(st.permutations(snap.options))
    perm_scopes = data.draw(st.permutations(snap.scopes))
    snap_perm = snap.model_copy(update={"options": list(perm_options), "scopes": list(perm_scopes)})

    res1 = solve(snap)
    res2 = solve(snap_perm)

    assert res1.allocations == res2.allocations
    assert res1.details == res2.details
    assert res1.unallocated_budget_usd == res2.unallocated_budget_usd
    assert res1.objective_value == res2.objective_value
    assert res1.sensitivity_notes == res2.sensitivity_notes


@h_settings(max_examples=50, deadline=None, suppress_health_check=[HealthCheck.too_slow])
@given(snap=_snapshot_strategy())
def test_metamorphic_c_adding_ineligible_scope_or_peer_ad_changes_nothing(snap: Snapshot) -> None:
    """Property (c): Adding an ineligible scope/option or peer ad changes nothing in solve()."""
    inelig_scope = ScopeInfo(
        scope_id="hs_ineligible",
        case_id=snap.request.case_id,
        country="US",
        audience="Excluded",
        platform="Meta",
        channel="Feed",
        eligible=False,
        max_spend_usd=100.0,
    )
    inelig_opt = OptionStats(
        ad_id="ha_inelig",
        scope_id="hs_ineligible",
        ad_source="campaign",
        brand="HypBrand",
        eligible=True,  # even if option says eligible=True, scope.eligible=False blocks it
        spend_usd=10.0,
        impressions=1000,
        clicks=100,
        outcome=OutcomeSummary(value=999, status="confirmed"),
        secondary=SecondarySummary(
            metric="sec_rate",
            numerator=0,
            denominator=100,
            value_pct=0.0,
            status="confirmed",
            operator=snap.request.secondary_operator,
            limit_pct=snap.request.secondary_limit_pct,
            meets_limit=True,
        ),
        caps=OptionCaps(),
        source_ids=["hs_ineligible", "ha_inelig"],
    )
    peer_opt = OptionStats(
        ad_id="ha_peer",
        scope_id="hs_peer",
        ad_source="peer",
        brand="OtherBrand",
        eligible=False,
        spend_usd=5.0,
        impressions=1000,
        clicks=100,
        outcome=OutcomeSummary(value=999, status="confirmed"),
        secondary=SecondarySummary(
            metric="sec_rate",
            numerator=0,
            denominator=100,
            value_pct=0.0,
            status="confirmed",
            operator=snap.request.secondary_operator,
            limit_pct=snap.request.secondary_limit_pct,
            meets_limit=True,
        ),
        caps=OptionCaps(),
        source_ids=["hs_peer", "ha_peer"],
    )

    snap_aug = snap.model_copy(
        update={
            "scopes": [*snap.scopes, inelig_scope],
            "options": [*snap.options, inelig_opt],
            "peer_options": [*snap.peer_options, peer_opt],
        }
    )

    res1 = solve(snap)
    res2 = solve(snap_aug)
    assert res1.allocations == res2.allocations
    assert res1.unallocated_budget_usd == res2.unallocated_budget_usd
    assert res1.objective_value == res2.objective_value
    assert res1.sensitivity_notes == res2.sensitivity_notes


@h_settings(max_examples=50, deadline=None, suppress_health_check=[HealthCheck.too_slow])
@given(
    snap=_snapshot_strategy(objective="max_confirmed_outcomes"),
    delta=st.integers(min_value=0, max_value=30),
)
def test_metamorphic_d_raising_budget_never_lowers_outcomes(snap: Snapshot, delta: int) -> None:
    """Property (d): Under max_confirmed_outcomes, raising budget_usd never lowers expected outcomes."""
    res1 = solve(snap)
    snap2 = snap.model_copy(
        update={
            "request": snap.request.model_copy(
                update={"budget_usd": snap.request.budget_usd + float(delta)}
            )
        }
    )
    res2 = solve(snap2)

    opt_map = {(o.ad_id, o.scope_id): o for o in snap.options}
    out1 = sum(
        a.allocation_usd * (opt_map[(a.ad_variant_id, a.scope.scope_id)].outcome.value or 0)
        / opt_map[(a.ad_variant_id, a.scope.scope_id)].spend_usd
        for a in res1.allocations
    )
    out2 = sum(
        a.allocation_usd * (opt_map[(a.ad_variant_id, a.scope.scope_id)].outcome.value or 0)
        / opt_map[(a.ad_variant_id, a.scope.scope_id)].spend_usd
        for a in res2.allocations
    )
    assert out2 >= out1 - 1e-9
    assert (res2.objective_value or 0.0) >= (res1.objective_value or 0.0) - 1e-4


@h_settings(max_examples=50, deadline=None, suppress_health_check=[HealthCheck.too_slow])
@given(
    snap=_snapshot_strategy(integer_only_caps=True),
    k=st.integers(min_value=1, max_value=8),
)
def test_metamorphic_e_integer_scaling_scales_allocations_by_k(snap: Snapshot, k: int) -> None:
    """Property (e): Scaling spend, outcomes, capacity_units, caps, and budget by integer k>=1 scales allocations by k.

    Note: Keeping outcome.value proportional to spend_usd preserves per-dollar primary_rate
    (including net_value profitability margin), and using exact integer capacity dollar caps
    ensures floor(k * cap) == k * floor(cap) with zero rounding skew.
    """
    res_base = solve(snap)

    scaled_scopes = [
        sc.model_copy(
            update={
                "max_spend_usd": sc.max_spend_usd * k if sc.max_spend_usd is not None else None
            }
        )
        for sc in snap.scopes
    ]
    scaled_options = [
        opt.model_copy(
            update={
                "spend_usd": opt.spend_usd * k,
                "outcome": opt.outcome.model_copy(
                    update={"value": opt.outcome.value * k if opt.outcome.value is not None else None}
                ),
                "caps": opt.caps.model_copy(
                    update={
                        "scope_max_usd": (
                            opt.caps.scope_max_usd * k if opt.caps.scope_max_usd is not None else None
                        ),
                        "ad_max_usd": (
                            opt.caps.ad_max_usd * k if opt.caps.ad_max_usd is not None else None
                        ),
                        "capacity_units": (
                            opt.caps.capacity_units * k
                            if opt.caps.capacity_units is not None
                            else None
                        ),
                    }
                ),
            }
        )
        for opt in snap.options
    ]
    snap_scaled = snap.model_copy(
        update={
            "request": snap.request.model_copy(update={"budget_usd": snap.request.budget_usd * k}),
            "scopes": scaled_scopes,
            "options": scaled_options,
        }
    )

    res_scaled = solve(snap_scaled)
    base_map = {(a.ad_variant_id, a.scope.scope_id): int(round(a.allocation_usd)) for a in res_base.allocations}
    scaled_map = {
        (a.ad_variant_id, a.scope.scope_id): int(round(a.allocation_usd))
        for a in res_scaled.allocations
    }
    expected_map = {pair: amt * k for pair, amt in base_map.items()}
    assert scaled_map == expected_map
    assert res_scaled.unallocated_budget_usd == round(res_base.unallocated_budget_usd * k, 2)


@h_settings(max_examples=50, deadline=None, suppress_health_check=[HealthCheck.too_slow])
@given(
    spend1=st.integers(min_value=1, max_value=500),
    spend2=st.integers(min_value=1, max_value=500),
    out1=st.integers(min_value=0, max_value=100),
    out2=st.integers(min_value=1, max_value=100),
    den1=st.integers(min_value=1, max_value=200),
    den2=st.integers(min_value=1, max_value=200),
    frac1=st.floats(min_value=0.0, max_value=1.0),
    frac2=st.floats(min_value=0.0, max_value=1.0),
    op=st.sampled_from(["<=", "<", ">=", ">"]),
    limit_pct=st.floats(min_value=0.0, max_value=100.0, allow_nan=False, allow_infinity=False),
)
def test_metamorphic_f_splitting_delivery_preserves_pooled_metrics(
    spend1: int,
    spend2: int,
    out1: int,
    out2: int,
    den1: int,
    den2: int,
    frac1: float,
    frac2: float,
    op: str,
    limit_pct: float,
) -> None:
    """Property (f): Splitting a delivery into two deliveries pooled by snapshot gives exact same rates & CPO."""
    num1 = min(den1, max(0, int(round(frac1 * den1))))
    num2 = min(den2, max(0, int(round(frac2 * den2))))

    req = Request(
        case_id="split_case",
        campaign_id="split_camp",
        question="Split test",
        as_of="2026-06-15",
        decision_deadline="2026-06-25",
        budget_usd=100.0,
        objective="cost_per_outcome",
        success_event="order",
        secondary_metric="return_rate",
        secondary_operator=op,  # type: ignore[arg-type]
        secondary_limit_pct=round(limit_pct, 2),
    )

    d_whole = DeliveryRecord(
        delivery_id="d_whole",
        scope_id="s_1",
        ad_id="a_1",
        delivery_date="2026-06-01",
        impressions=1000,
        clicks=50,
        spend_usd=float(spend1 + spend2),
        outcome_count=out1 + out2,
        outcome_status="confirmed",
        outcome_report_id="or_1",
        secondary_numerator=num1 + num2,
        secondary_denominator=den1 + den2,
        secondary_window_days=7,
        secondary_status="confirmed",
        secondary_report_id="sr_1",
    )
    d_part1 = DeliveryRecord(
        delivery_id="d_p1",
        scope_id="s_1",
        ad_id="a_1",
        delivery_date="2026-06-01",
        impressions=500,
        clicks=25,
        spend_usd=float(spend1),
        outcome_count=out1,
        outcome_status="confirmed",
        outcome_report_id="or_1a",
        secondary_numerator=num1,
        secondary_denominator=den1,
        secondary_window_days=7,
        secondary_status="confirmed",
        secondary_report_id="sr_1a",
    )
    d_part2 = DeliveryRecord(
        delivery_id="d_p2",
        scope_id="s_1",
        ad_id="a_1",
        delivery_date="2026-06-02",
        impressions=500,
        clicks=25,
        spend_usd=float(spend2),
        outcome_count=out2,
        outcome_status="confirmed",
        outcome_report_id="or_1b",
        secondary_numerator=num2,
        secondary_denominator=den2,
        secondary_window_days=7,
        secondary_status="confirmed",
        secondary_report_id="sr_1b",
    )

    out_whole = snapshot_mod._pool_outcome_summary([d_whole], [None])
    sec_whole = snapshot_mod._pool_secondary_summary([d_whole], [req.secondary_metric], req)
    out_split = snapshot_mod._pool_outcome_summary([d_part1, d_part2], [None, None])
    sec_split = snapshot_mod._pool_secondary_summary(
        [d_part1, d_part2], [req.secondary_metric, req.secondary_metric], req
    )

    assert out_whole.status == out_split.status == "confirmed"
    assert out_whole.value == out_split.value == (out1 + out2)
    assert compute_cost_per_outcome(d_whole.spend_usd, out_whole.value) == compute_cost_per_outcome(
        d_part1.spend_usd + d_part2.spend_usd, out_split.value
    )
    assert sec_whole.status == sec_split.status == "confirmed"
    assert sec_whole.numerator == sec_split.numerator == (num1 + num2)
    assert sec_whole.denominator == sec_split.denominator == (den1 + den2)
    assert sec_whole.value_pct == sec_split.value_pct
    assert sec_whole.meets_limit == sec_split.meets_limit


def test_metamorphic_f_sqlite_end_to_end_delivery_split(tmp_path: Path) -> None:
    """Property (f) end-to-end via SQLite snapshot.build: splitting one delivery into two preserves OptionStats."""
    with contextlib.ExitStack():
        root = tmp_path
        ds_whole = root / "whole"
        ds_split = root / "split"
        for ds in (ds_whole, ds_split):
            (ds / "campaign_briefs").mkdir(parents=True)
            (ds / "campaign_briefs" / "camp_x.md").write_text(
                "# SyntheticBrand · Camp X\n\n"
                "- **Campaign ID** `camp_x`\n\n"
                "## What the campaign is about\n\n"
                "Lower CPO for US shoppers.\n\n"
                "## Success criteria\n\n"
                "- **Primary metric** Cost per order.\n"
                "- **Qualifying outcome** Confirmed order.\n\n"
                "## Budget\n\n"
                "- **Total budget** USD 100.\n"
                "- **Decision deadline** 2026-06-20.\n",
                encoding="utf-8",
            )
            with (ds / "marketing_requests.csv").open("w", encoding="utf-8", newline="") as f:
                w = csv.writer(f)
                w.writerow([
                    "case_id", "campaign_id", "question", "as_of", "decision_deadline",
                    "budget_usd", "objective", "success_event", "outcome_value_usd",
                    "incentive_cost_usd", "secondary_metric", "secondary_operator", "secondary_limit_pct",
                ])
                w.writerow([
                    "c_split", "camp_x", "Split test.", "2026-06-15", "2026-06-20",
                    "100", "cost_per_outcome", "order", "", "", "return_rate", "<=", "10",
                ])

            with contextlib.closing(sqlite3.connect(ds / "case_scopes.sqlite")) as c:
                with c:
                    c.execute(
                        "CREATE TABLE case_scopes (scope_id TEXT, case_id TEXT, country TEXT, region TEXT, "
                        "audience TEXT, platform TEXT, channel TEXT, device TEXT, os TEXT, language TEXT, "
                        "age_band TEXT, eligible INTEGER, max_spend_usd REAL)"
                    )
                    c.execute(
                        "INSERT INTO case_scopes VALUES ('sc_x','c_split','US',NULL,'All','Meta','Feed',NULL,NULL,'en',NULL,1,NULL)"
                    )
            with contextlib.closing(sqlite3.connect(ds / "ads.sqlite")) as c:
                with c:
                    c.execute(
                        "CREATE TABLE ads (ad_id TEXT, campaign_id TEXT, ad_copy TEXT, cta TEXT, "
                        "media_path TEXT, ad_source TEXT, brand TEXT)"
                    )
                    c.execute(
                        "INSERT INTO ads VALUES ('ad_x','camp_x','Buy now','Shop',NULL,'campaign','SyntheticBrand')"
                    )
            with contextlib.closing(sqlite3.connect(ds / "ad_limits.sqlite")) as c:
                with c:
                    c.execute(
                        "CREATE TABLE ad_limits (limit_id TEXT, scope_id TEXT, ad_id TEXT, max_spend_usd REAL, "
                        "remaining_capacity INTEGER, effective_on TEXT, reported_on TEXT, reason TEXT)"
                    )
            with contextlib.closing(sqlite3.connect(ds / "ab_tests.sqlite")) as c:
                with c:
                    c.execute(
                        "CREATE TABLE ab_tests (comparison_id TEXT, arm_id TEXT, delivery_id TEXT, ad_id TEXT, "
                        "scope_id TEXT, assignment_method TEXT, changed_element TEXT, held_fixed TEXT, reported_on TEXT)"
                    )
            with contextlib.closing(sqlite3.connect(ds / "video_segment_metrics.sqlite")) as c:
                with c:
                    c.execute(
                        "CREATE TABLE video_segment_metrics (segment_report_id TEXT, delivery_id TEXT, ad_id TEXT, "
                        "scope_id TEXT, segment_start_ms INTEGER, segment_end_ms INTEGER, playbacks_at_start INTEGER, "
                        "playbacks_at_end INTEGER, cta_clicks INTEGER, reported_on TEXT)"
                    )

        # Populate whole DB (1 delivery: spend 100, outcomes 20, sec 4/50 = 8.00%)
        with contextlib.closing(sqlite3.connect(ds_whole / "delivery_report.sqlite")) as c:
            with c:
                c.execute(
                    "CREATE TABLE delivery_report (delivery_id TEXT, scope_id TEXT, ad_id TEXT, delivery_date TEXT, "
                    "impressions INTEGER, clicks INTEGER, interactions INTEGER, video_starts INTEGER, spend_usd REAL)"
                )
                c.execute("INSERT INTO delivery_report VALUES ('d_1','sc_x','ad_x','2026-06-01',1000,50,NULL,NULL,100.0)")
        with contextlib.closing(sqlite3.connect(ds_whole / "outcome_reports.sqlite")) as c:
            with c:
                c.execute(
                    "CREATE TABLE outcome_reports (report_id TEXT, delivery_id TEXT, event TEXT, stage TEXT, "
                    "count INTEGER, reported_on TEXT, settles_on TEXT, measurement_definition TEXT)"
                )
                c.execute(
                    "INSERT INTO outcome_reports VALUES ('or_1','d_1','order','outcome',20,'2026-06-10','2026-06-10','confirmed')"
                )
        with contextlib.closing(sqlite3.connect(ds_whole / "secondary_reports.sqlite")) as c:
            with c:
                c.execute(
                    "CREATE TABLE secondary_reports (report_id TEXT, delivery_id TEXT, metric TEXT, numerator INTEGER, "
                    "denominator INTEGER, window_days INTEGER, reported_on TEXT, settles_on TEXT)"
                )
                c.execute(
                    "INSERT INTO secondary_reports VALUES ('sr_1','d_1','return_rate',4,50,7,'2026-06-10','2026-06-10')"
                )

        # Populate split DB (2 deliveries: 40 + 60, outcomes 5 + 15, sec 1/20 + 3/30 = 4/50 = 8.00%)
        with contextlib.closing(sqlite3.connect(ds_split / "delivery_report.sqlite")) as c:
            with c:
                c.execute(
                    "CREATE TABLE delivery_report (delivery_id TEXT, scope_id TEXT, ad_id TEXT, delivery_date TEXT, "
                    "impressions INTEGER, clicks INTEGER, interactions INTEGER, video_starts INTEGER, spend_usd REAL)"
                )
                c.execute("INSERT INTO delivery_report VALUES ('d_1a','sc_x','ad_x','2026-06-01',400,20,NULL,NULL,40.0)")
                c.execute("INSERT INTO delivery_report VALUES ('d_1b','sc_x','ad_x','2026-06-02',600,30,NULL,NULL,60.0)")
        with contextlib.closing(sqlite3.connect(ds_split / "outcome_reports.sqlite")) as c:
            with c:
                c.execute(
                    "CREATE TABLE outcome_reports (report_id TEXT, delivery_id TEXT, event TEXT, stage TEXT, "
                    "count INTEGER, reported_on TEXT, settles_on TEXT, measurement_definition TEXT)"
                )
                c.execute(
                    "INSERT INTO outcome_reports VALUES ('or_1a','d_1a','order','outcome',5,'2026-06-10','2026-06-10','confirmed')"
                )
                c.execute(
                    "INSERT INTO outcome_reports VALUES ('or_1b','d_1b','order','outcome',15,'2026-06-10','2026-06-10','confirmed')"
                )
        with contextlib.closing(sqlite3.connect(ds_split / "secondary_reports.sqlite")) as c:
            with c:
                c.execute(
                    "CREATE TABLE secondary_reports (report_id TEXT, delivery_id TEXT, metric TEXT, numerator INTEGER, "
                    "denominator INTEGER, window_days INTEGER, reported_on TEXT, settles_on TEXT)"
                )
                c.execute(
                    "INSERT INTO secondary_reports VALUES ('sr_1a','d_1a','return_rate',1,20,7,'2026-06-10','2026-06-10')"
                )
                c.execute(
                    "INSERT INTO secondary_reports VALUES ('sr_1b','d_1b','return_rate',3,30,7,'2026-06-10','2026-06-10')"
                )

        snap_w = snapshot_mod.build("c_split", dataset_dir=ds_whole)
        snap_s = snapshot_mod.build("c_split", dataset_dir=ds_split)

        dm_w = option_to_decision_metric(snap_w.options[0], snap_w.request)
        dm_s = option_to_decision_metric(snap_s.options[0], snap_s.request)
        assert dm_w.primary == dm_s.primary
        assert dm_w.secondary == dm_s.secondary
        assert solve(snap_w).allocations == solve(snap_s).allocations
        gc.collect()
