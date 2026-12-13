"""Reasoning layer checks for Mizan evaluator.

Verifies:
1. Recomputes every decision_metrics entry against snapshot + mizan.metrics within 0.02.
2. Creative recommendations & claims ground timestamps/copy/on-screen text when observations exist.
3. Analyzed A/B comparisons match snapshot.ab_tests (arms, held_fixed) and do not grant
   unisolated single-element creative credit when isolates_creative=False.
4. Proposed test arithmetic (estimated_cost_usd, available_for_test_usd, fits_budget, fits_deadline,
   and power/sample-size design when applicable) via mizan.analysis.test_design.
5. Counterfactual rationale numbers ("What would change this plan:") match Counterfactual objects.
6. Rationale consistency with allocations and unallocated_budget_usd.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any, Optional

from mizan import metrics, validators
from mizan.analysis.counterfactual import (
    analyze_counterfactuals,
    validate_counterfactual_rationale,
)
from mizan.analysis.test_design import (
    design_proposed_test,
    validate_test_design_arithmetic,
)
from mizan.schemas import (
    ConstraintSpec,
    OptionStats,
    Plan,
    Snapshot,
    SolverResult,
    Trace,
)

from evaluation.common import LayerResult, combine_layer_status

REASONING_METRIC_TOLERANCE = 0.02
BUDGET_TOLERANCE_USD = validators.BUDGET_TOLERANCE_USD

_MMSS_RE = re.compile(r"\b(\d{1,2}):(\d{2})(?:\.(\d{1,3}))?\b")
_MS_RE = re.compile(r"\b(\d+(?:\.\d+)?)\s*ms\b", re.IGNORECASE)
_SEC_RE = re.compile(r"\b(\d+(?:\.\d+)?)\s*(?:s|sec|secs|second|seconds)\b", re.IGNORECASE)
_QUOTED_RE = re.compile(r'[“"]([^”"]{4,})[”"]')
_TAG_STRIP_RE = re.compile(r"</?untrusted_data[^>]*>")

_SINGLE_CREDIT_RE = re.compile(
    r"(?:\bcaused\s+(?:solely\s+)?by\b|\bsolely\s+(?:due\s+to|from|because\s+of)\b|"
    r"\bisolated\s+(?:the\s+)?(?:effect|lift|impact|creative|element|change)\b|"
    r"\bisolates_creative\s*=\s*true\b|\bproves?\s+that\s+the\s+[\w\s-]{1,40}\s+caused\b|"
    r"\bsingle[- ]element\s+credit\b|\bcredit\s+goes\s+(?:solely\s+)?to\b)",
    re.IGNORECASE,
)
_ISOLATION_CAVEAT_RE = re.compile(
    r"(?:\bdoes\s+not\s+isolate\b|\bdid\s+not\s+isolate\b|\bdoesn't\s+isolate\b|"
    r"\bnot\s+(?:strictly\s+)?isolate\b|\bcannot\s+isolate\b|\bcannot\s+attribute\b|"
    r"\bisolates_creative\s*=\s*false\b|\bdiffer\s+in\s+(?:multiple|several)\b|"
    r"\b(?:multiple|several)\s+(?:ways|elements|changes|differences)\b|"
    r"\bfull\s+ads?\b|\bnot\s+a\s+single\s+element\b|\bconfounded\b)",
    re.IGNORECASE,
)
_AFFIRMATIVE_ALLOC_RE = re.compile(
    r"\b(?:allocate|allocating|funding|fund)\s+\$([\d,]+(?:\.\d+)?)\b",
    re.IGNORECASE,
)


def _strip_tags(text: str) -> str:
    return _TAG_STRIP_RE.sub("", text or "").strip()


def _extract_timestamps_ms(text: str) -> list[int]:
    """Extract timestamp references in milliseconds from MM:SS(.ms), Nms, or Ns."""
    if not text:
        return []
    found: list[int] = []
    cleaned = text
    for m in _MMSS_RE.finditer(cleaned):
        mins = int(m.group(1))
        secs = int(m.group(2))
        frac = m.group(3)
        frac_ms = int(frac.ljust(3, "0")[:3]) if frac else 0
        found.append((mins * 60 + secs) * 1000 + frac_ms)
    cleaned = _MMSS_RE.sub(" ", cleaned)
    for m in _MS_RE.finditer(cleaned):
        found.append(int(round(float(m.group(1)))))
    cleaned = _MS_RE.sub(" ", cleaned)
    for m in _SEC_RE.finditer(cleaned):
        found.append(int(round(float(m.group(1)) * 1000.0)))
    return found


def _check_decision_metrics_exact(
    plan: Plan,
    snapshot: Snapshot,
    spec: ConstraintSpec | None,
    errors: list[str],
    warnings: list[str],
) -> None:
    opt_map: dict[tuple[str, str], OptionStats] = {
        (o.ad_id, o.scope_id): o for o in snapshot.options
    }
    peer_map: dict[tuple[str, str], OptionStats] = {
        (o.ad_id, o.scope_id): o for o in snapshot.peer_options
    }

    seen_pairs: set[tuple[str, str]] = set()
    for idx, entry in enumerate(plan.decision_metrics):
        pair = (entry.ad_variant_id, entry.scope.scope_id)
        if pair in seen_pairs:
            errors.append(f"decision_metrics[{idx}] ({pair[0]}, {pair[1]}) is duplicated.")
        seen_pairs.add(pair)

        opt = opt_map.get(pair)
        if opt is None:
            if pair in peer_map:
                errors.append(
                    f"decision_metrics[{idx}] ({pair[0]}, {pair[1]}) references a peer ad."
                )
            else:
                errors.append(
                    f"decision_metrics[{idx}] ({pair[0]}, {pair[1]}) not found in snapshot.options."
                )
            continue

        expected = metrics.option_to_decision_metric(opt, snapshot.request, spec)

        if entry.spend_usd is not None:
            if expected.spend_usd is None:
                errors.append(
                    f"decision_metrics[{idx}] ({pair[0]}, {pair[1]}) reports spend_usd={entry.spend_usd} when expected is None."
                )
            elif abs(float(entry.spend_usd) - float(expected.spend_usd)) > REASONING_METRIC_TOLERANCE:
                errors.append(
                    f"decision_metrics[{idx}] ({pair[0]}, {pair[1]}) spend_usd={entry.spend_usd} != expected {expected.spend_usd}."
                )

        if entry.qualifying_outcomes is not None:
            if expected.qualifying_outcomes is None:
                errors.append(
                    f"decision_metrics[{idx}] ({pair[0]}, {pair[1]}) reports qualifying_outcomes={entry.qualifying_outcomes} when expected is None ({expected.primary.status})."
                )
            elif int(entry.qualifying_outcomes) != int(expected.qualifying_outcomes):
                errors.append(
                    f"decision_metrics[{idx}] ({pair[0]}, {pair[1]}) qualifying_outcomes={entry.qualifying_outcomes} != expected {expected.qualifying_outcomes}."
                )

        if entry.primary.name != expected.primary.name:
            errors.append(
                f"decision_metrics[{idx}] ({pair[0]}, {pair[1]}) primary.name={entry.primary.name!r} != expected {expected.primary.name!r}."
            )

        unresolved_nv = (
            snapshot.request.objective == "net_value"
            and spec is None
            and expected.primary.status == "confirmed"
            and entry.primary.status == "unavailable"
            and entry.primary.value is None
            and snapshot.request.outcome_value_usd is None
        )
        if not unresolved_nv:
            if entry.primary.status != expected.primary.status:
                errors.append(
                    f"decision_metrics[{idx}] ({pair[0]}, {pair[1]}) primary.status={entry.primary.status!r} != expected {expected.primary.status!r}."
                )
            if expected.primary.status == "confirmed" and expected.primary.value is not None:
                if entry.primary.value is None:
                    errors.append(
                        f"decision_metrics[{idx}] ({pair[0]}, {pair[1]}) primary.value is missing (expected {expected.primary.value:.2f})."
                    )
                elif abs(float(entry.primary.value) - float(expected.primary.value)) > REASONING_METRIC_TOLERANCE:
                    errors.append(
                        f"decision_metrics[{idx}] ({pair[0]}, {pair[1]}) primary.value={entry.primary.value} differs from expected {expected.primary.value:.2f} (> {REASONING_METRIC_TOLERANCE})."
                    )
            elif expected.primary.value is None and entry.primary.value is not None:
                errors.append(
                    f"decision_metrics[{idx}] ({pair[0]}, {pair[1]}) reports primary.value={entry.primary.value!r} when expected is None ({expected.primary.status})."
                )

        if entry.secondary.status != expected.secondary.status:
            errors.append(
                f"decision_metrics[{idx}] ({pair[0]}, {pair[1]}) secondary.status={entry.secondary.status!r} != expected {expected.secondary.status!r}."
            )
        if entry.secondary.operator != expected.secondary.operator:
            errors.append(
                f"decision_metrics[{idx}] ({pair[0]}, {pair[1]}) secondary.operator={entry.secondary.operator!r} != expected {expected.secondary.operator!r}."
            )
        if abs(float(entry.secondary.limit) - float(expected.secondary.limit)) > REASONING_METRIC_TOLERANCE:
            errors.append(
                f"decision_metrics[{idx}] ({pair[0]}, {pair[1]}) secondary.limit={entry.secondary.limit} != expected {expected.secondary.limit}."
            )
        if entry.secondary.meets_limit != expected.secondary.meets_limit:
            errors.append(
                f"decision_metrics[{idx}] ({pair[0]}, {pair[1]}) secondary.meets_limit={entry.secondary.meets_limit!r} != expected {expected.secondary.meets_limit!r}."
            )
        if expected.secondary.status == "confirmed" and expected.secondary.value is not None:
            if entry.secondary.value is None:
                errors.append(
                    f"decision_metrics[{idx}] ({pair[0]}, {pair[1]}) secondary.value is missing (expected {expected.secondary.value:.2f})."
                )
            elif abs(float(entry.secondary.value) - float(expected.secondary.value)) > REASONING_METRIC_TOLERANCE:
                errors.append(
                    f"decision_metrics[{idx}] ({pair[0]}, {pair[1]}) secondary.value={entry.secondary.value} differs from expected {expected.secondary.value:.2f} (> {REASONING_METRIC_TOLERANCE})."
                )
        elif expected.secondary.value is None and entry.secondary.value is not None:
            errors.append(
                f"decision_metrics[{idx}] ({pair[0]}, {pair[1]}) reports secondary.value={entry.secondary.value!r} when expected is None ({expected.secondary.status})."
            )
        if (
            entry.secondary.numerator is not None
            and expected.secondary.numerator is not None
            and int(entry.secondary.numerator) != int(expected.secondary.numerator)
        ):
            errors.append(
                f"decision_metrics[{idx}] ({pair[0]}, {pair[1]}) secondary.numerator={entry.secondary.numerator} != expected {expected.secondary.numerator}."
            )
        if (
            entry.secondary.denominator is not None
            and expected.secondary.denominator is not None
            and int(entry.secondary.denominator) != int(expected.secondary.denominator)
        ):
            errors.append(
                f"decision_metrics[{idx}] ({pair[0]}, {pair[1]}) secondary.denominator={entry.secondary.denominator} != expected {expected.secondary.denominator}."
            )

    if plan.allocations and not plan.decision_metrics:
        warnings.append("allocations present without any decision_metrics entries.")


def _collect_creative_grounding(
    snapshot: Snapshot,
    trace: Trace | None,
) -> tuple[dict[str, list[tuple[int, int]]], dict[str, str]]:
    """Collect observed timestamp bounds (ms) and cleaned text corpus per ad_id."""
    bounds_by_ad: dict[str, list[tuple[int, int]]] = {}
    corpus_by_ad: dict[str, list[str]] = {}

    for vs in snapshot.video_segments:
        bounds_by_ad.setdefault(vs.ad_id, []).append(
            (int(vs.segment_start_ms), int(vs.segment_end_ms))
        )

    if trace is not None:
        for obs in trace.creative_observations.values():
            if not isinstance(obs, dict):
                continue
            aid = str(obs.get("ad_id") or "").strip()
            if not aid:
                continue
            parts: list[str] = []
            for field in ("ad_copy", "cta", "observations"):
                val = obs.get(field)
                if isinstance(val, str) and val.strip():
                    parts.append(_strip_tags(val))
            for line in obs.get("exact_copy_lines") or []:
                if isinstance(line, str) and line.strip():
                    parts.append(_strip_tags(line))
            for ost in obs.get("exact_on_screen_text") or []:
                if isinstance(ost, dict):
                    txt = ost.get("exact_text")
                    if isinstance(txt, str) and txt.strip():
                        parts.append(_strip_tags(txt))
                    s_ms = ost.get("start_ms")
                    e_ms = ost.get("end_ms")
                    if isinstance(s_ms, (int, float)):
                        end_val = int(e_ms) if isinstance(e_ms, (int, float)) else int(s_ms)
                        bounds_by_ad.setdefault(aid, []).append((int(s_ms), end_val))
            win = obs.get("window_inspection")
            if isinstance(win, dict):
                for val in win.values():
                    if isinstance(val, str):
                        parts.append(_strip_tags(val))
                    elif isinstance(val, list):
                        parts.extend(_strip_tags(str(x)) for x in val)
            wm = obs.get("window_ms")
            if isinstance(wm, dict):
                s_ms = wm.get("start_ms")
                e_ms = wm.get("end_ms")
                if isinstance(s_ms, (int, float)) and isinstance(e_ms, (int, float)):
                    bounds_by_ad.setdefault(aid, []).append((int(s_ms), int(e_ms)))
            elif isinstance(wm, (list, tuple)) and len(wm) == 2 and all(isinstance(x, (int, float)) for x in wm):
                bounds_by_ad.setdefault(aid, []).append((int(wm[0]), int(wm[1])))
            if parts:
                corpus_by_ad.setdefault(aid, []).extend(parts)

        # Also check get_video_segments tool results inside trace.steps for scene/OST bounds.
        for step in trace.steps:
            if not isinstance(step, dict) or step.get("tool") != "get_video_segments" or not step.get("ok"):
                continue
            res = step.get("result")
            if not isinstance(res, dict):
                continue
            for seg in res.get("video_segments") or []:
                if not isinstance(seg, dict):
                    continue
                aid = str(seg.get("ad_id") or "").strip()
                if not aid:
                    continue
                if isinstance(seg.get("segment_start_ms"), (int, float)) and isinstance(seg.get("segment_end_ms"), (int, float)):
                    bounds_by_ad.setdefault(aid, []).append(
                        (int(seg["segment_start_ms"]), int(seg["segment_end_ms"]))
                    )
                for ost in seg.get("overlapping_on_screen_text") or []:
                    if isinstance(ost, dict) and isinstance(ost.get("exact_text"), str):
                        corpus_by_ad.setdefault(aid, []).append(_strip_tags(ost["exact_text"]))
                for sc in seg.get("overlapping_scenes") or []:
                    if isinstance(sc, dict) and isinstance(sc.get("what_is_shown"), str):
                        corpus_by_ad.setdefault(aid, []).append(_strip_tags(sc["what_is_shown"]))

    joined_corpus = {aid: "\n".join(chunks).lower() for aid, chunks in corpus_by_ad.items()}
    return bounds_by_ad, joined_corpus


def _check_creative_claims(
    plan: Plan,
    snapshot: Snapshot,
    trace: Trace | None,
    errors: list[str],
    warnings: list[str],
) -> None:
    bounds_by_ad, corpus_by_ad = _collect_creative_grounding(snapshot, trace)
    all_bounds = [b for blist in bounds_by_ad.values() for b in blist]

    for idx, cr in enumerate(plan.creative_recommendations):
        if not (cr.element or "").strip():
            errors.append(f"creative_recommendations[{idx}] has empty element.")
        if not (cr.proposed_change or "").strip():
            errors.append(f"creative_recommendations[{idx}] has empty proposed_change.")

        aid = (cr.ad_variant_id or "").strip()
        ref = (cr.reference or "").strip()

        if ref:
            ts_list = _extract_timestamps_ms(ref)
            target_bounds = bounds_by_ad.get(aid) if aid else all_bounds
            if ts_list and target_bounds:
                max_end = max(end for _, end in target_bounds)
                for ts_ms in ts_list:
                    if ts_ms < 0 or ts_ms > max_end + 1000:
                        errors.append(
                            f"creative_recommendations[{idx}] cites timestamp {ts_ms}ms in {ref!r} outside observed bounds [0, {max_end}]ms."
                        )

            if aid and aid in corpus_by_ad:
                corpus = corpus_by_ad[aid]
                for qm in _QUOTED_RE.finditer(ref):
                    quoted = qm.group(1).strip().lower()
                    if quoted and quoted not in corpus:
                        errors.append(
                            f"creative_recommendations[{idx}] quotes {qm.group(1)!r} not found in creative observations for {aid}."
                        )
        elif aid and (aid in bounds_by_ad or aid in corpus_by_ad) and not cr.source_id:
            warnings.append(
                f"creative_recommendations[{idx}] for {aid} has creative observations available but omits reference and source_id."
            )


def _check_ab_comparisons(
    plan: Plan,
    snapshot: Snapshot,
    errors: list[str],
    warnings: list[str],
) -> None:
    ab_map = {ab.comparison_id: ab for ab in snapshot.ab_tests}

    for idx, comp in enumerate(plan.comparisons):
        if comp.status != "analyzed":
            continue
        if not comp.comparison_id or comp.comparison_id not in ab_map:
            errors.append(
                f"comparisons[{idx}] analyzed comparison_id {comp.comparison_id!r} not found in snapshot.ab_tests."
            )
            continue

        ab = ab_map[comp.comparison_id]
        expected_arms = {arm.arm_id for arm in ab.arms}
        if not comp.arms or set(comp.arms) != expected_arms:
            errors.append(
                f"comparisons[{idx}] ({ab.comparison_id}) arms={comp.arms} do not match recorded arms {sorted(expected_arms)}."
            )
        if not comp.held_fixed:
            errors.append(
                f"comparisons[{idx}] ({ab.comparison_id}) has empty held_fixed list."
            )
        finding = (comp.finding or "").strip()
        if not finding:
            warnings.append(
                f"comparisons[{idx}] ({ab.comparison_id}) has empty finding."
            )
        elif not ab.isolates_creative:
            if _SINGLE_CREDIT_RE.search(finding) and not _ISOLATION_CAVEAT_RE.search(finding):
                errors.append(
                    f"comparisons[{idx}] ({ab.comparison_id}) has isolates_creative=False, "
                    "but finding attributes single-element creative credit without an isolation caveat."
                )


def _check_proposed_tests(
    plan: Plan,
    snapshot: Snapshot,
    spec: ConstraintSpec | None,
    solver_res: SolverResult,
    dataset_dir: str | Path | None,
    errors: list[str],
    warnings: list[str],
) -> None:
    for idx, comp in enumerate(plan.comparisons):
        if comp.status != "proposed":
            continue
        if len(comp.arms) < 2:
            errors.append(f"comparisons[{idx}] proposed test must specify at least 2 arms.")
        if not comp.varied:
            errors.append(f"comparisons[{idx}] proposed test must specify varied elements.")
        if not comp.held_fixed:
            errors.append(f"comparisons[{idx}] proposed test must specify held_fixed elements.")
        if not (comp.decision_rule or "").strip():
            warnings.append(f"comparisons[{idx}] proposed test has empty decision_rule.")

        if comp.available_for_test_usd is not None:
            if abs(float(comp.available_for_test_usd) - float(plan.unallocated_budget_usd)) > BUDGET_TOLERANCE_USD:
                errors.append(
                    f"comparisons[{idx}] available_for_test_usd=${comp.available_for_test_usd:.2f} != unallocated_budget_usd=${plan.unallocated_budget_usd:.2f}."
                )

        has_explicit_pricing = (
            spec is not None
            and spec.test_pricing is not None
            and spec.test_pricing.arm_cost_usd is not None
        )
        has_explicit_deadline = spec is not None and bool(spec.test_deadline)
        if has_explicit_pricing:
            if comp.estimated_cost_usd is None:
                errors.append(
                    f"comparisons[{idx}] missing estimated_cost_usd when test_pricing.arm_cost_usd is specified."
                )
            if comp.available_for_test_usd is None:
                errors.append(
                    f"comparisons[{idx}] missing available_for_test_usd when test_pricing.arm_cost_usd is specified."
                )
            if comp.fits_budget is None:
                errors.append(
                    f"comparisons[{idx}] missing fits_budget when test_pricing.arm_cost_usd is specified."
                )
        if has_explicit_deadline and comp.fits_deadline is None:
            errors.append(
                f"comparisons[{idx}] missing fits_deadline when test_deadline is specified."
            )

        if comp.estimated_cost_usd is not None and comp.fits_budget is not None:
            avail = (
                float(comp.available_for_test_usd)
                if comp.available_for_test_usd is not None
                else float(plan.unallocated_budget_usd)
            )
            expected_fits = float(comp.estimated_cost_usd) <= avail + BUDGET_TOLERANCE_USD
            if comp.fits_budget != expected_fits:
                errors.append(
                    f"comparisons[{idx}] fits_budget={comp.fits_budget!r} contradicts estimated_cost_usd=${comp.estimated_cost_usd:.2f} vs available=${avail:.2f}."
                )

        run_design_check = (
            (spec is not None and (spec.test_pricing is not None or spec.test_deadline is not None))
            or "two-proportion" in (comp.decision_rule or "").lower()
            or "power design (" in (comp.decision_rule or "").lower()
        )
        if run_design_check:
            design = design_proposed_test(comp, snapshot, solver_res, spec, dataset_dir=dataset_dir)
            design_errs = validate_test_design_arithmetic(
                comp,
                design,
                snapshot,
                solver_res,
                spec,
                enforce_explicit_pricing_rule=(spec is not None),
            )
            for derr in design_errs:
                errors.append(f"comparisons[{idx}] {derr}")


def _check_rationale_and_counterfactuals(
    plan: Plan,
    snapshot: Snapshot,
    spec: ConstraintSpec | None,
    solver_res: SolverResult,
    errors: list[str],
    warnings: list[str],
) -> None:
    total_spend = sum(float(a.allocation_usd) for a in plan.allocations)
    validators._check_rationale(
        plan=plan,
        total_spend=total_spend,
        strict_rationale_ids=False,
        errors=errors,
        warnings=warnings,
    )

    rationale = (plan.rationale or "").strip()
    if total_spend <= BUDGET_TOLERANCE_USD and rationale:
        for m in _AFFIRMATIVE_ALLOC_RE.finditer(rationale):
            amt = validators._parse_money(m.group(1))
            if amt is not None and amt > BUDGET_TOLERANCE_USD:
                # Ignore explicit counterfactual / negative clauses
                prefix_window = rationale[max(0, m.start() - 35):m.start()].lower()
                if not any(neg in prefix_window for neg in ("cannot ", "not ", "if ", "would ", "0 ", "no ")):
                    errors.append(
                        f"Rationale claims allocating ${amt:.2f} while sum(allocation_usd) is $0.00."
                    )

    if "what would change this plan:" in rationale.lower():
        cfs = analyze_counterfactuals(snapshot, spec=spec, solver_result=solver_res)
        cf_errors = validate_counterfactual_rationale(plan.rationale, cfs)
        errors.extend(cf_errors)


def evaluate_reasoning(
    plan: Plan,
    snapshot: Snapshot,
    trace: Trace | None = None,
    *,
    spec: ConstraintSpec | None = None,
    dataset_dir: str | Path | None = None,
) -> LayerResult:
    """Run all reasoning-layer checks on a Plan, Snapshot, and optional Trace."""
    errors: list[str] = []
    warnings: list[str] = []
    checks_run: list[str] = [
        "decision_metrics_recompute",
        "creative_grounding",
        "ab_comparisons_isolation",
        "proposed_test_arithmetic",
        "rationale_and_counterfactuals",
    ]
    solver_res = SolverResult(
        allocations=list(plan.allocations),
        unallocated_budget_usd=float(plan.unallocated_budget_usd),
    )

    _check_decision_metrics_exact(plan, snapshot, spec, errors, warnings)
    _check_creative_claims(plan, snapshot, trace, errors, warnings)
    _check_ab_comparisons(plan, snapshot, errors, warnings)
    _check_proposed_tests(plan, snapshot, spec, solver_res, dataset_dir, errors, warnings)
    _check_rationale_and_counterfactuals(plan, snapshot, spec, solver_res, errors, warnings)

    status = combine_layer_status(errors, warnings)
    return LayerResult(
        layer="reasoning",
        status=status,
        errors=errors,
        warnings=warnings,
        checks_run=checks_run,
        details={
            "decision_metrics_count": len(plan.decision_metrics),
            "creative_recommendations_count": len(plan.creative_recommendations),
            "comparisons_count": len(plan.comparisons),
        },
    )
