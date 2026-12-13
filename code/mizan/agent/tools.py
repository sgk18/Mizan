"""OpenAI-format tool schemas and cutoff-safe implementations for the Planner agent."""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path
from typing import Any, Optional

from pydantic import ValidationError

from mizan import creative, solver, validators
from mizan.agent.assemble import (
    PlannerDraft,
    assemble_plan,
    wrap_snapshot_summary_untrusted,
)
from mizan.config import Settings, get_settings
from mizan.creative.describe import wrap_untrusted_text
from mizan.data import snapshot as snapshot_mod
from mizan.llm.client import LLMClient, OfflineCacheMissError, TokenCapExceededError
from mizan.schemas import (
    ConstraintSpec,
    OptionStats,
    Plan,
    ScopeInfo,
    Snapshot,
    SolverResult,
    StatusLiteral,
    Trace,
)

TOOL_SCHEMAS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "get_request",
            "description": (
                "Use when you need the structured request fields (budget, objective, success_event, "
                "as_of, decision_deadline, secondary limit, and question text). "
                "Do NOT use when you already received the full request details."
            ),
            "parameters": {"type": "object", "properties": {}, "additionalProperties": False},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_brief",
            "description": (
                "Use when you need the client campaign brief (goal, target audience, primary metric, "
                "qualifying outcome definition, total budget, testing allowance, deadline notes). "
                "Do NOT use when the brief was already retrieved."
            ),
            "parameters": {"type": "object", "properties": {}, "additionalProperties": False},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_snapshot_summary",
            "description": (
                "Use when you need the as-of overview of all scopes, pooled campaign options, "
                "active ad_limits/terms, peer benchmarks, A/B comparisons, and video segments. "
                "Do NOT use as a substitute for inspect_creative when visual/copy details are needed."
            ),
            "parameters": {"type": "object", "properties": {}, "additionalProperties": False},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "query_performance",
            "description": (
                "Use when you need pooled campaign metrics grouped by option, ad, scope, channel, "
                "region, platform, or country (with exact pooled counts, rates, CPO, and source_ids). "
                "Do NOT use for peer ads (use get_peer_benchmarks) or A/B comparisons (use get_ab_test)."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "group_by": {
                        "type": "string",
                        "enum": ["option", "ad", "scope", "channel", "region", "platform", "country"],
                        "description": "Dimension to pool campaign metrics across.",
                    }
                },
                "required": ["group_by"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_ab_test",
            "description": (
                "Use when completed A/B comparisons exist or are asked about, to retrieve arm metrics, "
                "delivery/report IDs, and whether the test isolates a single creative element or only compares full ads. "
                "Do NOT use when proposing a future A/B test with no historical comparison."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "comparison_id": {
                        "type": ["string", "null"],
                        "description": "Optional comparison_id to inspect; omit or null for all as-of comparisons.",
                    }
                },
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_video_segments",
            "description": (
                "Use when video_segment_metrics exist or the request asks about video playback retention, "
                "CTA clicks per playback, or timestamp windows. "
                "Do NOT use for still-image or text-only ads."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "ad_id": {"type": ["string", "null"], "description": "Optional ad_id filter."},
                    "scope_id": {"type": ["string", "null"], "description": "Optional scope_id filter."},
                },
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "inspect_creative",
            "description": (
                "Use when the request asks about an ad's copy, CTA, visual scenes, product demo timing, "
                "on-screen text, timestamps, creative edits, new creative briefs, or peer ad claims. "
                "Pass start_ms and end_ms only when inspecting a specific video playback window. "
                "Do NOT use when creative details do not affect the decision."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "ad_id": {"type": "string", "description": "The ad_id to inspect."},
                    "question": {"type": "string", "description": "Specific factual question to answer."},
                    "start_ms": {"type": ["integer", "null"], "description": "Optional window start in ms."},
                    "end_ms": {"type": ["integer", "null"], "description": "Optional window end in ms."},
                },
                "required": ["ad_id", "question"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "language_check",
            "description": (
                "Use when checking whether an ad's copy and media language match a target scope's language "
                "(e.g., reusing an ad across markets). "
                "Do NOT use when all placements share one obvious language and language fit is not in question."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "ad_id": {"type": "string", "description": "Ad ID to check."},
                    "scope_id": {"type": "string", "description": "Scope ID to check against."},
                },
                "required": ["ad_id", "scope_id"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_peer_benchmarks",
            "description": (
                "Use when peer_options exist or the request mentions a peer/competitor ad, to check "
                "comparability of goal, audience, and measurement window. "
                "Do NOT use to select ads for funding (peer ads can never be funded)."
            ),
            "parameters": {"type": "object", "properties": {}, "additionalProperties": False},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "run_allocator",
            "description": (
                "Use when you have extracted all ConstraintSpec rules from the request and active ad_limits "
                "to compute the deterministic optimal dollar allocation and unallocated budget. "
                "Do NOT use when you have not yet checked the brief, snapshot, and ad_limits; never invent allocation amounts manually."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "constraints": {
                        "type": "object",
                        "description": "ConstraintSpec fields (excluded_scopes, excluded_ads, included_scopes, included_ads, counting_notes, custom_scope_caps, custom_ad_caps, ad_outcome_values, indivisible_options, max_selected_options, floor_projected_outcomes, reserve_full_budget, test_pricing, test_deadline, demands).",
                    }
                },
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "check_plan",
            "description": (
                "Use when you have a complete PlannerDraft and want to verify all hard constraints, "
                "source_ids, and rationale consistency before submitting. "
                "Do NOT use when run_allocator has not been called yet."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "plan_draft": {
                        "type": "object",
                        "description": "PlannerDraft object with constraints, creative_recommendations, comparisons, evidence_refs, rationale.",
                    }
                },
                "required": ["plan_draft"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "submit_plan",
            "description": (
                "Use when your PlannerDraft is complete and verified to finalize and submit the plan. "
                "Do NOT use when check_plan reported unresolved errors."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "plan_draft": {
                        "type": "object",
                        "description": "Final PlannerDraft object matching schema.",
                    }
                },
                "required": ["plan_draft"],
                "additionalProperties": False,
            },
        },
    },
]


def _pool_status(statuses: list[StatusLiteral]) -> StatusLiteral:
    if not statuses:
        return "unavailable"
    if all(s == "confirmed" for s in statuses):
        return "confirmed"
    for weakest in ("unavailable", "partial_window", "pending", "projected"):
        if weakest in statuses:
            return weakest
    return statuses[0]


def _wrap_list(label: str, items: list[str]) -> list[str]:
    return [wrap_untrusted_text(label, item) for item in items]


class ToolRuntime:
    """Stateful per-case tool executor bound to an as-of Snapshot and Trace."""

    def __init__(
        self,
        snapshot: Snapshot,
        trace: Trace,
        *,
        client: LLMClient | None = None,
        settings: Settings | None = None,
        dataset_dir: str | Path | None = None,
    ) -> None:
        self.snapshot = snapshot
        self.trace = trace
        self.settings = settings or get_settings()
        self.client = client or LLMClient(self.settings)
        self.dataset_dir = dataset_dir
        self.last_spec: ConstraintSpec | None = None
        self.last_solver_result: SolverResult | None = None
        self.submitted_draft: PlannerDraft | None = None
        self.submitted_plan: Plan | None = None

    def execute(self, name: str, raw_arguments: str | dict[str, Any]) -> dict[str, Any]:
        """Dispatch a tool call safely and return a JSON-serializable dict."""
        if isinstance(raw_arguments, str):
            try:
                args = json.loads(raw_arguments) if raw_arguments.strip() else {}
            except json.JSONDecodeError as exc:
                return {"error": f"Invalid JSON arguments for tool {name!r}: {exc}"}
        elif isinstance(raw_arguments, dict):
            args = raw_arguments
        else:
            return {"error": f"Arguments for tool {name!r} must be a JSON object."}

        if not isinstance(args, dict):
            return {"error": f"Arguments for tool {name!r} must decode to a JSON object."}

        dispatch = {
            "get_request": self._get_request,
            "get_brief": self._get_brief,
            "get_snapshot_summary": self._get_snapshot_summary,
            "query_performance": self._query_performance,
            "get_ab_test": self._get_ab_test,
            "get_video_segments": self._get_video_segments,
            "inspect_creative": self._inspect_creative,
            "language_check": self._language_check,
            "get_peer_benchmarks": self._get_peer_benchmarks,
            "run_allocator": self._run_allocator,
            "check_plan": self._check_plan,
            "submit_plan": self._submit_plan,
        }
        fn = dispatch.get(name)
        if fn is None:
            return {
                "error": f"Unknown tool: {name!r}. Valid tools: {sorted(dispatch.keys())}"
            }
        try:
            return fn(args)
        except (OfflineCacheMissError, TokenCapExceededError, NotImplementedError):
            raise
        except Exception as exc:
            return {"error": f"Tool {name!r} failed: {exc}"}

    def _get_request(self, _args: dict[str, Any]) -> dict[str, Any]:
        req = self.snapshot.request
        return {
            "case_id": req.case_id,
            "campaign_id": req.campaign_id,
            "as_of": req.as_of,
            "decision_deadline": req.decision_deadline,
            "budget_usd": req.budget_usd,
            "objective": req.objective,
            "success_event": req.success_event,
            "outcome_value_usd": req.outcome_value_usd,
            "incentive_cost_usd": req.incentive_cost_usd,
            "secondary_metric": req.secondary_metric,
            "secondary_operator": req.secondary_operator,
            "secondary_limit_pct": req.secondary_limit_pct,
            "question": wrap_untrusted_text("request_question", req.question),
        }

    def _get_brief(self, _args: dict[str, Any]) -> dict[str, Any]:
        b = self.snapshot.brief
        if b is None:
            return {"brief": None}
        return {
            "campaign_id": b.campaign_id,
            "title": wrap_untrusted_text("brief_title", b.title),
            "goal": wrap_untrusted_text("brief_goal", b.goal),
            "audience": wrap_untrusted_text("brief_audience", b.audience),
            "primary_metric_desc": wrap_untrusted_text("primary_metric_desc", b.primary_metric_desc),
            "qualifying_outcome_desc": wrap_untrusted_text("qualifying_outcome_desc", b.qualifying_outcome_desc),
            "total_budget_usd": b.total_budget_usd,
            "testing_allowance_usd": b.testing_allowance_usd,
            "decision_deadline_text": wrap_untrusted_text("decision_deadline_text", b.decision_deadline_text),
        }

    def _get_snapshot_summary(self, _args: dict[str, Any]) -> dict[str, Any]:
        raw = snapshot_mod.describe_snapshot(
            self.snapshot.request.case_id,
            dataset_dir=self.dataset_dir,
            snapshot=self.snapshot,
        )
        return {"summary": wrap_snapshot_summary_untrusted(raw, self.snapshot)}

    def _query_performance(self, args: dict[str, Any]) -> dict[str, Any]:
        group_by = str(args.get("group_by") or "option")
        valid_groups = {"option", "ad", "scope", "channel", "region", "platform", "country"}
        if group_by not in valid_groups:
            return {"error": f"Invalid group_by={group_by!r}; expected one of {sorted(valid_groups)}"}

        scope_map = {s.scope_id: s for s in self.snapshot.scopes}
        grouped: dict[tuple[str, ...], list[OptionStats]] = defaultdict(list)

        for opt in self.snapshot.options:
            sc = scope_map.get(opt.scope_id)
            if group_by == "option":
                key = (opt.ad_id, opt.scope_id)
            elif group_by == "ad":
                key = (opt.ad_id,)
            elif group_by == "scope":
                key = (opt.scope_id,)
            elif group_by == "channel":
                key = (sc.channel if sc else "unknown",)
            elif group_by == "region":
                key = ((sc.region or sc.country) if sc else "unknown",)
            elif group_by == "platform":
                key = (sc.platform if sc else "unknown",)
            else:
                key = (sc.country if sc else "unknown",)
            grouped[key].append(opt)

        req = self.snapshot.request
        rows: list[dict[str, Any]] = []
        for key in sorted(grouped):
            all_opts = grouped[key]
            if group_by == "option":
                opts = all_opts
                excluded_inelig: list[dict[str, str]] = []
            else:
                opts = [o for o in all_opts if o.eligible]
                excluded_inelig = [
                    {"ad_id": o.ad_id, "scope_id": o.scope_id}
                    for o in all_opts
                    if not o.eligible
                ]
                if not opts:
                    continue
            spend = round(sum(o.spend_usd for o in opts), 2)
            impr = sum(o.impressions for o in opts)
            clicks = sum(o.clicks for o in opts)
            out_status = _pool_status([o.outcome.status for o in opts])
            if out_status == "confirmed" and all(o.outcome.value is not None for o in opts):
                outcomes: int | None = sum(int(o.outcome.value or 0) for o in opts)
            else:
                outcomes = None

            cpo = round(spend / outcomes, 2) if (outcomes is not None and outcomes > 0) else None
            outcomes_per_100_usd = (
                round(100.0 * outcomes / spend, 2) if (outcomes is not None and spend > 0) else None
            )

            sec_status = _pool_status([o.secondary.status for o in opts])
            if (
                sec_status == "confirmed"
                and all(o.secondary.numerator is not None and o.secondary.denominator is not None for o in opts)
            ):
                sec_num: int | None = sum(int(o.secondary.numerator or 0) for o in opts)
                sec_den: int | None = sum(int(o.secondary.denominator or 0) for o in opts)
                sec_rate = round(100.0 * sec_num / sec_den, 2) if (sec_den and sec_den > 0) else None
                pooled_meets = (
                    snapshot_mod.eval_operator(sec_rate, req.secondary_operator, req.secondary_limit_pct)
                    if sec_rate is not None
                    else None
                )
            else:
                sec_num = None
                sec_den = None
                sec_rate = None
                pooled_meets = None

            source_ids = sorted({sid for o in opts for sid in o.source_ids})
            pending_ids = sorted({did for o in opts for did in o.pending_delivery_ids})
            entry: dict[str, Any] = {
                "group_by": group_by,
                "key": list(key),
                "ad_ids": sorted({o.ad_id for o in opts}),
                "scope_ids": sorted({o.scope_id for o in opts}),
                "eligible_options": [
                    {"ad_id": o.ad_id, "scope_id": o.scope_id, "eligible": o.eligible, "meets_limit": o.secondary.meets_limit}
                    for o in opts
                ],
                "spend_usd": spend,
                "impressions": impr,
                "clicks": clicks,
                "ctr_pct": round(100.0 * clicks / impr, 2) if impr > 0 else None,
                "qualifying_outcomes": outcomes,
                "outcome_status": out_status,
                "cost_per_outcome_usd": cpo,
                "outcomes_per_100_usd": outcomes_per_100_usd,
                "secondary_metric": req.secondary_metric,
                "secondary_numerator": sec_num,
                "secondary_denominator": sec_den,
                "secondary_rate_pct": sec_rate,
                "secondary_status": sec_status,
                "pooled_meets_limit": pooled_meets,
                "pending_delivery_ids": pending_ids,
                "source_ids": source_ids,
            }
            if excluded_inelig:
                entry["ineligible_options_excluded"] = excluded_inelig
            if group_by == "option":
                o0 = opts[0]
                entry["caps"] = {
                    "scope_max_usd": o0.caps.scope_max_usd,
                    "ad_max_usd": o0.caps.ad_max_usd,
                    "capacity_units": o0.caps.capacity_units,
                    "ad_limit_ids": o0.caps.ad_limit_ids,
                    "limit_reason": (
                        wrap_untrusted_text("ad_limit_reason", o0.caps.limit_reason)
                        if o0.caps.limit_reason
                        else None
                    ),
                }
                if o0.outcome.measurement_definition:
                    entry["measurement_definition"] = wrap_untrusted_text(
                        "measurement_definition", o0.outcome.measurement_definition
                    )
            rows.append(entry)

        return {"group_by": group_by, "rows": rows}

    def _get_ab_test(self, args: dict[str, Any]) -> dict[str, Any]:
        comp_id = args.get("comparison_id")
        tests = self.snapshot.ab_tests
        if comp_id:
            tests = [ab for ab in tests if ab.comparison_id == comp_id]
            if not tests:
                return {"ab_tests": [], "note": f"No as-of comparison found for {comp_id!r}."}

        out: list[dict[str, Any]] = []
        for ab in tests:
            iso = creative.inspect_ab_test_isolation(
                ab.comparison_id,
                as_of=self.snapshot.request.as_of,
                dataset_dir=self.dataset_dir,
            )
            arms_out: list[dict[str, Any]] = []
            for arm in ab.arms:
                cpo = (
                    round(arm.spend_usd / arm.qualifying_outcomes, 2)
                    if (arm.outcome_status == "confirmed" and arm.qualifying_outcomes and arm.qualifying_outcomes > 0)
                    else None
                )
                arms_out.append(
                    {
                        "arm_id": arm.arm_id,
                        "ad_ids": arm.ad_ids,
                        "scope_ids": arm.scope_ids,
                        "delivery_ids": arm.delivery_ids,
                        "spend_usd": arm.spend_usd,
                        "qualifying_outcomes": arm.qualifying_outcomes,
                        "outcome_status": arm.outcome_status,
                        "cost_per_outcome_usd": cpo,
                        "secondary_numerator": arm.secondary_numerator,
                        "secondary_denominator": arm.secondary_denominator,
                        "secondary_rate_pct": arm.secondary_rate_pct,
                        "secondary_status": arm.secondary_status,
                        "meets_limit": arm.meets_limit,
                        "report_ids": arm.report_ids,
                    }
                )
            out.append(
                {
                    "comparison_id": ab.comparison_id,
                    "reported_on": ab.reported_on,
                    "assignment_method": wrap_untrusted_text("assignment_method", ab.assignment_method),
                    "changed_element": wrap_untrusted_text("changed_element", iso["changed_element"]),
                    "held_fixed": wrap_untrusted_text("held_fixed", iso["held_fixed"]),
                    "isolates_creative": iso["isolates_creative"],
                    "credit_rule": iso["credit_rule"],
                    "actual_ad_diffs": iso["actual_ad_diffs"],
                    "arms": arms_out,
                }
            )
        return {"ab_tests": out}

    def _get_video_segments(self, args: dict[str, Any]) -> dict[str, Any]:
        ad_filter = args.get("ad_id")
        scope_filter = args.get("scope_id")
        pairs = sorted(
            {
                (v.ad_id, v.scope_id)
                for v in self.snapshot.video_segments
                if (not ad_filter or v.ad_id == ad_filter)
                and (not scope_filter or v.scope_id == scope_filter)
            }
        )
        if not pairs and ad_filter and scope_filter:
            pairs = [(ad_filter, scope_filter)]

        segments: list[dict[str, Any]] = []
        for aid, sid in pairs:
            enriched = creative.get_video_segments_enriched(
                aid,
                sid,
                self.snapshot.request.as_of,
                dataset_dir=self.dataset_dir,
                settings=self.settings,
            )
            for seg in enriched:
                wrapped_scenes = [
                    {
                        "start_ms": sc["start_ms"],
                        "end_ms": sc["end_ms"],
                        "what_is_shown": wrap_untrusted_text("scene_what", sc.get("what_is_shown")),
                        "people": wrap_untrusted_text("scene_people", sc.get("people")) if sc.get("people") else None,
                        "product_visibility": (
                            wrap_untrusted_text("scene_product", sc.get("product_visibility"))
                            if sc.get("product_visibility")
                            else None
                        ),
                        "setting": wrap_untrusted_text("scene_setting", sc.get("setting")) if sc.get("setting") else None,
                    }
                    for sc in seg.get("overlapping_scenes", [])
                ]
                wrapped_ost = [
                    {
                        "start_ms": t["start_ms"],
                        "end_ms": t.get("end_ms"),
                        "exact_text": wrap_untrusted_text("on_screen_text", t.get("exact_text")),
                    }
                    for t in seg.get("overlapping_on_screen_text", [])
                ]
                cta_per_100 = (
                    round(100.0 * seg["cta_clicks_per_playback"], 2)
                    if seg.get("cta_clicks_per_playback") is not None
                    else None
                )
                segments.append(
                    {
                        "segment_report_id": seg["segment_report_id"],
                        "delivery_id": seg["delivery_id"],
                        "ad_id": seg["ad_id"],
                        "scope_id": seg["scope_id"],
                        "reported_on": seg["reported_on"],
                        "segment_start_ms": seg["segment_start_ms"],
                        "segment_end_ms": seg["segment_end_ms"],
                        "window_bounds": seg["window_bounds"],
                        "playbacks_at_start": seg["playbacks_at_start"],
                        "playbacks_at_end": seg["playbacks_at_end"],
                        "retention_pct": seg["retention_pct"],
                        "cta_clicks": seg["cta_clicks"],
                        "cta_clicks_per_100_playbacks": cta_per_100,
                        "overlapping_scenes": wrapped_scenes,
                        "overlapping_on_screen_text": wrapped_ost,
                    }
                )
        return {"video_segments": segments}

    def _inspect_creative(self, args: dict[str, Any]) -> dict[str, Any]:
        ad_id = str(args.get("ad_id") or "").strip()
        question = str(args.get("question") or "").strip()
        if not ad_id:
            return {"error": "ad_id is required."}
        start_ms = args.get("start_ms")
        end_ms = args.get("end_ms")

        res = creative.inspect_creative(
            ad_id,
            question,
            start_ms=int(start_ms) if start_ms is not None else None,
            end_ms=int(end_ms) if end_ms is not None else None,
            dataset_dir=self.dataset_dir,
            client=self.client,
            settings=self.settings,
        )
        obs_key = f"{ad_id}:{start_ms}:{end_ms}"
        safe_obs = {
            "ad_id": res["ad_id"],
            "campaign_id": res["campaign_id"],
            "brand": wrap_untrusted_text("brand", res["brand"]),
            "ad_source": res["ad_source"],
            "media_type": res["media_type"],
            "media_paths": res["media_paths"],
            "window_ms": res["window_ms"],
            "ad_copy": wrap_untrusted_text("ad_copy", res.get("ad_copy") or ""),
            "cta": wrap_untrusted_text("cta", res.get("cta") or "") if res.get("cta") else None,
            "exact_copy_lines": _wrap_list("ad_copy_line", res.get("exact_copy_lines", [])),
            "exact_on_screen_text": [
                {
                    "start_ms": t["start_ms"],
                    "end_ms": t.get("end_ms"),
                    "exact_text": wrap_untrusted_text("on_screen_text", t.get("exact_text")),
                }
                for t in res.get("exact_on_screen_text", [])
            ],
            "observations": res["observations"],
            "window_inspection": res["window_inspection"],
            "injection_flag": res["injection_flag"],
            "injection_details": (
                wrap_untrusted_text("injection_details", res["injection_details"])
                if res.get("injection_details")
                else None
            ),
        }
        self.trace.creative_observations[obs_key] = safe_obs
        return safe_obs

    def _language_check(self, args: dict[str, Any]) -> dict[str, Any]:
        ad_id = str(args.get("ad_id") or "").strip()
        scope_id = str(args.get("scope_id") or "").strip()
        if not ad_id or not scope_id:
            return {"error": "Both ad_id and scope_id are required."}
        res = creative.language_check(
            ad_id,
            scope_id,
            dataset_dir=self.dataset_dir,
            settings=self.settings,
        )
        out = dict(res)
        out["details"] = wrap_untrusted_text("language_check_details", res.get("details"))
        return out

    def _get_peer_benchmarks(self, _args: dict[str, Any]) -> dict[str, Any]:
        if not self.snapshot.peer_options:
            return {"peer_benchmarks": []}

        req = self.snapshot.request
        scope_map: dict[str, ScopeInfo] = {s.scope_id: s for s in self.snapshot.scopes}
        campaign_scopes = [s for s in self.snapshot.scopes if s.case_id == req.case_id]
        campaign_regions = {(s.region or s.country).lower() for s in campaign_scopes}
        campaign_wds = {
            o.secondary.window_days
            for o in self.snapshot.options
            if o.secondary.window_days is not None
        }
        brief_aud = (self.snapshot.brief.audience if self.snapshot.brief else "").lower()

        peers_out: list[dict[str, Any]] = []
        for p in self.snapshot.peer_options:
            sc = scope_map.get(p.scope_id)
            reasons: list[str] = []

            if p.secondary.metric != req.secondary_metric:
                reasons.append(
                    f"secondary metric differs ({p.secondary.metric} vs {req.secondary_metric})"
                )
            if campaign_wds and p.secondary.window_days not in campaign_wds:
                reasons.append(
                    f"measurement window differs (peer window_days={p.secondary.window_days} vs campaign {sorted(campaign_wds)})"
                )
            peer_aud = (sc.audience if sc else "").lower()
            if ("returning" in peer_aud or "existing" in peer_aud) and (
                "new" in brief_aud or "first" in brief_aud or "new" in req.success_event.lower()
            ):
                reasons.append("audience differs (returning/existing vs new/first-time)")
            peer_defn = (p.outcome.measurement_definition or "").lower()
            if ("existing" in peer_defn or "returning" in peer_defn) and (
                "new" in req.success_event.lower() or "first" in req.success_event.lower()
            ):
                reasons.append("qualifying outcome definition differs (existing vs new/first)")
            if sc is not None:
                p_reg = (sc.region or sc.country).lower()
                if campaign_regions and p_reg not in campaign_regions:
                    reasons.append(f"region differs ({sc.region or sc.country})")

            cpo = (
                round(p.spend_usd / p.outcome.value, 2)
                if (p.outcome.status == "confirmed" and p.outcome.value and p.outcome.value > 0)
                else None
            )
            peers_out.append(
                {
                    "ad_id": p.ad_id,
                    "scope_id": p.scope_id,
                    "brand": wrap_untrusted_text("peer_brand", p.brand),
                    "region": (
                        wrap_untrusted_text("peer_region", sc.region)
                        if sc and sc.region
                        else (wrap_untrusted_text("peer_country", sc.country) if sc else None)
                    ),
                    "channel": sc.channel if sc else None,
                    "audience": wrap_untrusted_text("peer_audience", sc.audience) if sc else None,
                    "spend_usd": p.spend_usd,
                    "qualifying_outcomes": p.outcome.value,
                    "outcome_status": p.outcome.status,
                    "cost_per_outcome_usd": cpo,
                    "measurement_definition": (
                        wrap_untrusted_text("peer_outcome_def", p.outcome.measurement_definition)
                        if p.outcome.measurement_definition
                        else None
                    ),
                    "secondary_metric": p.secondary.metric,
                    "secondary_rate_pct": p.secondary.value_pct,
                    "secondary_window_days": p.secondary.window_days,
                    "secondary_status": p.secondary.status,
                    "comparable": len(reasons) == 0,
                    "incomparability_reasons": _wrap_list("incomparability_reason", reasons),
                    "source_ids": p.source_ids,
                    "fundable": False,
                }
            )
        return {"peer_benchmarks": peers_out}

    def _normalize_constraints_dict(self, raw: dict[str, Any]) -> dict[str, Any]:
        cleaned = dict(raw)
        # An LLM serializing full ConstraintSpec often emits [] instead of null for optional allowlists,
        # or null instead of {}/[] for optional dict/list fields.
        if cleaned.get("included_ads") == []:
            cleaned["included_ads"] = None
        if cleaned.get("included_scopes") == []:
            cleaned["included_scopes"] = None
        for dict_k in ("custom_scope_caps", "custom_ad_caps", "ad_outcome_values"):
            if dict_k in cleaned and cleaned[dict_k] is None:
                cleaned[dict_k] = {}
        for list_k in ("excluded_scopes", "excluded_ads", "indivisible_options"):
            if list_k in cleaned and cleaned[list_k] is None:
                cleaned[list_k] = []
        dem = cleaned.get("demands")
        if isinstance(dem, str):
            try:
                dem = json.loads(dem)
            except json.JSONDecodeError:
                pass
        if isinstance(dem, list):
            valid_flags = {"creative_brief", "proposed_test", "forecast", "clarifications"}
            if all(isinstance(x, str) and x in valid_flags for x in dem):
                cleaned["demands"] = {x: True for x in dem}
        elif isinstance(dem, dict):
            cleaned["demands"] = dem
        return cleaned

    def _run_allocator(self, args: dict[str, Any]) -> dict[str, Any]:
        raw_constraints = args.get("constraints") if "constraints" in args else args
        if raw_constraints is None:
            raw_constraints = {}
        if not isinstance(raw_constraints, dict):
            return {"error": "constraints must be a JSON object."}
        try:
            spec = ConstraintSpec.model_validate(self._normalize_constraints_dict(raw_constraints))
        except ValidationError as exc:
            return {"error": f"ConstraintSpec validation error: {exc}"}

        result = solver.solve(self.snapshot, spec)
        self.last_spec = spec
        self.last_solver_result = result
        cap_warnings: list[str] = []
        for cap_key, cap_val in spec.custom_ad_caps.items():
            if ":" in cap_key:
                continue
            matching_opts = [
                o for o in self.snapshot.options
                if o.ad_id == cap_key and o.eligible and o.ad_source == "campaign"
            ]
            has_same_db_cap = any(
                o.caps.ad_max_usd is not None and abs(o.caps.ad_max_usd - cap_val) <= 0.01
                for o in matching_opts
            )
            restricted_others = [
                o.scope_id for o in matching_opts
                if o.caps.ad_max_usd is None or o.caps.ad_max_usd > cap_val + 0.01
            ]
            if has_same_db_cap and restricted_others:
                cap_warnings.append(
                    f"Bare ad_id '{cap_key}' in custom_ad_caps ({cap_val}) duplicates an existing single-scope DB ad_limit "
                    f"and unintentionally caps other eligible scope(s) {restricted_others}. "
                    f"Unless the request restricts '{cap_key}' in ALL scopes, remove '{cap_key}' from custom_ad_caps "
                    f"or key it as '{cap_key}:<scope_id>' and re-run run_allocator."
                )
        out_payload: dict[str, Any] = {
            "budget_usd": self.snapshot.request.budget_usd,
            "constraints_applied": spec.model_dump(),
            "solver_result": result.model_dump(),
        }
        if cap_warnings:
            out_payload["warnings"] = cap_warnings
        return out_payload

    def _prepare_draft(self, args: dict[str, Any]) -> tuple[PlannerDraft | None, str | None]:
        raw_draft = args.get("plan_draft") if "plan_draft" in args else args
        if not isinstance(raw_draft, dict):
            return None, "plan_draft must be a JSON object."

        payload = dict(raw_draft)
        # Coerce mechanical wrapper quirks (dict-keyed comparisons, stringified JSON elements) without relaxing extra="forbid".
        for list_field in ("creative_recommendations", "evidence_refs"):
            if isinstance(payload.get(list_field), list):
                coerced_list: list[Any] = []
                for item in payload[list_field]:
                    if isinstance(item, str):
                        try:
                            item = json.loads(item)
                        except json.JSONDecodeError:
                            pass
                    coerced_list.append(item)
                payload[list_field] = coerced_list
        raw_comps = payload.get("comparisons")
        if isinstance(raw_comps, (dict, list)):
            items = [raw_comps] if isinstance(raw_comps, dict) else list(raw_comps)
            flat_comps: list[Any] = []
            for item in items:
                if isinstance(item, str):
                    try:
                        item = json.loads(item)
                    except json.JSONDecodeError:
                        flat_comps.append(item)
                        continue
                if isinstance(item, dict) and "status" not in item and (("analyzed" in item) or ("proposed" in item)):
                    for st in ("analyzed", "proposed"):
                        sub = item.get(st)
                        if sub is None:
                            continue
                        sub_list = sub if isinstance(sub, list) else [sub]
                        for entry in sub_list:
                            if isinstance(entry, dict):
                                e_copy = dict(entry)
                                e_copy.setdefault("status", st)
                                flat_comps.append(e_copy)
                else:
                    flat_comps.append(item)
            payload["comparisons"] = flat_comps

        default_spec = ConstraintSpec()
        try:
            if "constraints" not in payload:
                if self.last_spec is not None:
                    payload["constraints"] = self.last_spec.model_dump()
            elif isinstance(payload.get("constraints"), dict):
                normalized = self._normalize_constraints_dict(payload["constraints"])
                candidate_spec = ConstraintSpec.model_validate(normalized)
                if (
                    self.last_spec is not None
                    and candidate_spec == default_spec
                    and self.last_spec != default_spec
                ):
                    payload["constraints"] = self.last_spec.model_dump()
                else:
                    payload["constraints"] = normalized

            draft = PlannerDraft.model_validate(payload)
        except ValidationError as exc:
            return None, f"PlannerDraft validation error: {exc}"

        if self.last_solver_result is None or self.last_spec != draft.constraints:
            self.last_spec = draft.constraints
            self.last_solver_result = solver.solve(self.snapshot, draft.constraints)

        return draft, None

    def _check_plan(self, args: dict[str, Any]) -> dict[str, Any]:
        draft, err = self._prepare_draft(args)
        if err or draft is None or self.last_solver_result is None:
            return {"ok": False, "errors": [err or "Failed to prepare draft."], "warnings": []}

        plan = assemble_plan(
            draft,
            self.snapshot,
            self.last_solver_result,
            dataset_dir=self.dataset_dir,
            include_analytics=False,
        )
        res = validators.check(
            plan,
            self.snapshot,
            strict_rationale_ids=False,
            spec=draft.constraints,
            dataset_dir=self.dataset_dir,
        )
        return {
            "ok": res.ok,
            "errors": res.errors,
            "warnings": res.warnings,
            "plan_preview": {
                "allocations": [a.model_dump() for a in plan.allocations],
                "unallocated_budget_usd": plan.unallocated_budget_usd,
                "comparisons": [c.model_dump(exclude_none=False) for c in plan.comparisons],
            },
        }

    def _submit_plan(self, args: dict[str, Any]) -> dict[str, Any]:
        draft, err = self._prepare_draft(args)
        if err or draft is None or self.last_solver_result is None:
            return {"accepted": False, "errors": [err or "Failed to prepare draft."], "warnings": []}

        plan = assemble_plan(
            draft,
            self.snapshot,
            self.last_solver_result,
            dataset_dir=self.dataset_dir,
            include_analytics=False,
        )
        res = validators.check(
            plan,
            self.snapshot,
            strict_rationale_ids=False,
            spec=draft.constraints,
            dataset_dir=self.dataset_dir,
        )
        if not res.ok:
            return {"accepted": False, "errors": res.errors, "warnings": res.warnings}

        self.submitted_draft = draft
        self.submitted_plan = plan
        return {
            "accepted": True,
            "errors": [],
            "warnings": res.warnings,
            "unallocated_budget_usd": plan.unallocated_budget_usd,
            "allocations_count": len(plan.allocations),
        }
