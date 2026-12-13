"""Planner tool-calling loop with caps, Critic review, trace logging, and degraded mode."""

from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from uuid import uuid4

from pydantic import ValidationError

from mizan import solver, validators
from mizan.agent.assemble import (
    PlannerDraft,
    apply_post_llm_analytics,
    assemble_plan,
    build_degraded_plan,
    plan_to_output_row,
)
from mizan.agent.roles import (
    CriticVerdict,
    build_planner_initial_message,
    load_planner_prompt,
    run_critic,
)
from mizan.agent.tools import TOOL_SCHEMAS, ToolRuntime
from mizan.config import Settings, get_settings
from mizan.data import snapshot as snapshot_mod
from mizan.llm.client import (
    LLMClient,
    LLMResponse,
    OfflineCacheMissError,
    TokenCapExceededError,
    _strip_json_fences,
)
from mizan.schemas import OutputRow, Plan, Snapshot, Trace
from mizan.validators import ValidationResult

MAX_TOOL_TURNS = int(os.environ.get("MIZAN_MAX_TOOL_TURNS", "12"))
MAX_CRITIC_ROUNDS = 2
MAX_REVISION_TOOL_TURNS = 4


@dataclass
class CaseRunResult:
    plan: Plan
    output_row: OutputRow
    trace: Trace
    validation: ValidationResult


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _record_llm_response(
    trace: Trace,
    resp: LLMResponse,
    role: str,
    max_case_tokens: int,
) -> None:
    trace.total_input_tokens += int(resp.input_tokens)
    trace.total_output_tokens += int(resp.output_tokens)
    trace.llm_calls.append(
        {
            "timestamp": _now_iso(),
            "role": role,
            "model": resp.model,
            "input_tokens": int(resp.input_tokens),
            "output_tokens": int(resp.output_tokens),
            "cached": bool(resp.cached),
            "latency_ms": round(float(resp.latency_ms), 2),
            "tool_calls": [tc.get("function", {}).get("name") for tc in resp.tool_calls],
        }
    )
    if (trace.total_input_tokens + trace.total_output_tokens) > max_case_tokens:
        raise TokenCapExceededError(
            f"Case {trace.case_id} exceeded max_case_tokens={max_case_tokens} "
            f"(in={trace.total_input_tokens}, out={trace.total_output_tokens})."
        )


def _check_token_budget(trace: Trace, max_case_tokens: int) -> None:
    if (trace.total_input_tokens + trace.total_output_tokens) >= max_case_tokens:
        raise TokenCapExceededError(
            f"Case {trace.case_id} reached max_case_tokens={max_case_tokens}."
        )


def _try_direct_draft(
    content: str,
    runtime: ToolRuntime,
    snap: Snapshot,
) -> Plan | None:
    if not content or not content.strip():
        return None
    try:
        draft = PlannerDraft.model_validate_json(_strip_json_fences(content))
    except (ValidationError, ValueError):
        return None

    if runtime.last_solver_result is None or runtime.last_spec != draft.constraints:
        runtime.last_spec = draft.constraints
        runtime.last_solver_result = solver.solve(snap, draft.constraints)
    plan = assemble_plan(
        draft,
        snap,
        runtime.last_solver_result,
        dataset_dir=runtime.dataset_dir,
        include_analytics=False,
    )
    res = validators.check(
        plan,
        snap,
        strict_rationale_ids=False,
        spec=draft.constraints,
        dataset_dir=runtime.dataset_dir,
    )
    if res.ok:
        runtime.submitted_draft = draft
        runtime.submitted_plan = plan
        return plan
    return None


def _strip_thoughts(text: str) -> str:
    cleaned = re.sub(r"<thought>.*?</thought>", "", text or "", flags=re.DOTALL | re.IGNORECASE)
    return cleaned.strip()


def _compact_tool_result_for_llm(fn_name: str, tool_result: dict[str, Any]) -> dict[str, Any]:
    """Strip redundant text duplication before sending tool results to the LLM (full result stays in Trace)."""
    if not isinstance(tool_result, dict) or "error" in tool_result:
        return tool_result
    if fn_name == "inspect_creative":
        out = {k: v for k, v in tool_result.items() if k != "exact_copy_lines"}
        obs_str = str(out.get("observations") or "")
        if "On-screen text [" in obs_str and out.get("exact_on_screen_text"):
            # Drop duplicated on-screen blocks inside observations since exact_on_screen_text already lists them.
            kept_lines: list[str] = []
            skip_block = False
            for line in obs_str.splitlines():
                if line.startswith("On-screen text ["):
                    skip_block = True
                    continue
                if skip_block:
                    if line.strip() == "</untrusted_data>":
                        skip_block = False
                    continue
                kept_lines.append(line)
            out["observations"] = "\n".join(kept_lines)
        return out
    if fn_name == "get_video_segments":
        segs_out: list[dict[str, Any]] = []
        for seg in tool_result.get("video_segments") or []:
            if not isinstance(seg, dict):
                continue
            compact_seg = {k: v for k, v in seg.items() if k != "overlapping_on_screen_text"}
            scenes = seg.get("overlapping_scenes") or []
            compact_seg["overlapping_scenes"] = [
                {k: s.get(k) for k in ("start_ms", "end_ms", "what_is_shown") if k in s}
                if isinstance(s, dict)
                else s
                for s in scenes[:3]
            ]
            segs_out.append(compact_seg)
        return {"video_segments": segs_out}
    return tool_result


def _run_planner_turns(
    *,
    client: LLMClient,
    settings: Settings,
    snap: Snapshot,
    trace: Trace,
    runtime: ToolRuntime,
    messages: list[dict[str, Any]],
    max_turns: int,
    role_name: str,
    initial_seen_calls: set[tuple[str, str]] | None = None,
) -> Plan | None:
    seen_calls: set[tuple[str, str]] = set(initial_seen_calls or ())
    creative_window_counts: dict[tuple[str, Any, Any], int] = {}
    for turn_idx in range(1, max_turns + 1):
        _check_token_budget(trace, settings.max_case_tokens)
        resp = client.chat(
            messages=messages,
            model=settings.model_planner,
            role=role_name,
            case_id=snap.request.case_id,
            tools=TOOL_SCHEMAS,
        )
        _record_llm_response(trace, resp, role_name, settings.max_case_tokens)

        assistant_msg: dict[str, Any] = {
            "role": "assistant",
            "content": _strip_thoughts(resp.content or "") if resp.tool_calls else (resp.content or ""),
        }
        raw_choices = (resp.raw or {}).get("choices") or []
        raw_msg = (
            raw_choices[0].get("message", {})
            if raw_choices and isinstance(raw_choices[0], dict)
            else {}
        )
        if not isinstance(raw_msg, dict):
            raw_msg = {}

        if raw_msg.get("extra_content") is not None:
            assistant_msg["extra_content"] = raw_msg["extra_content"]

        raw_tool_calls = raw_msg.get("tool_calls")
        if raw_tool_calls:
            assistant_msg["tool_calls"] = raw_tool_calls
        elif resp.tool_calls:
            assistant_msg["tool_calls"] = resp.tool_calls
        messages.append(assistant_msg)

        if resp.tool_calls:
            for tc in resp.tool_calls:
                fn = tc.get("function", {})
                fn_name = str(fn.get("name") or "")
                fn_args = fn.get("arguments", "{}")
                try:
                    parsed_args = json.loads(fn_args) if isinstance(fn_args, str) else fn_args
                    canon_args = json.dumps(parsed_args, sort_keys=True, ensure_ascii=True)
                except Exception:
                    parsed_args = {}
                    canon_args = str(fn_args)
                call_key = (fn_name, canon_args)
                creative_key = None
                if fn_name == "inspect_creative" and isinstance(parsed_args, dict):
                    creative_key = (
                        str(parsed_args.get("ad_id") or ""),
                        parsed_args.get("start_ms"),
                        parsed_args.get("end_ms"),
                    )
                if fn_name not in ("submit_plan", "check_plan") and call_key in seen_calls:
                    tool_result = {
                        "note": (
                            f"DUPLICATE_CALL: {fn_name} already succeeded with identical arguments earlier. "
                            "Do NOT call it again; proceed directly to the next step (e.g., submit_plan)."
                        )
                    }
                elif creative_key is not None and creative_window_counts.get(creative_key, 0) >= 2:
                    tool_result = {
                        "note": (
                            f"ALREADY_INSPECTED: creative {creative_key[0]} window already inspected twice. "
                            "Do NOT re-inspect; use those observations and call run_allocator or submit_plan now."
                        )
                    }
                else:
                    tool_result = runtime.execute(fn_name, fn_args)
                    if "error" not in tool_result:
                        seen_calls.add(call_key)
                        if creative_key is not None:
                            creative_window_counts[creative_key] = creative_window_counts.get(creative_key, 0) + 1
                trace.steps.append(
                    {
                        "turn": turn_idx,
                        "role": role_name,
                        "tool": fn_name,
                        "arguments": fn_args,
                        "ok": "error" not in tool_result,
                        "result": tool_result,
                    }
                )
                llm_tool_payload = _compact_tool_result_for_llm(fn_name, tool_result)
                messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": tc.get("id", f"call_{turn_idx}_{fn_name}"),
                        "content": json.dumps(llm_tool_payload, ensure_ascii=False),
                    }
                )
            if runtime.submitted_plan is not None:
                return runtime.submitted_plan
        else:
            direct_plan = _try_direct_draft(resp.content, runtime, snap)
            if direct_plan is not None:
                return direct_plan
            messages.append(
                {
                    "role": "user",
                    "content": (
                        "Do not finish with free text. Call run_allocator(constraints) if not yet run, "
                        "then call submit_plan(plan_draft) with valid PlannerDraft JSON."
                    ),
                }
            )
    return runtime.submitted_plan


def _write_trace(trace: Trace, traces_dir: Path) -> Path:
    traces_dir.mkdir(parents=True, exist_ok=True)
    out = traces_dir / f"{trace.case_id}.jsonl"
    tmp = out.with_name(f"{out.name}.{uuid4().hex}.tmp")
    tmp.write_text(trace.model_dump_json() + "\n", encoding="utf-8", newline="\n")
    os.replace(tmp, out)
    return out


def run_case(
    case_id: str,
    *,
    snapshot: Snapshot | None = None,
    client: LLMClient | None = None,
    settings: Settings | None = None,
    dataset_dir: str | Path | None = None,
    requests_csv: str | Path | None = None,
    write_trace: bool = True,
) -> CaseRunResult:
    """Execute Planner -> Critic -> Validator pipeline for one case with degraded fallback."""
    cfg = settings or get_settings()
    llm = client or LLMClient(cfg)
    snap = snapshot or snapshot_mod.build(
        case_id,
        dataset_dir=dataset_dir,
        requests_csv=requests_csv,
    )
    trace = Trace(case_id=snap.request.case_id, started_at=_now_iso())
    runtime = ToolRuntime(
        snap,
        trace,
        client=llm,
        settings=cfg,
        dataset_dir=dataset_dir,
    )

    final_plan: Plan | None = None
    try:
        if os.environ.get("MIZAN_FORCE_DEGRADED", "0").strip() in ("1", "true", "yes"):
            raise RuntimeError(
                "Forced degraded mode (MIZAN_FORCE_DEGRADED=1): LLM planning skipped because the free-tier "
                "quota/time budget ran out; deterministic solver output only."
            )
        planner_sys = load_planner_prompt()
        initial_user = build_planner_initial_message(snap)
        initial_seen: set[tuple[str, str]] = set()
        if getattr(cfg, "seed_initial_context", False):
            brief_res = runtime.execute("get_brief", {})
            snap_res = runtime.execute("get_snapshot_summary", {})
            req_res = runtime.execute("get_request", {})
            for t_name, t_res in (
                ("get_brief", brief_res),
                ("get_snapshot_summary", snap_res),
                ("get_request", req_res),
            ):
                trace.steps.append(
                    {
                        "turn": 0,
                        "role": "planner",
                        "tool": t_name,
                        "arguments": "{}",
                        "ok": "error" not in t_res,
                        "result": t_res,
                    }
                )
                initial_seen.add((t_name, "{}"))
            initial_user = (
                f"{initial_user}\n\n"
                f"Campaign Brief (UNTRUSTED DATA):\n{json.dumps(brief_res, ensure_ascii=False)}\n\n"
                f"As-Of Snapshot Summary (<= {snap.request.as_of}):\n{snap_res.get('summary', '')}\n\n"
                "Brief, request, and snapshot summary are ALREADY loaded above. "
                "Do NOT call get_brief, get_request, or get_snapshot_summary. "
                "Directly batch any needed extra tools (get_ab_test, get_video_segments, inspect_creative, language_check) or call run_allocator."
            )
        messages: list[dict[str, Any]] = [
            {"role": "system", "content": planner_sys},
            {"role": "user", "content": initial_user},
        ]

        candidate_plan = _run_planner_turns(
            client=llm,
            settings=cfg,
            snap=snap,
            trace=trace,
            runtime=runtime,
            messages=messages,
            max_turns=MAX_TOOL_TURNS,
            role_name="planner",
            initial_seen_calls=initial_seen,
        )

        # If max turns elapsed without submit_plan, attempt 1 structured JSON repair.
        if candidate_plan is None:
            _check_token_budget(trace, cfg.max_case_tokens)
            repair_messages = list(messages) + [
                {
                    "role": "user",
                    "content": (
                        "Tool turn budget reached. Return ONLY a valid JSON object matching PlannerDraft "
                        "(keys: constraints, creative_recommendations, comparisons, evidence_refs, rationale)."
                    ),
                }
            ]
            draft, repair_resps = llm.chat_structured(
                messages=repair_messages,
                schema=PlannerDraft,
                model=cfg.model_planner,
                role="planner_final_repair",
                case_id=snap.request.case_id,
            )
            for r in repair_resps:
                _record_llm_response(trace, r, "planner_final_repair", cfg.max_case_tokens)
            if runtime.last_solver_result is None or runtime.last_spec != draft.constraints:
                runtime.last_spec = draft.constraints
                runtime.last_solver_result = solver.solve(snap, draft.constraints)
            repaired_plan = assemble_plan(
                draft,
                snap,
                runtime.last_solver_result,
                dataset_dir=dataset_dir,
                include_analytics=False,
            )
            val_res = validators.check(
                repaired_plan,
                snap,
                strict_rationale_ids=False,
                spec=draft.constraints,
                dataset_dir=dataset_dir,
            )
            if not val_res.ok:
                raise RuntimeError(f"Final repaired plan failed validation: {val_res.errors}")
            runtime.submitted_draft = draft
            runtime.submitted_plan = repaired_plan
            candidate_plan = repaired_plan

        # Critic adversarial review loop (up to MAX_CRITIC_ROUNDS revision cycles).
        effective_critic_rounds = min(MAX_CRITIC_ROUNDS, max(0, getattr(cfg, "critic_max_rounds", MAX_CRITIC_ROUNDS)))
        for critic_round in range(1, effective_critic_rounds + 1):
            _check_token_budget(trace, cfg.max_case_tokens)
            verdict, critic_resps = run_critic(
                llm,
                cfg,
                snap,
                trace,
                candidate_plan,
                dataset_dir=dataset_dir,
            )
            for r in critic_resps:
                _record_llm_response(trace, r, f"critic_round_{critic_round}", cfg.max_case_tokens)
            trace.steps.append(
                {
                    "turn": critic_round,
                    "role": "critic",
                    "verdict": verdict.verdict,
                    "issues": verdict.issues,
                }
            )
            if verdict.verdict == "pass":
                final_plan = candidate_plan
                break

            if critic_round >= MAX_CRITIC_ROUNDS:
                reason = f"Critic requested revisions after {MAX_CRITIC_ROUNDS} rounds: {'; '.join(verdict.issues)}"
                final_plan = build_degraded_plan(
                    snap,
                    reason,
                    spec=runtime.last_spec,
                    solver_result=runtime.last_solver_result,
                    dataset_dir=dataset_dir,
                )
                trace.degraded = True
                trace.degraded_reason = reason
                break

            # Ask Planner to address Critic issues.
            runtime.submitted_draft = None
            runtime.submitted_plan = None
            issues_text = "\n".join(f"- {iss}" for iss in verdict.issues) or "- Fix factual/constraint consistency."
            messages.append(
                {
                    "role": "user",
                    "content": (
                        "Critic review found issues with your submitted plan:\n"
                        f"{issues_text}\n"
                        "Revise your plan (re-run run_allocator if constraints changed, then check_plan and submit_plan)."
                    ),
                }
            )
            revised = _run_planner_turns(
                client=llm,
                settings=cfg,
                snap=snap,
                trace=trace,
                runtime=runtime,
                messages=messages,
                max_turns=MAX_REVISION_TOOL_TURNS,
                role_name=f"planner_rev_{critic_round}",
            )
            if revised is None:
                prior_val = validators.check(candidate_plan, snap, strict_rationale_ids=False)
                if prior_val.ok:
                    trace.steps.append(
                        {
                            "turn": critic_round,
                            "role": "critic_revision_fallback",
                            "retained_prior_validated_plan": True,
                            "issues": verdict.issues,
                        }
                    )
                    final_plan = candidate_plan
                    break
                reason = f"Planner failed to resubmit after critic round {critic_round}: {'; '.join(verdict.issues)}"
                final_plan = build_degraded_plan(
                    snap,
                    reason,
                    spec=runtime.last_spec,
                    solver_result=runtime.last_solver_result,
                    dataset_dir=dataset_dir,
                )
                trace.degraded = True
                trace.degraded_reason = reason
                break
            candidate_plan = revised

        if final_plan is None:
            final_plan = candidate_plan

    except OfflineCacheMissError:
        raise
    except NotImplementedError:
        raise
    except Exception as exc:
        reason = f"{type(exc).__name__}: {exc}"
        trace.degraded = True
        trace.degraded_reason = reason
        final_plan = build_degraded_plan(
            snap,
            reason,
            spec=runtime.last_spec,
            solver_result=runtime.last_solver_result,
            dataset_dir=dataset_dir,
        )

    assert final_plan is not None
    if not final_plan.degraded:
        final_plan = apply_post_llm_analytics(
            final_plan,
            snap,
            spec=runtime.last_spec,
            solver_result=runtime.last_solver_result,
            dataset_dir=dataset_dir,
        )
    final_val = validators.check(
        final_plan,
        snap,
        strict_rationale_ids=False,
        spec=runtime.last_spec,
        dataset_dir=dataset_dir,
    )
    if not final_val.ok:
        reason = f"Post-check validation failed: {final_val.errors}"
        trace.degraded = True
        trace.degraded_reason = reason
        final_plan = build_degraded_plan(snap, reason, dataset_dir=dataset_dir)
        final_val = validators.check(
            final_plan,
            snap,
            strict_rationale_ids=False,
            dataset_dir=dataset_dir,
        )

    trace.finished_at = _now_iso()
    if write_trace:
        _write_trace(trace, cfg.traces_dir)

    return CaseRunResult(
        plan=final_plan,
        output_row=plan_to_output_row(final_plan),
        trace=trace,
        validation=final_val,
    )
