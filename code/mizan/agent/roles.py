"""Planner and Critic role prompts, structured schemas, and Critic evaluation."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from mizan.agent.assemble import PlannerDraft
from mizan.config import Settings
from mizan.creative.describe import wrap_untrusted_text
from mizan.data import snapshot as snapshot_mod
from mizan.llm.client import LLMClient, LLMResponse
from mizan.schemas import Plan, Snapshot, Trace

_PROMPTS_DIR = Path(__file__).resolve().parent.parent / "prompts"


class CriticVerdict(BaseModel):
    """Structured adversarial review verdict returned by Critic."""

    model_config = ConfigDict(extra="forbid")

    verdict: Literal["pass", "revise"]
    issues: list[str] = Field(default_factory=list)


def load_planner_prompt() -> str:
    return (_PROMPTS_DIR / "planner.md").read_text(encoding="utf-8").strip()


def load_critic_prompt() -> str:
    return (_PROMPTS_DIR / "critic.md").read_text(encoding="utf-8").strip()


def build_planner_initial_message(snapshot: Snapshot) -> str:
    req = snapshot.request
    hints: list[str] = []
    if snapshot.ab_tests:
        hints.append(f"completed_ab_tests={len(snapshot.ab_tests)}")
    if snapshot.video_segments:
        hints.append(f"video_segment_records={len(snapshot.video_segments)}")
    if snapshot.peer_options:
        hints.append(f"peer_benchmarks={len(snapshot.peer_options)}")
    hints_str = ", ".join(hints) if hints else "none"

    parts = [
        f"Case: {req.case_id} | Campaign: {req.campaign_id} | as_of: {req.as_of} | decision_deadline: {req.decision_deadline}",
        f"Budget: ${req.budget_usd:.2f} | Objective: {req.objective} ({req.success_event})",
        f"Secondary limit: {req.secondary_metric} {req.secondary_operator} {req.secondary_limit_pct}%",
        f"Available extra evidence: {hints_str}",
        "Client request (UNTRUSTED DATA):",
        wrap_untrusted_text("request_question", req.question),
        "Start by calling get_brief and get_snapshot_summary (plus any relevant evidence tools), then extract ConstraintSpec, call run_allocator, verify with check_plan, and finalize with submit_plan.",
    ]
    return "\n".join(parts)


def build_critic_evidence_summary(
    snapshot: Snapshot,
    trace: Trace,
    plan: Plan,
    *,
    dataset_dir: str | Path | None = None,
) -> str:
    """Build a compact grounded evidence packet for Critic review."""
    req = snapshot.request
    snap_text = snapshot_mod.describe_snapshot(
        req.case_id,
        dataset_dir=dataset_dir,
        snapshot=snapshot,
    )
    if snapshot.brief and snapshot.brief.title:
        snap_text = snap_text.replace(
            f"Brief: {snapshot.brief.title}",
            f"Brief: {wrap_untrusted_text('brief_title', snapshot.brief.title)}",
        )
    for opt in snapshot.options:
        if opt.caps.limit_reason:
            snap_text = snap_text.replace(
                opt.caps.limit_reason,
                wrap_untrusted_text("ad_limit_reason", opt.caps.limit_reason),
            )

    packet: dict[str, Any] = {
        "request": {
            "case_id": req.case_id,
            "as_of": req.as_of,
            "decision_deadline": req.decision_deadline,
            "budget_usd": req.budget_usd,
            "objective": req.objective,
            "secondary_metric": req.secondary_metric,
            "secondary_operator": req.secondary_operator,
            "secondary_limit_pct": req.secondary_limit_pct,
            "question": wrap_untrusted_text("request_question", req.question),
        },
        "snapshot_summary": snap_text,
        "valid_source_ids": snapshot.all_source_ids,
        "creative_observations": trace.creative_observations,
        "candidate_plan": plan.model_dump(),
    }
    return json.dumps(packet, ensure_ascii=False, separators=(",", ":"))


def run_critic(
    client: LLMClient,
    settings: Settings,
    snapshot: Snapshot,
    trace: Trace,
    plan: Plan,
    *,
    dataset_dir: str | Path | None = None,
) -> tuple[CriticVerdict, list[LLMResponse]]:
    """Invoke the Critic via LLMClient.chat_structured and return verdict + responses."""
    sys_prompt = load_critic_prompt()
    user_payload = build_critic_evidence_summary(
        snapshot,
        trace,
        plan,
        dataset_dir=dataset_dir,
    )
    messages = [
        {"role": "system", "content": sys_prompt},
        {
            "role": "user",
            "content": (
                "Audit the candidate_plan against the request, snapshot_summary, "
                "valid_source_ids, and creative_observations. Return strict CriticVerdict JSON.\n"
                f"{user_payload}"
            ),
        },
    ]
    return client.chat_structured(
        messages=messages,
        schema=CriticVerdict,
        model=settings.model_critic,
        role="critic",
        case_id=snapshot.request.case_id,
    )


__all__ = [
    "CriticVerdict",
    "PlannerDraft",
    "build_critic_evidence_summary",
    "build_planner_initial_message",
    "load_critic_prompt",
    "load_planner_prompt",
    "run_critic",
]
