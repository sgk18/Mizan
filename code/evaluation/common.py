"""Shared evaluator data structures and trace/CSV parsing helpers."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Literal, Optional

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from mizan import validators
from mizan.schemas import (
    AllocationLine,
    ComparisonEntry,
    ConstraintSpec,
    CreativeRecommendation,
    DecisionMetricEntry,
    EvidenceRef,
    Plan,
    Trace,
)

VerdictLiteral = Literal["PASS", "WARN", "FAIL"]

_DEGRADED_MARKER = "[Deterministic fallback:"
_ID_SAFE_DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")


class LayerResult(BaseModel):
    """Evaluation outcome for one verification layer (evidence, reasoning, or decision)."""

    model_config = ConfigDict(extra="forbid")

    layer: Literal["evidence", "reasoning", "decision"]
    status: VerdictLiteral
    errors: list[str] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)
    checks_run: list[str] = Field(default_factory=list)
    details: dict[str, Any] = Field(default_factory=dict)


class CaseVerdict(BaseModel):
    """Unified three-layer evaluation verdict for one scored request."""

    model_config = ConfigDict(extra="forbid")

    case_id: str
    verdict: VerdictLiteral
    reasons: list[str] = Field(default_factory=list)
    steps_checked: list[str] = Field(default_factory=list)
    evidence: LayerResult
    reasoning: LayerResult
    decision: LayerResult
    degraded: bool = False
    judge: Optional[dict[str, Any]] = None


def combine_layer_status(errors: list[str], warnings: list[str]) -> VerdictLiteral:
    """Return FAIL if any errors, WARN if any warnings, else PASS."""
    if errors:
        return "FAIL"
    if warnings:
        return "WARN"
    return "PASS"


def combine_case_verdict(
    evidence: LayerResult,
    reasoning: LayerResult,
    decision: LayerResult,
    judge: dict[str, Any] | None = None,
) -> VerdictLiteral:
    """Combine three-layer statuses (and optional judge) into one case verdict."""
    statuses = [evidence.status, reasoning.status, decision.status]
    if "FAIL" in statuses:
        return "FAIL"
    if judge is not None and judge.get("coherent") is False:
        return "WARN"
    if "WARN" in statuses:
        return "WARN"
    return "PASS"


def load_trace(case_id: str, traces_dir: str | Path | None) -> tuple[Trace | None, str | None]:
    """Load `traces_dir/<case_id>.jsonl` into a Trace, returning (trace, error_msg)."""
    if traces_dir is None:
        return None, None
    path = Path(traces_dir) / f"{case_id}.jsonl"
    if not path.exists():
        return None, None
    try:
        lines = [ln.strip() for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]
        if not lines:
            return None, f"Trace file {path.name} is empty."
        payload = json.loads(lines[0])
        return Trace.model_validate(payload), None
    except (OSError, json.JSONDecodeError, ValidationError) as exc:
        return None, f"Malformed trace file {path.name}: {exc}"


def extract_spec_from_trace(trace: Trace | None) -> ConstraintSpec | None:
    """Extract the final ConstraintSpec passed to submit_plan / check_plan / run_allocator."""
    if trace is None:
        return None
    for step in reversed(trace.steps):
        if not isinstance(step, dict):
            continue
        tool = step.get("tool")
        if step.get("ok") is not True:
            continue
        raw_args = step.get("arguments")
        try:
            args = json.loads(raw_args) if isinstance(raw_args, str) else raw_args
        except (json.JSONDecodeError, TypeError):
            continue
        if not isinstance(args, dict):
            continue
        if tool in ("submit_plan", "check_plan"):
            draft = args.get("plan_draft")
            if isinstance(draft, dict) and isinstance(draft.get("constraints"), dict):
                try:
                    return ConstraintSpec.model_validate(draft["constraints"])
                except ValidationError:
                    continue
        elif tool == "run_allocator":
            raw_spec = args.get("constraints")
            if isinstance(raw_spec, dict):
                try:
                    return ConstraintSpec.model_validate(raw_spec)
                except ValidationError:
                    continue
    return None


def row_dict_to_plan(
    row: dict[str, str],
    trace: Trace | None = None,
) -> tuple[Plan | None, list[str]]:
    """Convert an output.csv row dictionary into a validated Plan object."""
    csv_res = validators.validate_csv_row(row)
    if not csv_res.ok:
        return None, list(csv_res.errors)

    cid = (row.get("case_id") or "").strip()
    try:
        allocs = [
            AllocationLine.model_validate(x)
            for x in json.loads(row["allocations_json"])
        ]
        dms = [
            DecisionMetricEntry.model_validate(x)
            for x in json.loads(row["decision_metrics_json"])
        ]
        crs = [
            CreativeRecommendation.model_validate(x)
            for x in json.loads(row["creative_recommendations_json"])
        ]
        comps = [
            ComparisonEntry.model_validate(x)
            for x in json.loads(row["comparisons_json"])
        ]
        refs = [
            EvidenceRef.model_validate(x)
            for x in json.loads(row["evidence_refs_json"])
        ]
        unalloc = float(row["unallocated_budget_usd"])
    except (json.JSONDecodeError, ValidationError, ValueError, TypeError) as exc:
        return None, [f"[{cid}] Failed to parse output row into Plan: {exc}"]

    rationale = row.get("rationale") or ""
    degraded = (bool(trace.degraded) if trace is not None else False) or (_DEGRADED_MARKER in rationale)
    degraded_reason = trace.degraded_reason if trace is not None else None
    if degraded and not degraded_reason and _DEGRADED_MARKER in rationale:
        degraded_reason = rationale.split(_DEGRADED_MARKER, 1)[1].rstrip("]").strip()

    plan = Plan(
        case_id=cid,
        allocations=allocs,
        unallocated_budget_usd=unalloc,
        decision_metrics=dms,
        creative_recommendations=crs,
        comparisons=comps,
        evidence_refs=refs,
        rationale=rationale,
        degraded=degraded,
        degraded_reason=degraded_reason,
    )
    return plan, []


def is_iso_date(val: Any) -> bool:
    """Return True if val looks like YYYY-MM-DD."""
    return isinstance(val, str) and bool(_ID_SAFE_DATE_RE.match(val.strip()))
