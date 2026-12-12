"""Deterministic hard-constraint and schema validators shared by agent and evaluator."""

from __future__ import annotations

from dataclasses import dataclass, field

from mizan.schemas import Plan, Snapshot


@dataclass
class ValidationResult:
    ok: bool
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)


def check(plan: Plan, snapshot: Snapshot) -> ValidationResult:
    """Run all hard-constraint checks on a Plan against its Snapshot. Implemented by Team 5."""
    raise NotImplementedError("Team 5 implements mizan/validators.py")
