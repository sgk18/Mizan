"""Constraint-respecting MILP allocator using scipy.optimize.milp."""

from __future__ import annotations

from mizan.schemas import ConstraintSpec, Snapshot, SolverResult


def solve(snapshot: Snapshot, spec: ConstraintSpec | None = None) -> SolverResult:
    """Solve for optimal whole-dollar spend allocation. Implemented by Team 2."""
    raise NotImplementedError("Team 2 implements mizan/solver.py")
