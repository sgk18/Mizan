"""As-of snapshot reconstruction, delivery pooling, and status labeling."""

from __future__ import annotations

from pathlib import Path

from mizan.schemas import Snapshot


def build(case_id: str, dataset_dir: str | Path | None = None) -> Snapshot:
    """Build an as-of Snapshot for `case_id`. Implemented by Team 1."""
    raise NotImplementedError("Team 1 implements mizan/data/snapshot.py")


def describe_snapshot(case_id: str, dataset_dir: str | Path | None = None) -> str:
    """Return a compact human/LLM-readable table summarizing the snapshot."""
    raise NotImplementedError("Team 1 implements mizan/data/snapshot.py")
