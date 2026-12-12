"""Campaign brief parser for dataset/campaign_briefs/*.md."""

from __future__ import annotations

from pathlib import Path

from mizan.schemas import Brief


def load_brief(campaign_id: str, dataset_dir: str | Path | None = None) -> Brief | None:
    """Load and parse the brief for `campaign_id`. Implemented by Team 1."""
    raise NotImplementedError("Team 1 implements mizan/data/briefs.py")
