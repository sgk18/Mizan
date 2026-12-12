"""VLM structured creative descriptions, content-hash cache, inspect_creative, language_check."""

from __future__ import annotations

from typing import Optional

from mizan.schemas import CreativeDescription


def inspect_creative(
    ad_id: str,
    question: str,
    start_ms: Optional[int] = None,
    end_ms: Optional[int] = None,
) -> dict:
    """Inspect creative observations for `ad_id`. Implemented by Team 3."""
    raise NotImplementedError("Team 3 implements mizan/creative/describe.py")


def language_check(ad_id: str, scope_id: str) -> dict:
    """Compare ad copy language against scope language. Implemented by Team 3."""
    raise NotImplementedError("Team 3 implements mizan/creative/describe.py")
