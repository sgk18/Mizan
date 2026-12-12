"""Campaign brief parser for dataset/campaign_briefs/*.md."""

from __future__ import annotations

import re
from pathlib import Path

from mizan.config import resolve_dataset_dir
from mizan.schemas import Brief

_BRIEF_CACHE: dict[Path, dict[str, Brief]] = {}

_CAMPAIGN_ID_RE = re.compile(r"\*\*Campaign ID\*\*\s+`([^`]+)`")
_PRIMARY_METRIC_RE = re.compile(r"\*\*Primary metric\*\*\s+(.+)")
_QUALIFYING_OUTCOME_RE = re.compile(r"\*\*Qualifying outcome\*\*\s+(.+)")
_TOTAL_BUDGET_RE = re.compile(r"\*\*Total budget\*\*\s+USD\s+([0-9]+(?:\.[0-9]+)?)", re.IGNORECASE)
_TESTING_ALLOWANCE_RE = re.compile(
    r"\*\*Testing allowance\*\*[^\d]*USD\s+([0-9]+(?:\.[0-9]+)?)", re.IGNORECASE
)
_DECISION_DEADLINE_RE = re.compile(r"\*\*Decision deadline\*\*\s+(.+)")


def _extract_section(text: str, heading: str) -> str:
    pattern = re.compile(
        rf"^##\s+{re.escape(heading)}\s*\n(.*?)(?=^##\s|\Z)",
        re.MULTILINE | re.DOTALL,
    )
    match = pattern.search(text)
    if not match:
        return ""
    lines = [line.strip() for line in match.group(1).strip().splitlines() if line.strip()]
    return " ".join(lines)


def _extract_audience(about_text: str) -> str:
    """Extract audience-specific sentence if multi-sentence, else return full about text."""
    if not about_text:
        return ""
    sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+", about_text) if s.strip()]
    for sent in sentences:
        low = sent.lower()
        if any(kw in low for kw in ("target", "audience", "eligible", "shopper", "buyer", "owner", "team", "developer", "customer", "household", "marketer", "builder", "fan")):
            return sent
    return about_text


def parse_brief_file(path: Path) -> Brief:
    """Parse a single campaign brief markdown file into a Brief."""
    text = path.read_text(encoding="utf-8")
    title = ""
    for line in text.splitlines():
        stripped = line.strip()
        if stripped.startswith("# "):
            title = stripped[2:].strip()
            break

    cid_m = _CAMPAIGN_ID_RE.search(text)
    if not cid_m:
        raise ValueError(f"Missing Campaign ID in brief: {path}")
    campaign_id = cid_m.group(1).strip()

    about_text = _extract_section(text, "What the campaign is about")
    pm_m = _PRIMARY_METRIC_RE.search(text)
    qo_m = _QUALIFYING_OUTCOME_RE.search(text)
    tb_m = _TOTAL_BUDGET_RE.search(text)
    ta_m = _TESTING_ALLOWANCE_RE.search(text)
    dd_m = _DECISION_DEADLINE_RE.search(text)

    if not pm_m or not qo_m or not tb_m or not dd_m:
        raise ValueError(f"Incomplete brief fields in {path}")

    return Brief(
        campaign_id=campaign_id,
        title=title,
        goal=about_text,
        audience=_extract_audience(about_text),
        primary_metric_desc=pm_m.group(1).strip(),
        qualifying_outcome_desc=qo_m.group(1).strip(),
        total_budget_usd=float(tb_m.group(1)),
        testing_allowance_usd=float(ta_m.group(1)) if ta_m else None,
        decision_deadline_text=dd_m.group(1).strip(),
    )


def load_all_briefs(dataset_dir: str | Path | None = None) -> dict[str, Brief]:
    """Load and cache all campaign briefs keyed by campaign_id."""
    base = resolve_dataset_dir(dataset_dir)
    if base in _BRIEF_CACHE:
        return _BRIEF_CACHE[base]

    briefs_dir = base / "campaign_briefs"
    result: dict[str, Brief] = {}
    if briefs_dir.exists():
        for md_path in sorted(briefs_dir.glob("*.md")):
            brief = parse_brief_file(md_path)
            result[brief.campaign_id] = brief
    _BRIEF_CACHE[base] = result
    return result


def load_brief(campaign_id: str, dataset_dir: str | Path | None = None) -> Brief | None:
    """Load and parse the brief for `campaign_id`."""
    return load_all_briefs(dataset_dir=dataset_dir).get(campaign_id)
