"""Token usage and cost analysis report generator reading usage.jsonl."""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

try:
    from main import MODEL_PRICING_PER_1M, _model_rates_per_1m
except ImportError:
    MODEL_PRICING_PER_1M: dict[str, tuple[float, float]] = {
        "gemini-3.5-flash": (0.15, 0.60),
        "gemini-3.5-flash-lite": (0.075, 0.30),
        "gemini-3.1-flash-lite": (0.075, 0.30),
        "gemini-3.1-flash-lite-preview": (0.075, 0.30),
        "gemini-3-flash-preview": (0.15, 0.60),
        "gemini-3.7-flash": (0.15, 0.60),
        "gemini-4-hydrogen": (0.15, 0.60),
        "gemma-4-26b-a4b-it": (0.075, 0.30),
        "gemma-4-31b-it": (0.075, 0.30),
    }

    def _model_rates_per_1m(model_name: str) -> tuple[float, float]:
        low = (model_name or "").strip().lower()
        if low in MODEL_PRICING_PER_1M:
            return MODEL_PRICING_PER_1M[low]
        if "lite" in low:
            return (0.075, 0.30)
        return (0.15, 0.60)


class ModelUsageStats(BaseModel):
    model_config = ConfigDict(extra="forbid")

    provider: str
    model: str
    total_calls: int = 0
    uncached_calls: int = 0
    cached_calls: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    uncached_input_tokens: int = 0
    uncached_output_tokens: int = 0
    estimated_uncached_cost_usd: float = 0.0
    estimated_all_calls_cost_usd: float = 0.0


class UsageSummary(BaseModel):
    model_config = ConfigDict(extra="forbid")

    usage_path: str
    request_count: int
    providers: list[str] = Field(default_factory=list)
    models: list[str] = Field(default_factory=list)
    total_calls: int = 0
    uncached_calls: int = 0
    cached_calls: int = 0
    total_input_tokens: int = 0
    total_output_tokens: int = 0
    total_tokens: int = 0
    uncached_input_tokens: int = 0
    uncached_output_tokens: int = 0
    uncached_total_tokens: int = 0
    avg_tokens_per_request: float = 0.0
    avg_uncached_tokens_per_request: float = 0.0
    estimated_total_cost_usd: float = 0.0
    estimated_cost_per_request_usd: float = 0.0
    estimated_all_calls_cost_usd: float = 0.0
    per_model: list[ModelUsageStats] = Field(default_factory=list)
    per_role: dict[str, dict[str, int]] = Field(default_factory=dict)


def build_usage_summary(
    usage_jsonl_path: str | Path,
    *,
    request_count: int | None = None,
    since_iso: str | None = None,
    case_ids: set[str] | None = None,
    include_unscoped_calls: bool = True,
) -> UsageSummary:
    """Aggregate usage.jsonl into per-model, per-role, and per-request token & cost totals."""
    path = Path(usage_jsonl_path)
    entries: list[dict[str, Any]] = []
    if path.exists():
        for raw_line in path.read_text(encoding="utf-8").splitlines():
            line = raw_line.strip()
            if not line:
                continue
            try:
                item = json.loads(line)
            except json.JSONDecodeError:
                continue
            ts = str(item.get("timestamp") or "")
            if since_iso and ts and ts < since_iso:
                continue
            cid = item.get("case_id")
            if case_ids is not None:
                if cid is None:
                    if not include_unscoped_calls:
                        continue
                elif str(cid) not in case_ids:
                    continue
            entries.append(item)

    observed_case_ids = {str(e["case_id"]) for e in entries if e.get("case_id")}
    denom_requests = request_count if (request_count is not None and request_count > 0) else max(1, len(observed_case_ids))

    by_pm: dict[tuple[str, str], ModelUsageStats] = {}
    by_role: dict[str, dict[str, int]] = defaultdict(
        lambda: {"calls": 0, "input_tokens": 0, "output_tokens": 0}
    )

    for e in entries:
        provider = str(e.get("provider") or "unknown")
        model = str(e.get("model") or "unknown")
        role = str(e.get("role") or "unknown")
        cached = bool(e.get("cached", False))
        in_tok = int(e.get("input_tokens") or 0)
        out_tok = int(e.get("output_tokens") or 0)
        in_rate, out_rate = _model_rates_per_1m(model)
        call_cost = (in_tok * in_rate + out_tok * out_rate) / 1_000_000.0

        key = (provider, model)
        if key not in by_pm:
            by_pm[key] = ModelUsageStats(provider=provider, model=model)
        st = by_pm[key]
        st.total_calls += 1
        st.input_tokens += in_tok
        st.output_tokens += out_tok
        st.estimated_all_calls_cost_usd += call_cost
        if cached:
            st.cached_calls += 1
        else:
            st.uncached_calls += 1
            st.uncached_input_tokens += in_tok
            st.uncached_output_tokens += out_tok
            st.estimated_uncached_cost_usd += call_cost

        by_role[role]["calls"] += 1
        by_role[role]["input_tokens"] += in_tok
        by_role[role]["output_tokens"] += out_tok

    per_model = sorted(by_pm.values(), key=lambda x: (-x.total_calls, x.provider, x.model))
    for st in per_model:
        st.estimated_uncached_cost_usd = round(st.estimated_uncached_cost_usd, 6)
        st.estimated_all_calls_cost_usd = round(st.estimated_all_calls_cost_usd, 6)

    total_calls = sum(s.total_calls for s in per_model)
    uncached_calls = sum(s.uncached_calls for s in per_model)
    cached_calls = sum(s.cached_calls for s in per_model)
    total_in = sum(s.input_tokens for s in per_model)
    total_out = sum(s.output_tokens for s in per_model)
    total_tok = total_in + total_out
    uncached_in = sum(s.uncached_input_tokens for s in per_model)
    uncached_out = sum(s.uncached_output_tokens for s in per_model)
    uncached_tok = uncached_in + uncached_out
    est_uncached_cost = round(sum(s.estimated_uncached_cost_usd for s in per_model), 6)
    est_all_cost = round(sum(s.estimated_all_calls_cost_usd for s in per_model), 6)

    return UsageSummary(
        usage_path=str(path),
        request_count=denom_requests,
        providers=sorted({s.provider for s in per_model}),
        models=sorted({s.model for s in per_model}),
        total_calls=total_calls,
        uncached_calls=uncached_calls,
        cached_calls=cached_calls,
        total_input_tokens=total_in,
        total_output_tokens=total_out,
        total_tokens=total_tok,
        uncached_input_tokens=uncached_in,
        uncached_output_tokens=uncached_out,
        uncached_total_tokens=uncached_tok,
        avg_tokens_per_request=round(total_tok / denom_requests, 2),
        avg_uncached_tokens_per_request=round(uncached_tok / denom_requests, 2),
        estimated_total_cost_usd=est_uncached_cost,
        estimated_cost_per_request_usd=round(est_uncached_cost / denom_requests, 6),
        estimated_all_calls_cost_usd=est_all_cost,
        per_model=per_model,
        per_role=dict(sorted(by_role.items())),
    )


def format_usage_report_markdown(summary: UsageSummary) -> str:
    """Format a UsageSummary into the required evaluation/usage_report.md markdown."""
    lines = [
        "# Token Usage and Cost Analysis",
        "",
        f"- **Usage Ledger**: `{summary.usage_path}`",
        f"- **Scored Requests**: {summary.request_count}",
        f"- **Providers**: {', '.join(f'`{p}`' for p in summary.providers) if summary.providers else 'none'}",
        f"- **Models**: {', '.join(f'`{m}`' for m in summary.models) if summary.models else 'none'}",
        "",
        "## Overall Totals",
        "",
        "| Metric | Value |",
        "| --- | --- |",
        f"| Total Model Calls | {summary.total_calls} (uncached: {summary.uncached_calls}, cached: {summary.cached_calls}) |",
        f"| Input Tokens (All Calls) | {summary.total_input_tokens:,} |",
        f"| Output Tokens (All Calls) | {summary.total_output_tokens:,} |",
        f"| Total Tokens (All Calls) | {summary.total_tokens:,} |",
        f"| Uncached Input / Output Tokens | {summary.uncached_input_tokens:,} / {summary.uncached_output_tokens:,} ({summary.uncached_total_tokens:,} total) |",
        f"| Average Tokens per Request (All Calls) | {summary.avg_tokens_per_request:,.2f} |",
        f"| Average Uncached Tokens per Request | {summary.avg_uncached_tokens_per_request:,.2f} |",
        f"| Estimated Total Cost (Uncached Billed) | ${summary.estimated_total_cost_usd:.4f} (estimate) |",
        f"| Estimated Cost per Request | ${summary.estimated_cost_per_request_usd:.6f} (estimate) |",
        f"| Estimated Equivalent Cost (If Uncached) | ${summary.estimated_all_calls_cost_usd:.4f} (estimate) |",
        "",
        "## Per-Model Breakdown",
        "",
        "| Provider | Model | Calls (Uncached / Cached) | Input Tokens | Output Tokens | Total Tokens | Est. Cost USD `(estimate)` |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for st in summary.per_model:
        lines.append(
            f"| `{st.provider}` | `{st.model}` | "
            f"{st.total_calls} ({st.uncached_calls} / {st.cached_calls}) | "
            f"{st.input_tokens:,} | {st.output_tokens:,} | "
            f"{st.input_tokens + st.output_tokens:,} | "
            f"${st.estimated_uncached_cost_usd:.4f} (estimate) |"
        )
    if not summary.per_model:
        lines.append("| - | - | 0 (0 / 0) | 0 | 0 | 0 | $0.0000 (estimate) |")

    lines.extend([
        "",
        "## Per-Role Breakdown",
        "",
        "| Role | Calls | Input Tokens | Output Tokens | Total Tokens |",
        "| --- | ---: | ---: | ---: | ---: |",
    ])
    for role, vals in summary.per_role.items():
        tot = vals["input_tokens"] + vals["output_tokens"]
        lines.append(
            f"| `{role}` | {vals['calls']} | {vals['input_tokens']:,} | {vals['output_tokens']:,} | {tot:,} |"
        )
    if not summary.per_role:
        lines.append("| - | 0 | 0 | 0 | 0 |")

    lines.extend([
        "",
        "_Note: Pricing uses `MODEL_PRICING_PER_1M` rates per 1M input/output tokens from `code/main.py` and excludes cached hits from billed cost._",
        "",
    ])
    return "\n".join(lines)


def write_usage_report(
    usage_jsonl_path: str | Path,
    out_path: str | Path,
    *,
    request_count: int | None = None,
    since_iso: str | None = None,
    case_ids: set[str] | None = None,
) -> UsageSummary:
    """Compute usage summary from usage.jsonl and write Markdown report to out_path."""
    summary = build_usage_summary(
        usage_jsonl_path,
        request_count=request_count,
        since_iso=since_iso,
        case_ids=case_ids,
    )
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(format_usage_report_markdown(summary), encoding="utf-8", newline="\n")
    return summary
