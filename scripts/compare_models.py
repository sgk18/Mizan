"""Compare two Mizan LLM models on the 37 sample requests with fixed creative cache and budget cap."""

from __future__ import annotations

import argparse
import csv
import io
import json
import os
import re
import shutil
import subprocess
import sys
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
CODE_DIR = REPO_ROOT / "code"
SCRIPTS_DIR = REPO_ROOT / "scripts"
for _p in (str(CODE_DIR), str(SCRIPTS_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import main as mizan_main  # noqa: E402
import scoreboard  # noqa: E402
from mizan import validators  # noqa: E402

DEFAULT_MODEL_A = "gemini-3.5-flash-lite"
DEFAULT_BUDGET_CAP_USD = 3.0
SWITCH_MIN_SCORE_GAIN_PTS = 3.0
SWITCH_MIN_COST_REDUCTION_PCT = 30.0
EST_AVG_INPUT_TOKENS_PER_CASE = 43500
EST_AVG_OUTPUT_TOKENS_PER_CASE = 1900


@dataclass
class ModelEvalMetrics:
    model: str
    csv_path: str
    traces_dir: str | None
    usage_jsonl: str | None
    matched_cases: int
    total_requests: int
    allocations_exact_count: int
    allocations_exact_pct: float
    allocations_exact: str
    unallocated_exact: str
    unallocated_exact_pct: float
    decision_metrics_exact: str
    decision_metrics_exact_pct: float
    creative_presence_match: str
    creative_presence_match_pct: float
    comparisons_status_match: str
    comparisons_status_match_pct: float
    evidence_source_recall_avg: str
    evidence_source_recall_pct: float
    composite_score_pct: float
    validator_pass_count: int
    validator_pass_pct: float
    validator_pass_rate: str
    validator_csv_ok: bool
    validator_errors: list[str]
    traces_found: int
    degraded_cases: int
    critic_steps_total: int
    critic_revise_steps: int
    critic_cases_with_issues: int
    critic_revision_rate_pct: float
    critic_revision_rate: str
    total_input_tokens: int
    total_output_tokens: int
    avg_input_tokens_per_case: float
    avg_output_tokens_per_case: float
    avg_latency_ms_per_case: float | None
    avg_uncached_latency_ms_per_case: float | None
    latency_sample_cases: int
    uncached_latency_sample_cases: int
    estimated_cost_per_case_usd: float
    estimated_total_cost_usd: float
    mismatches: list[dict[str, Any]]


def _slugify(name: str) -> str:
    return re.sub(r"[^a-zA-Z0-9._-]+", "_", name).strip("_") or "model"


def _parse_ratio_metric(text: str) -> tuple[int, float]:
    m = re.match(r"^\s*(\d+)\s*/\s*(\d+)\s*\(([\d.]+)%\)\s*$", text or "")
    if m:
        return int(m.group(1)), float(m.group(3))
    m_pct = re.match(r"^\s*([\d.]+)%\s*$", text or "")
    if m_pct:
        return 0, float(m_pct.group(1))
    return 0, 0.0


def _infer_root_from_artifact(artifact_path: Path | None) -> Path | None:
    if artifact_path is None:
        return None
    resolved = artifact_path.resolve()
    for parent in [resolved.parent, *resolved.parents]:
        if (parent / "code").is_dir() and ((parent / "usage.jsonl").exists() or (parent / ".cache").exists()):
            return parent
    return None


def _resolve_traces_dir(explicit: str | None, baseline_csv: Path | None, sample_cids: list[str]) -> Path | None:
    if explicit:
        p = Path(explicit)
        return p if p.exists() else None
    candidates: list[Path] = [CODE_DIR / "traces"]
    inferred_root = _infer_root_from_artifact(baseline_csv)
    if inferred_root is not None:
        candidates.append(inferred_root / "code" / "traces")
    sibling_main = REPO_ROOT.parent / "Mizan" / "code" / "traces"
    if sibling_main not in candidates:
        candidates.append(sibling_main)
    sample_set = set(sample_cids)
    for cand in candidates:
        if cand.is_dir() and any((cand / f"{cid}.jsonl").exists() for cid in sample_set):
            return cand
    for cand in candidates:
        if cand.is_dir():
            return cand
    return None


def _resolve_usage_jsonl(explicit: str | None, baseline_csv: Path | None) -> Path | None:
    if explicit:
        p = Path(explicit)
        return p if p.exists() else None
    candidates: list[Path] = [REPO_ROOT / "usage.jsonl"]
    inferred_root = _infer_root_from_artifact(baseline_csv)
    if inferred_root is not None:
        candidates.append(inferred_root / "usage.jsonl")
    sibling_main = REPO_ROOT.parent / "Mizan" / "usage.jsonl"
    if sibling_main not in candidates:
        candidates.append(sibling_main)
    for cand in candidates:
        if cand.is_file():
            return cand
    return None


def resolve_creative_cache_dir(explicit_cache_dir: str | None, baseline_csv: Path | None = None) -> Path | None:
    """Locate an existing cache directory containing precomputed creative/*.json entries."""
    candidates: list[Path] = []
    if explicit_cache_dir:
        candidates.append(Path(explicit_cache_dir))
    env_cache = os.environ.get("MIZAN_CACHE_DIR")
    if env_cache:
        candidates.append(Path(env_cache))
    candidates.append(REPO_ROOT / ".cache")
    inferred_root = _infer_root_from_artifact(baseline_csv)
    if inferred_root is not None:
        candidates.append(inferred_root / ".cache")
    sibling_cache = REPO_ROOT.parent / "Mizan" / ".cache"
    if sibling_cache not in candidates:
        candidates.append(sibling_cache)

    for cand in candidates:
        creative_dir = cand / "creative"
        if creative_dir.is_dir() and any(creative_dir.glob("*.json")):
            return cand.resolve()
    return None


def _load_request_rows(requests_path: Path) -> list[dict[str, str]]:
    with requests_path.open("r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def _compute_validator_pass_rate(
    csv_path: Path,
    requests_path: Path,
    req_rows: list[dict[str, str]],
) -> tuple[int, bool, list[str]]:
    req_budgets: dict[str, float] = {}
    req_cids: list[str] = []
    for row in req_rows:
        cid = (row.get("case_id") or "").strip()
        if cid:
            req_cids.append(cid)
            if row.get("budget_usd") not in (None, ""):
                req_budgets[cid] = float(row["budget_usd"])

    csv_res = validators.validate_output_csv(
        csv_path=csv_path,
        requests_csv_path=requests_path,
        expected_count=len(req_cids),
    )

    if not csv_path.exists():
        return 0, False, csv_res.errors

    raw_text = csv_path.read_text(encoding="utf-8", errors="replace")
    parsed_rows = list(csv.reader(io.StringIO(raw_text, newline="")))
    if not parsed_rows or tuple(parsed_rows[0]) != validators.EXPECTED_HEADER:
        return 0, csv_res.ok, csv_res.errors

    by_cid: dict[str, dict[str, str]] = {}
    for fields in parsed_rows[1:]:
        if len(fields) != len(validators.EXPECTED_HEADER):
            continue
        row_dict = dict(zip(validators.EXPECTED_HEADER, fields))
        cid = row_dict["case_id"].strip()
        if cid and cid not in by_cid:
            by_cid[cid] = row_dict

    pass_count = 0
    for cid in req_cids:
        row_dict = by_cid.get(cid)
        if row_dict is None:
            continue
        r_res = validators.validate_csv_row(row_dict)
        if not r_res.ok:
            continue
        if cid in req_budgets:
            allocs = json.loads(row_dict["allocations_json"])
            total_alloc = sum(float(a["allocation_usd"]) for a in allocs)
            unalloc = float(row_dict["unallocated_budget_usd"])
            if abs((total_alloc + unalloc) - req_budgets[cid]) > validators.BUDGET_TOLERANCE_USD:
                continue
        pass_count += 1

    return pass_count, csv_res.ok, csv_res.errors


def _compute_trace_metrics(
    traces_dir: Path | None,
    case_ids: list[str],
    default_model: str,
) -> dict[str, Any]:
    traces_found = 0
    degraded_cases = 0
    critic_steps_total = 0
    critic_revise_steps = 0
    critic_cases_with_issues = 0
    total_in = 0
    total_out = 0
    total_cost = 0.0
    trace_windows: dict[str, tuple[str, str]] = {}

    if traces_dir and traces_dir.is_dir():
        for cid in case_ids:
            tpath = traces_dir / f"{cid}.jsonl"
            if not tpath.is_file():
                continue
            lines = [ln for ln in tpath.read_text(encoding="utf-8").splitlines() if ln.strip()]
            if not lines:
                continue
            trace = json.loads(lines[0])
            traces_found += 1
            if bool(trace.get("degraded", False)):
                degraded_cases += 1

            s_at = str(trace.get("started_at") or "")
            f_at = str(trace.get("finished_at") or "")
            if s_at and f_at:
                trace_windows[cid] = (s_at, f_at)

            case_has_issue = False
            for step in trace.get("steps", []):
                if step.get("role") == "critic":
                    critic_steps_total += 1
                    verdict = str(step.get("verdict") or "").lower()
                    issues = step.get("issues") or []
                    if verdict == "revise":
                        critic_revise_steps += 1
                        case_has_issue = True
                    elif issues:
                        case_has_issue = True
            if case_has_issue:
                critic_cases_with_issues += 1

            t_in = int(trace.get("total_input_tokens") or 0)
            t_out = int(trace.get("total_output_tokens") or 0)
            total_in += t_in
            total_out += t_out

            calls = trace.get("llm_calls") or []
            if calls:
                for call in calls:
                    c_in = int(call.get("input_tokens") or 0)
                    c_out = int(call.get("output_tokens") or 0)
                    r_in, r_out = mizan_main._model_rates_per_1m(str(call.get("model") or default_model))
                    total_cost += (c_in * r_in + c_out * r_out) / 1_000_000.0
            else:
                r_in, r_out = mizan_main._model_rates_per_1m(default_model)
                total_cost += (t_in * r_in + t_out * r_out) / 1_000_000.0

    return {
        "traces_found": traces_found,
        "degraded_cases": degraded_cases,
        "critic_steps_total": critic_steps_total,
        "critic_revise_steps": critic_revise_steps,
        "critic_cases_with_issues": critic_cases_with_issues,
        "total_input_tokens": total_in,
        "total_output_tokens": total_out,
        "total_cost_usd": total_cost,
        "trace_windows": trace_windows,
    }


def _compute_usage_metrics(
    usage_path: Path | None,
    case_ids: list[str],
    model_name: str,
    trace_windows: dict[str, tuple[str, str]],
) -> dict[str, Any]:
    if not usage_path or not usage_path.is_file():
        return {
            "avg_latency_ms_per_case": None,
            "avg_uncached_latency_ms_per_case": None,
            "latency_sample_cases": 0,
            "uncached_latency_sample_cases": 0,
            "usage_in_tokens": 0,
            "usage_out_tokens": 0,
            "usage_cost_usd": 0.0,
        }

    cid_set = set(case_ids)
    entries_by_cid: dict[str, list[dict[str, Any]]] = {cid: [] for cid in case_ids}
    window_lats: dict[str, float] = {}

    for raw in usage_path.read_text(encoding="utf-8").splitlines():
        raw = raw.strip()
        if not raw:
            continue
        try:
            entry = json.loads(raw)
        except json.JSONDecodeError:
            continue
        cid = entry.get("case_id")
        if cid not in cid_set:
            continue
        entries_by_cid[cid].append(entry)

        if cid in trace_windows:
            s_at, f_at = trace_windows[cid]
            ts = str(entry.get("timestamp") or "")
            if s_at <= ts <= f_at:
                window_lats[cid] = window_lats.get(cid, 0.0) + (
                    0.0 if entry.get("cached") else float(entry.get("latency_ms") or 0.0)
                )

    session_lats: list[float] = []
    uncached_session_lats: list[float] = []
    latest_in = 0
    latest_out = 0
    latest_cost = 0.0

    for cid in case_ids:
        cid_entries = entries_by_cid.get(cid, [])
        if not cid_entries:
            continue
        sessions: list[list[tuple[datetime, dict[str, Any]]]] = []
        for entry in cid_entries:
            ts = datetime.fromisoformat(str(entry["timestamp"]))
            if not sessions or (ts - sessions[-1][-1][0]).total_seconds() > 120.0:
                sessions.append([(ts, entry)])
            else:
                sessions[-1].append((ts, entry))

        last_entries = [e for _, e in sessions[-1]]
        for e in last_entries:
            e_in = int(e.get("input_tokens") or 0)
            e_out = int(e.get("output_tokens") or 0)
            r_in, r_out = mizan_main._model_rates_per_1m(str(e.get("model") or model_name))
            latest_in += e_in
            latest_out += e_out
            latest_cost += (e_in * r_in + e_out * r_out) / 1_000_000.0

        if cid in window_lats:
            session_lats.append(window_lats[cid])
        else:
            session_lats.append(sum(0.0 if e.get("cached") else float(e.get("latency_ms") or 0.0) for e in last_entries))

        uncached_sessions = [
            s for s in sessions if sum(1 for _, e in s if not e.get("cached")) >= 2
        ]
        if uncached_sessions:
            chosen = [e for _, e in uncached_sessions[-1]]
            uncached_session_lats.append(
                sum(0.0 if e.get("cached") else float(e.get("latency_ms") or 0.0) for e in chosen)
            )

    avg_lat = (sum(session_lats) / len(session_lats)) if session_lats else None
    avg_uncached_lat = (
        (sum(uncached_session_lats) / len(uncached_session_lats))
        if uncached_session_lats
        else None
    )
    return {
        "avg_latency_ms_per_case": avg_lat,
        "avg_uncached_latency_ms_per_case": avg_uncached_lat,
        "latency_sample_cases": len(session_lats),
        "uncached_latency_sample_cases": len(uncached_session_lats),
        "usage_in_tokens": latest_in,
        "usage_out_tokens": latest_out,
        "usage_cost_usd": latest_cost,
    }


def evaluate_model_run(
    *,
    model_name: str,
    csv_path: Path,
    requests_path: Path,
    golden_path: Path,
    traces_dir: Path | None,
    usage_jsonl_path: Path | None,
) -> ModelEvalMetrics:
    """Evaluate a completed output CSV, its traces, and usage ledger."""
    req_rows = _load_request_rows(requests_path)
    case_ids = [r["case_id"].strip() for r in req_rows if r.get("case_id")]
    n_req = len(case_ids)

    sb = scoreboard.score_files(csv_path, golden_path)
    if "error" in sb:
        raise RuntimeError(f"Scoreboard failed for {csv_path}: {sb['error']}")

    alloc_cnt, alloc_pct = _parse_ratio_metric(sb["allocations_exact"])
    _, unalloc_pct = _parse_ratio_metric(sb["unallocated_exact"])
    _, metrics_pct = _parse_ratio_metric(sb["decision_metrics_exact"])
    _, creative_pct = _parse_ratio_metric(sb["creative_presence_match"])
    _, comp_pct = _parse_ratio_metric(sb["comparisons_status_match"])
    _, ev_pct = _parse_ratio_metric(sb["evidence_source_recall_avg"])
    composite_pct = round(
        (alloc_pct + unalloc_pct + metrics_pct + creative_pct + comp_pct + ev_pct) / 6.0,
        2,
    )

    val_pass_cnt, val_csv_ok, val_errors = _compute_validator_pass_rate(csv_path, requests_path, req_rows)
    val_pct = (val_pass_cnt / n_req * 100.0) if n_req else 0.0

    t_metrics = _compute_trace_metrics(traces_dir, case_ids, model_name)
    u_metrics = _compute_usage_metrics(
        usage_jsonl_path,
        case_ids,
        model_name,
        t_metrics["trace_windows"],
    )

    denom_cases = t_metrics["traces_found"] or n_req or 1
    total_in = t_metrics["total_input_tokens"] or u_metrics["usage_in_tokens"]
    total_out = t_metrics["total_output_tokens"] or u_metrics["usage_out_tokens"]
    total_cost = t_metrics["total_cost_usd"] if t_metrics["traces_found"] > 0 else u_metrics["usage_cost_usd"]

    critic_tot = t_metrics["critic_steps_total"]
    critic_rev = t_metrics["critic_revise_steps"]
    critic_pct = (critic_rev / critic_tot * 100.0) if critic_tot > 0 else 0.0

    return ModelEvalMetrics(
        model=model_name,
        csv_path=str(csv_path),
        traces_dir=str(traces_dir) if traces_dir else None,
        usage_jsonl=str(usage_jsonl_path) if usage_jsonl_path else None,
        matched_cases=int(sb["matched_cases"]),
        total_requests=n_req,
        allocations_exact_count=alloc_cnt,
        allocations_exact_pct=round(alloc_pct, 1),
        allocations_exact=sb["allocations_exact"],
        unallocated_exact=sb["unallocated_exact"],
        unallocated_exact_pct=round(unalloc_pct, 1),
        decision_metrics_exact=sb["decision_metrics_exact"],
        decision_metrics_exact_pct=round(metrics_pct, 1),
        creative_presence_match=sb["creative_presence_match"],
        creative_presence_match_pct=round(creative_pct, 1),
        comparisons_status_match=sb["comparisons_status_match"],
        comparisons_status_match_pct=round(comp_pct, 1),
        evidence_source_recall_avg=sb["evidence_source_recall_avg"],
        evidence_source_recall_pct=round(ev_pct, 1),
        composite_score_pct=composite_pct,
        validator_pass_count=val_pass_cnt,
        validator_pass_pct=round(val_pct, 1),
        validator_pass_rate=f"{val_pass_cnt}/{n_req} ({val_pct:.1f}%)",
        validator_csv_ok=val_csv_ok,
        validator_errors=val_errors,
        traces_found=t_metrics["traces_found"],
        degraded_cases=t_metrics["degraded_cases"],
        critic_steps_total=critic_tot,
        critic_revise_steps=critic_rev,
        critic_cases_with_issues=t_metrics["critic_cases_with_issues"],
        critic_revision_rate_pct=round(critic_pct, 1),
        critic_revision_rate=f"{critic_rev}/{critic_tot} ({critic_pct:.1f}%)" if critic_tot else "0/0 (0.0%)",
        total_input_tokens=total_in,
        total_output_tokens=total_out,
        avg_input_tokens_per_case=round(total_in / denom_cases, 1),
        avg_output_tokens_per_case=round(total_out / denom_cases, 1),
        avg_latency_ms_per_case=(
            round(u_metrics["avg_latency_ms_per_case"], 1)
            if u_metrics["avg_latency_ms_per_case"] is not None
            else None
        ),
        avg_uncached_latency_ms_per_case=(
            round(u_metrics["avg_uncached_latency_ms_per_case"], 1)
            if u_metrics["avg_uncached_latency_ms_per_case"] is not None
            else None
        ),
        latency_sample_cases=u_metrics["latency_sample_cases"],
        uncached_latency_sample_cases=u_metrics["uncached_latency_sample_cases"],
        estimated_cost_per_case_usd=round(total_cost / denom_cases, 6),
        estimated_total_cost_usd=round(total_cost, 4),
        mismatches=sb.get("mismatches", []),
    )


def estimate_37_case_cost_usd(
    model_name: str,
    n_cases: int,
    avg_in_per_case: float = EST_AVG_INPUT_TOKENS_PER_CASE,
    avg_out_per_case: float = EST_AVG_OUTPUT_TOKENS_PER_CASE,
) -> float:
    """Estimate cost for `n_cases` using main.py pricing rates."""
    r_in, r_out = mizan_main._model_rates_per_1m(model_name)
    return n_cases * (avg_in_per_case * r_in + avg_out_per_case * r_out) / 1_000_000.0


def apply_switching_rule(a: ModelEvalMetrics, b: ModelEvalMetrics | None) -> dict[str, Any]:
    """Apply switching rule: >= 3 pts sample score gain OR >= 30% lower cost at equal score."""
    if b is None:
        return {
            "decision": "PENDING_MODEL_B",
            "reason": "Model B has not been evaluated on the 37-case sample yet.",
            "alloc_delta_pts": None,
            "composite_delta_pts": None,
            "cost_reduction_pct": None,
        }

    alloc_delta = round(b.allocations_exact_pct - a.allocations_exact_pct, 2)
    comp_delta = round(b.composite_score_pct - a.composite_score_pct, 2)
    cost_red_pct = (
        round((a.estimated_total_cost_usd - b.estimated_total_cost_usd) / a.estimated_total_cost_usd * 100.0, 1)
        if a.estimated_total_cost_usd > 0
        else 0.0
    )

    non_regressing_validators = b.validator_pass_count >= a.validator_pass_count
    non_regressing_alloc = b.allocations_exact_pct >= a.allocations_exact_pct

    if non_regressing_validators and non_regressing_alloc and (
        alloc_delta >= SWITCH_MIN_SCORE_GAIN_PTS or comp_delta >= SWITCH_MIN_SCORE_GAIN_PTS
    ):
        return {
            "decision": "SWITCH_TO_B",
            "reason": (
                f"{b.model} gained >= {SWITCH_MIN_SCORE_GAIN_PTS:.1f} pts "
                f"(alloc_delta={alloc_delta:+.1f} pts, composite_delta={comp_delta:+.2f} pts) "
                f"without validator regression."
            ),
            "alloc_delta_pts": alloc_delta,
            "composite_delta_pts": comp_delta,
            "cost_reduction_pct": cost_red_pct,
        }

    if non_regressing_validators and non_regressing_alloc and cost_red_pct >= SWITCH_MIN_COST_REDUCTION_PCT:
        return {
            "decision": "SWITCH_TO_B",
            "reason": (
                f"{b.model} achieved {cost_red_pct:.1f}% lower cost (>= {SWITCH_MIN_COST_REDUCTION_PCT:.0f}%) "
                f"at equal or higher sample score."
            ),
            "alloc_delta_pts": alloc_delta,
            "composite_delta_pts": comp_delta,
            "cost_reduction_pct": cost_red_pct,
        }

    return {
        "decision": "KEEP_A",
        "reason": (
            f"{b.model} did not meet switch thresholds "
            f"(alloc_delta={alloc_delta:+.1f} pts, composite_delta={comp_delta:+.2f} pts, "
            f"cost_reduction={cost_red_pct:+.1f}%)."
        ),
        "alloc_delta_pts": alloc_delta,
        "composite_delta_pts": comp_delta,
        "cost_reduction_pct": cost_red_pct,
    }


def _snapshot_creative_cache(cache_dir: Path) -> dict[str, tuple[int, int]]:
    creative_dir = cache_dir / "creative"
    if not creative_dir.is_dir():
        return {}
    return {
        p.name: (p.stat().st_size, p.stat().st_mtime_ns)
        for p in sorted(creative_dir.glob("*.json"))
    }


def _prepare_isolated_run_cache(source_cache_dir: Path, run_cache_dir: Path) -> Path:
    """Create a per-model cache dir with fixed creative/ and frames/ while isolating llm/."""
    run_cache_dir.mkdir(parents=True, exist_ok=True)
    for sub in ("creative", "frames"):
        src = source_cache_dir / sub
        dst = run_cache_dir / sub
        if src.is_dir():
            shutil.copytree(src, dst, dirs_exist_ok=True)
    (run_cache_dir / "llm").mkdir(parents=True, exist_ok=True)
    return run_cache_dir


def _count_usage_lines(usage_path: Path) -> int:
    if not usage_path.is_file():
        return 0
    return len(usage_path.read_text(encoding="utf-8").splitlines())


def _sum_usage_uncached_cost_usd(usage_path: Path, start_line: int = 0) -> float:
    if not usage_path.is_file():
        return 0.0
    total = 0.0
    for raw in usage_path.read_text(encoding="utf-8").splitlines()[start_line:]:
        raw = raw.strip()
        if not raw:
            continue
        try:
            entry = json.loads(raw)
        except json.JSONDecodeError:
            continue
        if bool(entry.get("cached", False)):
            continue
        c_in = int(entry.get("input_tokens") or 0)
        c_out = int(entry.get("output_tokens") or 0)
        r_in, r_out = mizan_main._model_rates_per_1m(str(entry.get("model") or ""))
        total += (c_in * r_in + c_out * r_out) / 1_000_000.0
    return total


def _verify_creative_offline_postrun(
    *,
    creative_before: dict[str, tuple[int, int]],
    active_cache_dir: Path,
    usage_path: Path,
    usage_start_line: int,
) -> None:
    creative_after = _snapshot_creative_cache(active_cache_dir)
    if creative_after != creative_before:
        added = sorted(set(creative_after) - set(creative_before))
        changed = sorted(k for k in set(creative_after) & set(creative_before) if creative_after[k] != creative_before[k])
        raise RuntimeError(
            f"--creative-offline violation: creative cache modified (added={added[:5]}, changed={changed[:5]})."
        )

    if usage_path.is_file():
        vision_uncached = 0
        for raw in usage_path.read_text(encoding="utf-8").splitlines()[usage_start_line:]:
            raw = raw.strip()
            if not raw:
                continue
            try:
                entry = json.loads(raw)
            except json.JSONDecodeError:
                continue
            if bool(entry.get("cached", False)):
                continue
            role = str(entry.get("role") or "").lower()
            if role == "vision" or role.startswith("creative") or role.startswith("vision_"):
                vision_uncached += 1
        if vision_uncached > 0:
            raise RuntimeError(
                f"--creative-offline violation: recorded {vision_uncached} uncached vision/creative call(s) in {usage_path}."
            )


def _run_model_batch(
    *,
    model_name: str,
    requests_path: Path,
    out_csv: Path,
    traces_dir: Path,
    usage_path: Path,
    cache_dir: Path | None,
    run_cache_dir: Path,
    budget_cap_remaining_usd: float,
    n_cases: int,
    workers: int,
    offline: bool,
    creative_offline: bool,
) -> float:
    if creative_offline and cache_dir is None:
        raise RuntimeError(
            "Creative cache (.cache/creative/*.json) not found; cannot satisfy --creative-offline."
        )

    out_csv.parent.mkdir(parents=True, exist_ok=True)
    traces_dir.mkdir(parents=True, exist_ok=True)
    usage_path.parent.mkdir(parents=True, exist_ok=True)

    active_cache_dir = cache_dir
    creative_before: dict[str, tuple[int, int]] = {}
    if creative_offline and cache_dir is not None:
        active_cache_dir = _prepare_isolated_run_cache(cache_dir, run_cache_dir)
        creative_before = _snapshot_creative_cache(active_cache_dir)
    usage_start_line = _count_usage_lines(usage_path)

    env = os.environ.copy()
    env["MODEL_PLANNER"] = model_name
    env["MODEL_CRITIC"] = model_name
    env["MODEL_JUDGE"] = model_name
    env["LLM_FALLBACK_MODELS"] = model_name
    env["MIZAN_TRACES_DIR"] = str(traces_dir)
    env["MIZAN_USAGE_LEDGER"] = str(usage_path)
    if active_cache_dir is not None:
        env["MIZAN_CACHE_DIR"] = str(active_cache_dir)
    if creative_offline:
        env["MIZAN_CREATIVE_CACHE_ONLY"] = "1"
    # Raw per-run abort (MIZAN_RUN_COST_CAP_USD) + 500-case scaled cap (MIZAN_COST_CAP_USD).
    env["MIZAN_RUN_COST_CAP_USD"] = f"{max(0.0, budget_cap_remaining_usd):.4f}"
    scaled_500_cap = max(0.01, budget_cap_remaining_usd * 500.0 / max(1, n_cases))
    env["MIZAN_COST_CAP_USD"] = f"{scaled_500_cap:.2f}"

    cmd = [
        sys.executable,
        str(CODE_DIR / "main.py"),
        "--input",
        str(requests_path),
        "--output",
        str(out_csv),
        "--workers",
        str(workers),
    ]
    if offline:
        cmd.append("--offline")

    proc = subprocess.run(cmd, cwd=str(REPO_ROOT), env=env, check=False)
    if proc.returncode != 0:
        raise RuntimeError(f"main.py exited with code {proc.returncode} for model={model_name}")

    if creative_offline and active_cache_dir is not None:
        _verify_creative_offline_postrun(
            creative_before=creative_before,
            active_cache_dir=active_cache_dir,
            usage_path=usage_path,
            usage_start_line=usage_start_line,
        )

    return _sum_usage_uncached_cost_usd(usage_path, start_line=usage_start_line)


def render_markdown_report(
    *,
    metrics_a: ModelEvalMetrics | None,
    metrics_b: ModelEvalMetrics | None,
    switch_res: dict[str, Any],
    budget_cap_usd: float,
    creative_cache_dir: Path | None,
    dry_run: bool,
    planned_commands: list[str],
    estimated_total_cost_usd: float | None = None,
) -> str:
    lines: list[str] = [
        "# Mizan Model Comparison Report",
        "",
        f"- **Budget Cap**: `${budget_cap_usd:.2f}`",
        f"- **Creative Cache (Fixed)**: `{creative_cache_dir}`" if creative_cache_dir else "- **Creative Cache**: Not found",
        f"- **Switching Rule**: `>= {SWITCH_MIN_SCORE_GAIN_PTS:.0f}` pts sample score gain OR `>= {SWITCH_MIN_COST_REDUCTION_PCT:.0f}%` lower cost at equal score",
        f"- **Decision**: `{switch_res['decision']}` — {switch_res['reason']}",
    ]
    if dry_run and estimated_total_cost_usd is not None:
        lines.append(
            f"- **Dry-Run Estimated Spend**: `${estimated_total_cost_usd:.4f}` / `${budget_cap_usd:.2f}` "
            f"(within_cap=`{estimated_total_cost_usd <= budget_cap_usd}`)"
        )
    lines.append("")

    cols = [m for m in (metrics_a, metrics_b) if m is not None]
    if cols:
        header = "| Metric | " + " | ".join(m.model for m in cols) + " |"
        sep = "| --- | " + " | ".join("---" for _ in cols) + " |"
        lines.extend([header, sep])

        def _lat_str(m: ModelEvalMetrics) -> str:
            if m.avg_uncached_latency_ms_per_case is not None and (
                m.avg_latency_ms_per_case is None
                or abs(m.avg_uncached_latency_ms_per_case - m.avg_latency_ms_per_case) > 100.0
            ):
                latest = f"{m.avg_latency_ms_per_case:.1f} ms" if m.avg_latency_ms_per_case is not None else "n/a"
                return f"{m.avg_uncached_latency_ms_per_case:.1f} ms (uncached {m.uncached_latency_sample_cases}c; latest {latest})"
            if m.avg_latency_ms_per_case is not None:
                return f"{m.avg_latency_ms_per_case:.1f} ms ({m.latency_sample_cases}c)"
            return "n/a"

        rows = [
            ("Matched Sample Cases", [f"{m.matched_cases}/{m.total_requests}" for m in cols]),
            ("Exact Allocation Match", [m.allocations_exact for m in cols]),
            ("Unallocated Budget Match", [m.unallocated_exact for m in cols]),
            ("Decision Metrics Exact", [m.decision_metrics_exact for m in cols]),
            ("Creative Presence Match", [m.creative_presence_match for m in cols]),
            ("Comparisons Status Match", [m.comparisons_status_match for m in cols]),
            ("Evidence Source Recall Avg", [m.evidence_source_recall_avg for m in cols]),
            ("Composite Score (6-col avg)", [f"{m.composite_score_pct:.2f}%" for m in cols]),
            ("Validator Pass Rate", [m.validator_pass_rate for m in cols]),
            ("Degraded Cases", [f"{m.degraded_cases}/{m.traces_found}" if m.traces_found else "n/a" for m in cols]),
            ("Critic Revision Rate", [m.critic_revision_rate for m in cols]),
            ("Avg Tokens / Case (in / out)", [f"{m.avg_input_tokens_per_case:,.1f} / {m.avg_output_tokens_per_case:,.1f}" for m in cols]),
            ("Avg Latency / Case", [_lat_str(m) for m in cols]),
            ("Estimated Cost / Case", [f"${m.estimated_cost_per_case_usd:.6f}" for m in cols]),
            ("Estimated Total 37-Case Cost", [f"${m.estimated_total_cost_usd:.4f}" for m in cols]),
        ]
        for label, vals in rows:
            lines.append(f"| {label} | " + " | ".join(vals) + " |")

    if dry_run and planned_commands:
        lines.extend(["", "## Dry-Run Planned Commands", ""])
        for cmd in planned_commands:
            lines.append(f"- `{cmd}`")

    return "\n".join(lines)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Compare two LLM models on the 37 sample cases under a fixed creative cache and budget cap."
    )
    p.add_argument("--model-a", default=DEFAULT_MODEL_A, help=f"Baseline Model A name (default: {DEFAULT_MODEL_A})")
    p.add_argument("--model-b", default=None, help="Candidate Model B name to compare against Model A")
    p.add_argument("--baseline-a", default=None, help="Existing 37-case output CSV for Model A (skip re-running)")
    p.add_argument("--baseline-b", default=None, help="Existing 37-case output CSV for Model B (skip re-running)")
    p.add_argument("--requests", default="dataset/sample_marketing_requests.csv", help="Sample requests CSV path")
    p.add_argument("--golden", default="dataset/sample_output.csv", help="Golden sample output CSV path")
    p.add_argument("--traces-dir", default=None, help="Traces directory for Model A (auto-detected if omitted)")
    p.add_argument("--traces-dir-b", default=None, help="Traces directory for Model B")
    p.add_argument("--usage-jsonl", default=None, help="usage.jsonl path for Model A (auto-detected if omitted)")
    p.add_argument("--usage-jsonl-b", default=None, help="usage.jsonl path for Model B")
    p.add_argument("--cache-dir", default=None, help="Cache directory containing creative/ (auto-detected if omitted)")
    p.add_argument("--creative-offline", action="store_true", default=True, help="Require existing .cache/creative/ (default: True)")
    p.add_argument("--no-creative-offline", dest="creative_offline", action="store_false", help="Allow creative cache misses")
    p.add_argument("--budget-cap", type=float, default=DEFAULT_BUDGET_CAP_USD, help="Comparison budget cap in USD (default: 3.0)")
    p.add_argument("--workers", type=int, default=4, help="Concurrent workers for live/offline runs")
    p.add_argument("--output-dir", default=".cache/model_comparison", help="Output directory for new comparison runs")
    p.add_argument("--offline", action="store_true", help="Replay LLM calls from disk cache only (--offline)")
    p.add_argument("--dry-run", action="store_true", help="Check budget/cache and print plan without running LLM calls")
    p.add_argument("--json", action="store_true", help="Print JSON output instead of Markdown table")
    p.add_argument("--out-md", default=None, help="Optional path to save Markdown comparison table")
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    requests_path = Path(args.requests)
    if not requests_path.is_absolute():
        requests_path = (REPO_ROOT / requests_path).resolve()
    golden_path = Path(args.golden)
    if not golden_path.is_absolute():
        golden_path = (REPO_ROOT / golden_path).resolve()

    req_rows = _load_request_rows(requests_path)
    sample_cids = [r["case_id"].strip() for r in req_rows if r.get("case_id")]
    n_cases = len(sample_cids)

    baseline_a_path = Path(args.baseline_a).resolve() if args.baseline_a else None
    baseline_b_path = Path(args.baseline_b).resolve() if args.baseline_b else None
    creative_cache_dir = resolve_creative_cache_dir(args.cache_dir, baseline_a_path or baseline_b_path)
    out_dir = Path(args.output_dir)
    if not out_dir.is_absolute():
        out_dir = (REPO_ROOT / out_dir).resolve()

    spent_usd = 0.0
    planned_est_usd = 0.0
    planned_commands: list[str] = []

    # Model A: evaluate baseline CSV, dry-run, or run Model A
    metrics_a: ModelEvalMetrics | None = None
    if baseline_a_path is not None:
        traces_a = _resolve_traces_dir(args.traces_dir, baseline_a_path, sample_cids)
        usage_a = _resolve_usage_jsonl(args.usage_jsonl, baseline_a_path)
        metrics_a = evaluate_model_run(
            model_name=args.model_a,
            csv_path=baseline_a_path,
            requests_path=requests_path,
            golden_path=golden_path,
            traces_dir=traces_a,
            usage_jsonl_path=usage_a,
        )
    elif args.dry_run:
        est_a = 0.0 if args.offline else estimate_37_case_cost_usd(args.model_a, n_cases)
        planned_est_usd += est_a
        slug_a = _slugify(args.model_a)
        planned_commands.append(
            f"MODEL_PLANNER={args.model_a} MODEL_CRITIC={args.model_a} MIZAN_RUN_COST_CAP_USD={args.budget_cap:.4f} "
            f"python code/main.py --input {requests_path} --output {out_dir / (slug_a + '_sample.csv')} "
            f"(est=${est_a:.4f}, cap=${args.budget_cap:.2f}, creative_cache={creative_cache_dir})"
        )
    else:
        est_a = 0.0 if args.offline else estimate_37_case_cost_usd(args.model_a, n_cases)
        if est_a > args.budget_cap:
            raise RuntimeError(
                f"Estimated Model A ({args.model_a}) cost ${est_a:.4f} exceeds --budget-cap=${args.budget_cap:.2f}."
            )
        slug_a = _slugify(args.model_a)
        csv_a = out_dir / f"{slug_a}_sample.csv"
        traces_a = out_dir / slug_a / "traces"
        usage_a = out_dir / slug_a / "usage.jsonl"
        run_cache_a = out_dir / slug_a / ".cache"
        run_uncached_cost_a = _run_model_batch(
            model_name=args.model_a,
            requests_path=requests_path,
            out_csv=csv_a,
            traces_dir=traces_a,
            usage_path=usage_a,
            cache_dir=creative_cache_dir,
            run_cache_dir=run_cache_a,
            budget_cap_remaining_usd=args.budget_cap,
            n_cases=n_cases,
            workers=args.workers,
            offline=args.offline,
            creative_offline=args.creative_offline,
        )
        metrics_a = evaluate_model_run(
            model_name=args.model_a,
            csv_path=csv_a,
            requests_path=requests_path,
            golden_path=golden_path,
            traces_dir=traces_a,
            usage_jsonl_path=usage_a,
        )
        if not args.offline:
            spent_usd += max(run_uncached_cost_a, metrics_a.estimated_total_cost_usd)
            if spent_usd > args.budget_cap:
                raise RuntimeError(
                    f"Model A spend ${spent_usd:.4f} exceeded --budget-cap=${args.budget_cap:.2f}."
                )

    # Model B: evaluate baseline CSV, dry-run, or run Model B under remaining budget cap
    metrics_b: ModelEvalMetrics | None = None
    if baseline_b_path is not None:
        traces_b = _resolve_traces_dir(args.traces_dir_b or args.traces_dir, baseline_b_path, sample_cids)
        usage_b = _resolve_usage_jsonl(args.usage_jsonl_b or args.usage_jsonl, baseline_b_path)
        metrics_b = evaluate_model_run(
            model_name=args.model_b or "model-b",
            csv_path=baseline_b_path,
            requests_path=requests_path,
            golden_path=golden_path,
            traces_dir=traces_b,
            usage_jsonl_path=usage_b,
        )
    elif args.model_b:
        remaining_cap = max(0.0, args.budget_cap - (planned_est_usd if args.dry_run else spent_usd))
        avg_in_ref = (
            metrics_a.avg_input_tokens_per_case
            if metrics_a is not None and metrics_a.avg_input_tokens_per_case
            else EST_AVG_INPUT_TOKENS_PER_CASE
        )
        avg_out_ref = (
            metrics_a.avg_output_tokens_per_case
            if metrics_a is not None and metrics_a.avg_output_tokens_per_case
            else EST_AVG_OUTPUT_TOKENS_PER_CASE
        )
        est_b = (
            0.0
            if args.offline
            else estimate_37_case_cost_usd(
                args.model_b,
                n_cases,
                avg_in_per_case=avg_in_ref,
                avg_out_per_case=avg_out_ref,
            )
        )
        slug_b = _slugify(args.model_b)
        csv_b = out_dir / f"{slug_b}_sample.csv"
        if args.dry_run:
            planned_est_usd += est_b
            planned_commands.append(
                f"MODEL_PLANNER={args.model_b} MODEL_CRITIC={args.model_b} MIZAN_RUN_COST_CAP_USD={remaining_cap:.4f} "
                f"python code/main.py --input {requests_path} --output {csv_b} "
                f"(est=${est_b:.4f}, remaining_cap=${remaining_cap:.2f}, creative_cache={creative_cache_dir})"
            )
        else:
            if remaining_cap <= 0.0 or est_b > remaining_cap:
                raise RuntimeError(
                    f"Budget cap guard: estimated Model B ({args.model_b}) cost ${est_b:.4f} "
                    f"exceeds remaining budget cap ${remaining_cap:.4f} (cap=${args.budget_cap:.2f})."
                )
            traces_b = out_dir / slug_b / "traces"
            usage_b = out_dir / slug_b / "usage.jsonl"
            run_cache_b = out_dir / slug_b / ".cache"
            run_uncached_cost_b = _run_model_batch(
                model_name=args.model_b,
                requests_path=requests_path,
                out_csv=csv_b,
                traces_dir=traces_b,
                usage_path=usage_b,
                cache_dir=creative_cache_dir,
                run_cache_dir=run_cache_b,
                budget_cap_remaining_usd=remaining_cap,
                n_cases=n_cases,
                workers=args.workers,
                offline=args.offline,
                creative_offline=args.creative_offline,
            )
            metrics_b = evaluate_model_run(
                model_name=args.model_b,
                csv_path=csv_b,
                requests_path=requests_path,
                golden_path=golden_path,
                traces_dir=traces_b,
                usage_jsonl_path=usage_b,
            )
            if not args.offline:
                spent_usd += max(run_uncached_cost_b, metrics_b.estimated_total_cost_usd)
                if spent_usd > args.budget_cap:
                    raise RuntimeError(
                        f"Comparison spend ${spent_usd:.4f} exceeded --budget-cap=${args.budget_cap:.2f}."
                    )

    if args.dry_run and planned_est_usd > args.budget_cap:
        raise RuntimeError(
            f"Dry-run budget cap guard: estimated total spend ${planned_est_usd:.4f} exceeds --budget-cap=${args.budget_cap:.2f}."
        )

    if metrics_a is not None:
        switch_res = apply_switching_rule(metrics_a, metrics_b)
    else:
        switch_res = {
            "decision": "DRY_RUN_PLANNED",
            "reason": f"Dry-run planned {len(planned_commands)} run(s); est_total=${planned_est_usd:.4f} <= cap=${args.budget_cap:.2f}.",
            "alloc_delta_pts": None,
            "composite_delta_pts": None,
            "cost_reduction_pct": None,
        }

    md_report = render_markdown_report(
        metrics_a=metrics_a,
        metrics_b=metrics_b,
        switch_res=switch_res,
        budget_cap_usd=args.budget_cap,
        creative_cache_dir=creative_cache_dir,
        dry_run=args.dry_run,
        planned_commands=planned_commands,
        estimated_total_cost_usd=planned_est_usd if args.dry_run else None,
    )

    if args.out_md:
        out_md_path = Path(args.out_md)
        out_md_path.parent.mkdir(parents=True, exist_ok=True)
        out_md_path.write_text(md_report + "\n", encoding="utf-8", newline="\n")

    if args.json:
        payload = {
            "budget_cap_usd": args.budget_cap,
            "spent_usd": round(spent_usd, 4),
            "estimated_planned_usd": round(planned_est_usd, 4) if args.dry_run else None,
            "creative_cache_dir": str(creative_cache_dir) if creative_cache_dir else None,
            "dry_run": args.dry_run,
            "planned_commands": planned_commands,
            "model_a": asdict(metrics_a) if metrics_a is not None else None,
            "model_b": asdict(metrics_b) if metrics_b is not None else None,
            "switching_rule": switch_res,
        }
        print(json.dumps(payload, indent=2))
    else:
        print(md_report)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
