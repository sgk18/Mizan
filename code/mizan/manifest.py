"""Run manifest generation for Mizan batch executions (no secrets or credentials)."""

from __future__ import annotations

import csv
import hashlib
import json
import os
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from uuid import uuid4

from mizan.config import CODE_DIR, REPO_ROOT, Settings, get_settings, resolve_dataset_dir

MANIFEST_FILENAME = "RUN_MANIFEST.json"
_TOP_LEVEL_DATASET_EXTS = {".csv", ".sqlite"}


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            chunk = f.read(1024 * 1024)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _git_info(repo_root: Path) -> tuple[str, bool]:
    """Return (git_commit, git_dirty) for repo_root without failing outside git."""
    commit = "unknown"
    dirty = False
    try:
        res = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=str(repo_root),
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        if res.returncode == 0 and res.stdout.strip():
            commit = res.stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return commit, dirty

    try:
        st = subprocess.run(
            ["git", "status", "--porcelain"],
            cwd=str(repo_root),
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        if st.returncode == 0:
            dirty = bool(st.stdout.strip())
    except (OSError, subprocess.SubprocessError):
        pass

    return commit, dirty


def compute_dataset_hashes(dataset_dir: str | Path | None = None) -> dict[str, str]:
    """Compute SHA-256 hashes for top-level dataset CSV and SQLite files."""
    ds = resolve_dataset_dir(dataset_dir)
    if not ds.exists():
        return {}
    hashes: dict[str, str] = {}
    for p in sorted(ds.iterdir(), key=lambda x: x.name):
        if p.is_file() and p.suffix.lower() in _TOP_LEVEL_DATASET_EXTS:
            hashes[p.name] = _sha256_file(p)
    return hashes


def compute_prompt_hashes(prompts_dir: str | Path | None = None) -> dict[str, str]:
    """Compute SHA-256 hashes for prompt markdown files under code/mizan/prompts/."""
    pdir = Path(prompts_dir) if prompts_dir is not None else (CODE_DIR / "mizan" / "prompts")
    if not pdir.exists():
        return {}
    hashes: dict[str, str] = {}
    for p in sorted(pdir.glob("*.md"), key=lambda x: x.name):
        if p.is_file():
            hashes[p.name] = _sha256_file(p)
    return hashes


def _parse_iso_dt(raw: str) -> datetime | None:
    s = raw.strip()
    if not s:
        return None
    try:
        dt = datetime.fromisoformat(s.replace("Z", "+00:00"))
    except ValueError:
        return None
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt


def _aggregate_usage_ledger(
    usage_ledger_path: Path,
    *,
    since_iso: str | None = None,
) -> tuple[int, float, int, int]:
    """Return (llm_calls_count, cache_hit_rate, total_input_tokens, total_output_tokens)."""
    if not usage_ledger_path.exists():
        return 0, 0.0, 0, 0

    since_dt = _parse_iso_dt(since_iso) if since_iso else None
    calls = 0
    cached_calls = 0
    total_in = 0
    total_out = 0
    for line in usage_ledger_path.read_text(encoding="utf-8", errors="replace").splitlines():
        raw = line.strip()
        if not raw:
            continue
        try:
            entry = json.loads(raw)
        except json.JSONDecodeError:
            continue
        ts = str(entry.get("timestamp") or "")
        if since_iso and ts:
            ts_dt = _parse_iso_dt(ts)
            if since_dt is not None and ts_dt is not None:
                if ts_dt < since_dt:
                    continue
            elif ts < since_iso:
                continue
        calls += 1
        if bool(entry.get("cached", False)):
            cached_calls += 1
        total_in += int(entry.get("input_tokens") or 0)
        total_out += int(entry.get("output_tokens") or 0)

    hit_rate = round(cached_calls / calls, 4) if calls > 0 else 0.0
    return calls, hit_rate, total_in, total_out


def _count_output_rows_and_degraded(
    output_path: Path | None,
    traces_dir: Path | None,
) -> tuple[int, int]:
    """Count rows in output CSV and degraded cases via traces or rationale marker."""
    if output_path is None or not output_path.exists():
        return 0, 0

    row_count = 0
    degraded_count = 0
    with output_path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            row_count += 1
            cid = (row.get("case_id") or "").strip()
            is_deg = False
            if traces_dir is not None and cid:
                tpath = traces_dir / f"{cid}.jsonl"
                if tpath.exists():
                    try:
                        first_line = tpath.read_text(encoding="utf-8").splitlines()[0]
                        is_deg = bool(json.loads(first_line).get("degraded", False))
                    except Exception:
                        is_deg = False
            if not is_deg and "[Deterministic fallback:" in (row.get("rationale") or ""):
                is_deg = True
            if is_deg:
                degraded_count += 1
    return row_count, degraded_count


def build_run_manifest(
    *,
    settings: Settings | None = None,
    dataset_dir: str | Path | None = None,
    prompts_dir: str | Path | None = None,
    repo_root: str | Path | None = None,
    run_started_at: str | None = None,
    run_finished_at: str | None = None,
    row_count: int | None = None,
    degraded_count: int | None = None,
    llm_calls_count: int | None = None,
    cache_hit_rate: float | None = None,
    total_input_tokens: int | None = None,
    total_output_tokens: int | None = None,
    usage_ledger_path: str | Path | None = None,
    output_path: str | Path | None = None,
    traces_dir: str | Path | None = None,
    lessons_version: str | None = None,
) -> dict[str, Any]:
    """Assemble a secret-free RUN_MANIFEST dictionary describing a run."""
    cfg = settings or get_settings()
    root = Path(repo_root) if repo_root is not None else REPO_ROOT
    ds_dir = resolve_dataset_dir(dataset_dir) if dataset_dir is not None else cfg.dataset_dir
    ledger_path = Path(usage_ledger_path) if usage_ledger_path is not None else cfg.usage_ledger_path
    tr_dir = Path(traces_dir) if traces_dir is not None else cfg.traces_dir
    out_path = Path(output_path) if output_path is not None else None

    started = run_started_at or _now_iso()
    finished = run_finished_at or _now_iso()

    git_commit, git_dirty = _git_info(root)
    dataset_hashes = compute_dataset_hashes(ds_dir)
    prompt_hashes = compute_prompt_hashes(prompts_dir)

    if (
        llm_calls_count is None
        or cache_hit_rate is None
        or total_input_tokens is None
        or total_output_tokens is None
    ):
        agg_calls, agg_hit_rate, agg_in, agg_out = _aggregate_usage_ledger(
            ledger_path,
            since_iso=run_started_at,
        )
    else:
        agg_calls, agg_hit_rate, agg_in, agg_out = 0, 0.0, 0, 0

    final_calls = int(llm_calls_count) if llm_calls_count is not None else agg_calls
    final_hit_rate = round(float(cache_hit_rate), 4) if cache_hit_rate is not None else agg_hit_rate
    final_in = int(total_input_tokens) if total_input_tokens is not None else agg_in
    final_out = int(total_output_tokens) if total_output_tokens is not None else agg_out

    if row_count is None or degraded_count is None:
        inferred_rows, inferred_deg = _count_output_rows_and_degraded(out_path, tr_dir)
    else:
        inferred_rows, inferred_deg = 0, 0

    final_rows = int(row_count) if row_count is not None else inferred_rows
    final_deg = int(degraded_count) if degraded_count is not None else inferred_deg

    return {
        "git_commit": git_commit,
        "git_dirty": bool(git_dirty),
        "dataset_hashes": dataset_hashes,
        "models": {
            "planner": str(cfg.model_planner),
            "vision": str(cfg.model_vision),
            "critic": str(cfg.model_critic),
            "judge": str(cfg.model_judge),
        },
        "prompt_hashes": prompt_hashes,
        "lessons_version": lessons_version,
        "cache_hit_rate": final_hit_rate,
        "llm_calls_count": final_calls,
        "total_input_tokens": final_in,
        "total_output_tokens": final_out,
        "run_started_at": started,
        "run_finished_at": finished,
        "row_count": final_rows,
        "degraded_count": final_deg,
    }


def write_run_manifest(
    output_path: str | Path,
    *,
    manifest: dict[str, Any] | None = None,
    **kwargs: Any,
) -> Path:
    """Write RUN_MANIFEST.json atomically beside `output_path` and return its path."""
    out = Path(output_path).resolve()
    out.parent.mkdir(parents=True, exist_ok=True)
    manifest_path = out.parent / MANIFEST_FILENAME

    payload = (
        manifest
        if manifest is not None
        else build_run_manifest(output_path=out, **kwargs)
    )
    tmp = manifest_path.with_name(f"{manifest_path.name}.{uuid4().hex}.tmp")
    tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=True) + "\n", encoding="utf-8", newline="\n")
    os.replace(tmp, manifest_path)
    return manifest_path
