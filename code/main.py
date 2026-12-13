"""Mizan CLI entrypoint: async batch runner, resume, offline replay, and cost governor."""

from __future__ import annotations

import argparse
import asyncio
import csv
import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

CODE_DIR = Path(__file__).resolve().parent
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

from mizan import validators  # noqa: E402
from mizan.agent.assemble import write_output_csv  # noqa: E402
from mizan.agent.loop import CaseRunResult, run_case  # noqa: E402
from mizan.config import REPO_ROOT, Settings, get_settings, resolve_dataset_dir  # noqa: E402
from mizan.data import db  # noqa: E402
from mizan.llm.client import LLMClient, OfflineCacheMissError  # noqa: E402
from mizan.manifest import write_run_manifest  # noqa: E402
from mizan.schemas import OutputRow, Request  # noqa: E402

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
COST_GUARD_MIN_CASES = 37
COST_GUARD_TARGET_CASES = 500


class CostCapExceededError(RuntimeError):
    """Raised when projected 500-case cost exceeds settings.cost_cap_usd."""


def _model_rates_per_1m(model_name: str) -> tuple[float, float]:
    low = (model_name or "").strip().lower()
    if low in MODEL_PRICING_PER_1M:
        return MODEL_PRICING_PER_1M[low]
    if "lite" in low:
        return (0.075, 0.30)
    if "flash" in low:
        return (0.15, 0.60)
    return (0.15, 0.60)


def compute_usage_cost_usd(
    usage_ledger_path: Path,
    *,
    since_iso: str | None = None,
    include_cached: bool = False,
) -> tuple[float, int, int]:
    """Sum token counts and estimated USD cost from usage.jsonl."""
    if not usage_ledger_path.exists():
        return 0.0, 0, 0

    total_cost = 0.0
    total_in = 0
    total_out = 0
    for line in usage_ledger_path.read_text(encoding="utf-8").splitlines():
        raw = line.strip()
        if not raw:
            continue
        try:
            entry = json.loads(raw)
        except json.JSONDecodeError:
            continue
        ts = str(entry.get("timestamp") or "")
        if since_iso and ts and ts < since_iso:
            continue
        if not include_cached and bool(entry.get("cached", False)):
            continue
        in_tok = int(entry.get("input_tokens") or 0)
        out_tok = int(entry.get("output_tokens") or 0)
        in_rate, out_rate = _model_rates_per_1m(str(entry.get("model") or ""))
        total_in += in_tok
        total_out += out_tok
        total_cost += (in_tok * in_rate + out_tok * out_rate) / 1_000_000.0
    return total_cost, total_in, total_out


def check_cost_guard(
    usage_ledger_path: Path,
    completed_cases: int,
    *,
    since_iso: str | None = None,
    cost_cap_usd: float = 22.0,
    min_cases: int = COST_GUARD_MIN_CASES,
    target_cases: int = COST_GUARD_TARGET_CASES,
) -> float:
    """Project 500-case cost after `min_cases` and abort if projection exceeds `cost_cap_usd`."""
    total_cost, _, _ = compute_usage_cost_usd(usage_ledger_path, since_iso=since_iso)
    run_cap_raw = os.environ.get("MIZAN_RUN_COST_CAP_USD", "").strip()
    if run_cap_raw:
        run_cap = float(run_cap_raw)
        if total_cost > run_cap:
            raise CostCapExceededError(
                f"Run cost guard aborted at {completed_cases} cases: "
                f"measured=${total_cost:.4f} > run_cap=${run_cap:.2f}."
            )
    if completed_cases <= 0:
        return 0.0
    projected = (total_cost / completed_cases) * float(target_cases)
    if completed_cases >= min_cases and projected > cost_cap_usd:
        raise CostCapExceededError(
            f"Cost guard aborted at {completed_cases} cases: "
            f"measured=${total_cost:.4f}, projected_{target_cases}=${projected:.2f} > cap=${cost_cap_usd:.2f}."
        )
    return projected


def load_valid_existing_rows(output_path: Path) -> dict[str, OutputRow]:
    """Read an existing output CSV and return valid OutputRows keyed by case_id."""
    if not output_path.exists():
        return {}
    valid: dict[str, OutputRow] = {}
    with output_path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        if not reader.fieldnames or tuple(reader.fieldnames) != validators.EXPECTED_HEADER:
            return {}
        for row in reader:
            res = validators.validate_csv_row(row)
            if res.ok:
                cid = (row.get("case_id") or "").strip()
                if cid:
                    valid[cid] = OutputRow(
                        case_id=cid,
                        allocations_json=row["allocations_json"],
                        unallocated_budget_usd=row["unallocated_budget_usd"],
                        decision_metrics_json=row["decision_metrics_json"],
                        creative_recommendations_json=row["creative_recommendations_json"],
                        comparisons_json=row["comparisons_json"],
                        evidence_refs_json=row["evidence_refs_json"],
                        rationale=row["rationale"],
                    )
    return valid


def _select_requests(args: argparse.Namespace, dataset_dir: Path) -> tuple[list[Request], list[Request], Path]:
    input_path = Path(args.input) if args.input else (dataset_dir / "marketing_requests.csv")
    all_requests = db.load_requests(csv_path=input_path, dataset_dir=dataset_dir)
    requests = list(all_requests)
    if args.cases:
        wanted = [c.strip() for c in args.cases.split(",") if c.strip()]
        wanted_set = set(wanted)
        by_id = {r.case_id: r for r in all_requests}
        missing = [c for c in wanted if c not in by_id]
        if missing:
            raise KeyError(f"Requested case_id(s) not found in {input_path}: {missing}")
        requests = [r for r in all_requests if r.case_id in wanted_set]
    if args.limit is not None:
        requests = requests[: max(0, int(args.limit))]
    return requests, all_requests, input_path


async def _run_batch(
    *,
    pending_requests: list[Request],
    total_selected: int,
    already_done_count: int,
    settings: Settings,
    dataset_dir: Path,
    input_path: Path,
    workers: int,
    batch_started_iso: str,
    results_out: dict[str, OutputRow] | None = None,
    on_checkpoint: Callable[[], None] | None = None,
    checkpoint_interval: int = 10,
) -> dict[str, OutputRow]:
    sem = asyncio.Semaphore(max(1, workers))
    client = LLMClient(settings)
    results_map = results_out if results_out is not None else {}
    completed = 0

    async def _worker(req: Request) -> tuple[Request, CaseRunResult]:
        async with sem:
            res = await asyncio.to_thread(
                run_case,
                req.case_id,
                client=client,
                settings=settings,
                dataset_dir=dataset_dir,
                requests_csv=input_path,
                write_trace=True,
            )
            return req, res

    tasks = [asyncio.create_task(_worker(req)) for req in pending_requests]
    try:
        for coro in asyncio.as_completed(tasks):
            req, res = await coro
            completed += 1
            results_map[req.case_id] = res.output_row
            alloc_sum = sum(a.allocation_usd for a in res.plan.allocations)
            idx = already_done_count + completed
            print(
                f"[{idx}/{total_selected}] {req.case_id} | "
                f"alloc=${alloc_sum:.2f} unalloc=${res.plan.unallocated_budget_usd:.2f} | "
                f"degraded={res.trace.degraded} | "
                f"tokens={res.trace.total_input_tokens}in/{res.trace.total_output_tokens}out | "
                f"valid={res.validation.ok}",
                flush=True,
            )
            check_cost_guard(
                settings.usage_ledger_path,
                completed,
                since_iso=batch_started_iso,
                cost_cap_usd=settings.cost_cap_usd,
            )
            if on_checkpoint is not None and checkpoint_interval > 0 and completed % checkpoint_interval == 0:
                on_checkpoint()
    finally:
        pending_tasks = [t for t in tasks if not t.done()]
        for t in pending_tasks:
            t.cancel()
        if pending_tasks:
            await asyncio.gather(*pending_tasks, return_exceptions=True)

    return results_map


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Mizan campaign budget allocation agent")
    p.add_argument("--limit", type=int, default=None, help="Run at most N requests")
    p.add_argument("--cases", type=str, default=None, help="Comma-separated case_ids")
    p.add_argument("--input", type=str, default=None, help="Input CSV path (default: dataset/marketing_requests.csv)")
    p.add_argument("--output", type=str, default=None, help="Output CSV path (default: output.csv)")
    p.add_argument("--workers", type=int, default=8, help="Concurrent worker count")
    p.add_argument("--resume", action="store_true", help="Skip cases already valid in output CSV")
    p.add_argument("--rerun-degraded", action="store_true", help="With --resume, re-run rows marked degraded in traces or rationale")
    p.add_argument("--offline", action="store_true", help="Replay from cache only; fail on cache miss")
    return p


def _is_degraded_row(cid: str, row: OutputRow, traces_dir: Path) -> bool:
    trace_path = traces_dir / f"{cid}.jsonl"
    if trace_path.exists():
        try:
            first = trace_path.read_text(encoding="utf-8").splitlines()[0]
            if bool(json.loads(first).get("degraded", False)):
                return True
        except Exception:
            pass
    return "[Deterministic fallback:" in (row.rationale or "")


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    settings = get_settings(offline=True if args.offline else None)
    dataset_dir = settings.dataset_dir
    output_path = Path(args.output) if args.output else (REPO_ROOT / "output.csv")

    requests, all_requests, input_path = _select_requests(args, dataset_dir)
    if not requests:
        print("No matching requests to process.")
        if not (args.resume and output_path.exists()):
            write_output_csv([], output_path)
        return 0

    existing_valid: dict[str, OutputRow] = {}
    if args.resume:
        existing_valid = load_valid_existing_rows(output_path)
        if args.rerun_degraded and existing_valid:
            degraded_cids = [
                cid for cid, row in existing_valid.items()
                if _is_degraded_row(cid, row, settings.traces_dir)
            ]
            for cid in degraded_cids:
                del existing_valid[cid]
            if degraded_cids:
                print(f"Rerunning {len(degraded_cids)} previously degraded case(s): {degraded_cids[:10]}", flush=True)

    pending = [r for r in requests if r.case_id not in existing_valid]
    if existing_valid:
        print(f"Resuming: {len(existing_valid)} valid row(s) preserved, {len(pending)} pending.", flush=True)

    batch_started_iso = datetime.now(timezone.utc).isoformat()
    new_rows: dict[str, OutputRow] = {}
    exit_code = 0

    def _collect_merged_rows() -> list[OutputRow]:
        ordered_source = all_requests if existing_valid else requests
        merged: list[OutputRow] = []
        seen_ids: set[str] = set()
        for req in ordered_source:
            row = new_rows.get(req.case_id) or existing_valid.get(req.case_id)
            if row is not None:
                merged.append(row)
                seen_ids.add(req.case_id)
        for cid, row in existing_valid.items():
            if cid not in seen_ids:
                merged.append(row)
        return merged

    try:
        if pending:
            asyncio.run(
                _run_batch(
                    pending_requests=pending,
                    total_selected=len(requests),
                    already_done_count=len(requests) - len(pending),
                    settings=settings,
                    dataset_dir=dataset_dir,
                    input_path=input_path,
                    workers=args.workers,
                    batch_started_iso=batch_started_iso,
                    results_out=new_rows,
                    on_checkpoint=lambda: write_output_csv(_collect_merged_rows(), output_path),
                )
            )
    except (CostCapExceededError, OfflineCacheMissError) as exc:
        print(f"ABORT: {exc}", file=sys.stderr, flush=True)
        exit_code = 2
    finally:
        merged_rows = _collect_merged_rows()
        if merged_rows or exit_code == 0:
            write_output_csv(merged_rows, output_path)

    if exit_code == 0:
        covers_all = len(merged_rows) == len(all_requests) and args.limit is None and args.cases is None
        val_res = validators.validate_output_csv(
            output_path,
            requests_csv_path=input_path if covers_all else None,
            expected_count=len(merged_rows),
        )
        total_cost, total_in, total_out = compute_usage_cost_usd(
            settings.usage_ledger_path, since_iso=batch_started_iso
        )
        print(
            f"DONE: wrote {len(merged_rows)} row(s) to {output_path} | "
            f"csv_valid={val_res.ok} | uncached_tokens={total_in}in/{total_out}out | "
            f"est_cost=${total_cost:.4f}",
            flush=True,
        )
        if not val_res.ok:
            for err in val_res.errors[:10]:
                print(f"CSV_VALIDATION_ERROR: {err}", file=sys.stderr, flush=True)
            return 1
        write_run_manifest(
            output_path,
            settings=settings,
            dataset_dir=dataset_dir,
            run_started_at=batch_started_iso,
            run_finished_at=datetime.now(timezone.utc).isoformat(),
        )

    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
