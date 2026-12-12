"""Compare a generated output.csv against dataset/sample_output.csv per column."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any


def _norm_allocs(raw: str) -> list[tuple[str, str, float]]:
    items = json.loads(raw or "[]")
    out = []
    for item in items:
        ad_id = item.get("ad_variant_id", "")
        scope_id = (item.get("scope") or {}).get("scope_id", "")
        amt = round(float(item.get("allocation_usd", 0)), 2)
        out.append((ad_id, scope_id, amt))
    return sorted(out)


def _norm_metrics(raw: str) -> dict[tuple[str, str], dict[str, Any]]:
    items = json.loads(raw or "[]")
    out: dict[tuple[str, str], dict[str, Any]] = {}
    for item in items:
        ad_id = item.get("ad_variant_id", "")
        scope_id = (item.get("scope") or {}).get("scope_id", "")
        p = item.get("primary") or {}
        s = item.get("secondary") or {}
        out[(ad_id, scope_id)] = {
            "p_val": None if p.get("value") is None else round(float(p["value"]), 2),
            "p_status": p.get("status"),
            "s_val": None if s.get("value") is None else round(float(s["value"]), 2),
            "s_status": s.get("status"),
            "s_meets": s.get("meets_limit"),
        }
    return out


def score_files(pred_path: Path, golden_path: Path) -> dict[str, Any]:
    with golden_path.open(newline="", encoding="utf-8") as f:
        golden = {r["case_id"]: r for r in csv.DictReader(f)}
    with pred_path.open(newline="", encoding="utf-8") as f:
        pred = {r["case_id"]: r for r in csv.DictReader(f)}

    common = sorted(set(golden) & set(pred))
    n = len(common)
    if n == 0:
        return {"matched_cases": 0, "error": "No overlapping case_ids"}

    alloc_exact = 0
    unalloc_exact = 0
    metrics_exact = 0
    creative_presence_match = 0
    comp_presence_match = 0
    ev_recall_sum = 0.0
    mismatches: list[dict[str, Any]] = []

    for cid in common:
        g = golden[cid]
        p = pred[cid]

        ga, pa = _norm_allocs(g["allocations_json"]), _norm_allocs(p["allocations_json"])
        a_ok = ga == pa
        if a_ok:
            alloc_exact += 1

        gu = round(float(g["unallocated_budget_usd"]), 2)
        pu = round(float(p["unallocated_budget_usd"]), 2)
        u_ok = abs(gu - pu) <= 0.01
        if u_ok:
            unalloc_exact += 1

        gm, pm = _norm_metrics(g["decision_metrics_json"]), _norm_metrics(p["decision_metrics_json"])
        m_ok = gm == pm
        if m_ok:
            metrics_exact += 1

        gc = json.loads(g["creative_recommendations_json"] or "[]")
        pc = json.loads(p["creative_recommendations_json"] or "[]")
        if bool(gc) == bool(pc):
            creative_presence_match += 1

        gcomp = json.loads(g["comparisons_json"] or "[]")
        pcomp = json.loads(p["comparisons_json"] or "[]")
        g_statuses = sorted(x.get("status", "") for x in gcomp)
        p_statuses = sorted(x.get("status", "") for x in pcomp)
        if g_statuses == p_statuses:
            comp_presence_match += 1

        g_refs = {x.get("source_id") for x in json.loads(g["evidence_refs_json"] or "[]")}
        p_refs = {x.get("source_id") for x in json.loads(p["evidence_refs_json"] or "[]")}
        if g_refs:
            ev_recall_sum += len(g_refs & p_refs) / len(g_refs)
        else:
            ev_recall_sum += 1.0

        if not (a_ok and u_ok and m_ok):
            mismatches.append(
                {
                    "case_id": cid,
                    "alloc_ok": a_ok,
                    "unalloc_ok": u_ok,
                    "metrics_ok": m_ok,
                    "golden_alloc": ga,
                    "pred_alloc": pa,
                }
            )

    return {
        "matched_cases": n,
        "allocations_exact": f"{alloc_exact}/{n} ({alloc_exact / n * 100:.1f}%)",
        "unallocated_exact": f"{unalloc_exact}/{n} ({unalloc_exact / n * 100:.1f}%)",
        "decision_metrics_exact": f"{metrics_exact}/{n} ({metrics_exact / n * 100:.1f}%)",
        "creative_presence_match": f"{creative_presence_match}/{n} ({creative_presence_match / n * 100:.1f}%)",
        "comparisons_status_match": f"{comp_presence_match}/{n} ({comp_presence_match / n * 100:.1f}%)",
        "evidence_source_recall_avg": f"{ev_recall_sum / n * 100:.1f}%",
        "mismatches": mismatches,
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--pred", default="output.csv", help="Predicted output CSV")
    parser.add_argument("--golden", default="dataset/sample_output.csv", help="Golden sample CSV")
    args = parser.parse_args()
    res = score_files(Path(args.pred), Path(args.golden))
    print(json.dumps(res, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
