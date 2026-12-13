"""Field-level golden comparison against dataset/sample_output.csv."""

from __future__ import annotations

import csv
import json
import re
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

_WORD_RE = re.compile(r"[a-z0-9_.-]+", re.IGNORECASE)


class CaseGoldenDiff(BaseModel):
    model_config = ConfigDict(extra="forbid")

    case_id: str
    allocations_exact: bool
    allocations_jaccard: float
    allocations_l1_usd: float
    unallocated_match: bool
    decision_metrics_match: bool
    creative_match: bool
    comparisons_match: bool
    evidence_refs_jaccard: float
    rationale_token_f1: float
    notes: list[str] = Field(default_factory=list)


class GoldenDiffReport(BaseModel):
    model_config = ConfigDict(extra="forbid")

    matched_cases: int
    per_column_scores: dict[str, float] = Field(default_factory=dict)
    per_case: list[CaseGoldenDiff] = Field(default_factory=list)

    def to_markdown(self) -> str:
        if self.matched_cases == 0:
            return "## Golden Comparison\n\nNo overlapping `case_id`s found with golden `sample_output.csv`.\n"
        lines = [
            f"## Golden Comparison (`sample_output.csv`, {self.matched_cases} matched case(s))",
            "",
            "| Column / Metric | Match Score |",
            "| --- | --- |",
        ]
        for col, score in self.per_column_scores.items():
            if col == "allocations_avg_l1_usd":
                lines.append(f"| `{col}` | ${score:.2f} |")
            else:
                lines.append(f"| `{col}` | {score * 100.0:.1f}% |")
        mismatches = [c for c in self.per_case if not c.allocations_exact or not c.unallocated_match]
        if mismatches:
            lines.append("")
            lines.append(
                "Allocation differences vs golden: "
                + ", ".join(
                    f"`{c.case_id}` (L1=${c.allocations_l1_usd:.2f})"
                    for c in mismatches[:15]
                )
            )
            if len(mismatches) > 15:
                lines.append(f"(+{len(mismatches) - 15} more)")
        lines.append("")
        return "\n".join(lines)


def _alloc_map(raw_json: str) -> dict[tuple[str, str], float]:
    out: dict[tuple[str, str], float] = {}
    for item in json.loads(raw_json or "[]"):
        aid = str(item.get("ad_variant_id") or "")
        sid = str((item.get("scope") or {}).get("scope_id") or "")
        amt = float(item.get("allocation_usd") or 0.0)
        if amt > 0:
            out[(aid, sid)] = round(out.get((aid, sid), 0.0) + amt, 2)
    return out


def _dm_map(raw_json: str) -> dict[tuple[str, str], dict[str, Any]]:
    out: dict[tuple[str, str], dict[str, Any]] = {}
    for item in json.loads(raw_json or "[]"):
        aid = str(item.get("ad_variant_id") or "")
        sid = str((item.get("scope") or {}).get("scope_id") or "")
        out[(aid, sid)] = item
    return out


def _num_close(a: Any, b: Any, tol: float = 0.02) -> bool:
    if a is None and b is None:
        return True
    if a is None or b is None:
        return False
    return abs(float(a) - float(b)) <= tol


def _dm_match(pred_raw: str, gold_raw: str) -> bool:
    pred = _dm_map(pred_raw)
    gold = _dm_map(gold_raw)
    if set(pred.keys()) != set(gold.keys()):
        return False
    for k, g in gold.items():
        p = pred[k]
        gp, pp = g.get("primary") or {}, p.get("primary") or {}
        gs, ps = g.get("secondary") or {}, p.get("secondary") or {}
        if gp.get("status") != pp.get("status") or not _num_close(gp.get("value"), pp.get("value")):
            return False
        if gs.get("status") != ps.get("status") or gs.get("meets_limit") != ps.get("meets_limit"):
            return False
        if not _num_close(gs.get("value"), ps.get("value")):
            return False
    return True


def _creative_match(pred_raw: str, gold_raw: str) -> bool:
    pred = json.loads(pred_raw or "[]")
    gold = json.loads(gold_raw or "[]")
    if bool(pred) != bool(gold):
        return False
    if not pred and not gold:
        return True
    pred_ads = {x.get("ad_variant_id") for x in pred}
    gold_ads = {x.get("ad_variant_id") for x in gold}
    return bool(pred_ads & gold_ads) or pred_ads == gold_ads


def _comp_match(pred_raw: str, gold_raw: str) -> bool:
    pred = json.loads(pred_raw or "[]")
    gold = json.loads(gold_raw or "[]")
    pred_sig = sorted(
        (c.get("status"), c.get("comparison_id"), c.get("fits_budget"), c.get("fits_deadline"))
        for c in pred
    )
    gold_sig = sorted(
        (c.get("status"), c.get("comparison_id"), c.get("fits_budget"), c.get("fits_deadline"))
        for c in gold
    )
    if pred_sig == gold_sig:
        return True
    # Allow minor difference when status + comparison_id match on analyzed and proposed count matches.
    p_an = sorted((c.get("comparison_id") or "") for c in pred if c.get("status") == "analyzed")
    g_an = sorted((c.get("comparison_id") or "") for c in gold if c.get("status") == "analyzed")
    p_pr = sum(1 for c in pred if c.get("status") == "proposed")
    g_pr = sum(1 for c in gold if c.get("status") == "proposed")
    return p_an == g_an and p_pr == g_pr


def _token_f1(a: str, b: str) -> float:
    ta = set(_WORD_RE.findall((a or "").lower()))
    tb = set(_WORD_RE.findall((b or "").lower()))
    if not ta and not tb:
        return 1.0
    if not ta or not tb:
        return 0.0
    inter = len(ta & tb)
    prec = inter / len(ta)
    rec = inter / len(tb)
    if prec + rec == 0:
        return 0.0
    return round(2.0 * prec * rec / (prec + rec), 4)


def compare_against_golden(
    output_csv_path: str | Path,
    golden_csv_path: str | Path,
) -> GoldenDiffReport:
    """Compare output CSV rows against golden sample_output.csv by case_id."""
    out_path = Path(output_csv_path)
    gold_path = Path(golden_csv_path)
    if not out_path.exists() or not gold_path.exists():
        return GoldenDiffReport(matched_cases=0)

    with out_path.open("r", encoding="utf-8", newline="") as f:
        pred_rows = {
            (r.get("case_id") or "").strip(): r
            for r in csv.DictReader(f)
            if (r.get("case_id") or "").strip()
        }
    with gold_path.open("r", encoding="utf-8", newline="") as f:
        gold_rows = [
            r for r in csv.DictReader(f)
            if (r.get("case_id") or "").strip() in pred_rows
        ]

    if not gold_rows:
        return GoldenDiffReport(matched_cases=0)

    per_case: list[CaseGoldenDiff] = []
    for g in gold_rows:
        cid = g["case_id"].strip()
        p = pred_rows[cid]

        p_alloc = _alloc_map(p["allocations_json"])
        g_alloc = _alloc_map(g["allocations_json"])
        all_keys = set(p_alloc.keys()) | set(g_alloc.keys())
        inter_keys = set(p_alloc.keys()) & set(g_alloc.keys())
        jacc = (len(inter_keys) / len(all_keys)) if all_keys else 1.0
        l1 = sum(abs(p_alloc.get(k, 0.0) - g_alloc.get(k, 0.0)) for k in all_keys)
        alloc_exact = (set(p_alloc.keys()) == set(g_alloc.keys())) and l1 <= 0.01 * max(1, len(all_keys))

        p_unalloc = float(p["unallocated_budget_usd"])
        g_unalloc = float(g["unallocated_budget_usd"])
        unalloc_ok = abs(p_unalloc - g_unalloc) <= 0.01

        dm_ok = _dm_match(p["decision_metrics_json"], g["decision_metrics_json"])
        cr_ok = _creative_match(p["creative_recommendations_json"], g["creative_recommendations_json"])
        cp_ok = _comp_match(p["comparisons_json"], g["comparisons_json"])

        p_refs = {x.get("source_id") for x in json.loads(p["evidence_refs_json"] or "[]") if x.get("source_id")}
        g_refs = {x.get("source_id") for x in json.loads(g["evidence_refs_json"] or "[]") if x.get("source_id")}
        ev_union = p_refs | g_refs
        ev_jacc = (len(p_refs & g_refs) / len(ev_union)) if ev_union else 1.0

        rat_f1 = _token_f1(p.get("rationale") or "", g.get("rationale") or "")
        notes: list[str] = []
        if not alloc_exact:
            notes.append(f"alloc_l1=${l1:.2f}")
        if not unalloc_ok:
            notes.append(f"unalloc={p_unalloc:.2f} vs gold={g_unalloc:.2f}")
        if not dm_ok:
            notes.append("decision_metrics_diff")

        per_case.append(
            CaseGoldenDiff(
                case_id=cid,
                allocations_exact=alloc_exact,
                allocations_jaccard=round(jacc, 4),
                allocations_l1_usd=round(l1, 2),
                unallocated_match=unalloc_ok,
                decision_metrics_match=dm_ok,
                creative_match=cr_ok,
                comparisons_match=cp_ok,
                evidence_refs_jaccard=round(ev_jacc, 4),
                rationale_token_f1=rat_f1,
                notes=notes,
            )
        )

    n = float(len(per_case))
    scores = {
        "allocations_exact_match": round(sum(1 for c in per_case if c.allocations_exact) / n, 4),
        "allocations_jaccard": round(sum(c.allocations_jaccard for c in per_case) / n, 4),
        "allocations_avg_l1_usd": round(sum(c.allocations_l1_usd for c in per_case) / n, 2),
        "unallocated_budget_usd_match": round(sum(1 for c in per_case if c.unallocated_match) / n, 4),
        "decision_metrics_json_match": round(sum(1 for c in per_case if c.decision_metrics_match) / n, 4),
        "creative_recommendations_json_match": round(sum(1 for c in per_case if c.creative_match) / n, 4),
        "comparisons_json_match": round(sum(1 for c in per_case if c.comparisons_match) / n, 4),
        "evidence_refs_jaccard": round(sum(c.evidence_refs_jaccard for c in per_case) / n, 4),
        "rationale_token_f1": round(sum(c.rationale_token_f1 for c in per_case) / n, 4),
    }
    return GoldenDiffReport(matched_cases=len(per_case), per_column_scores=scores, per_case=per_case)
