"""Read-only SQLite and CSV access helpers for the dataset."""

from __future__ import annotations

import csv
import sqlite3
from pathlib import Path
from typing import Any

from mizan.config import resolve_dataset_dir
from mizan.schemas import Request


def open_readonly(db_name: str, dataset_dir: str | Path | None = None) -> sqlite3.Connection:
    """Open a dataset SQLite file in strict read-only URI mode."""
    base = resolve_dataset_dir(dataset_dir)
    path = (base / db_name).resolve()
    if not path.exists():
        raise FileNotFoundError(f"SQLite file not found: {path}")
    conn = sqlite3.connect(f"file:{path.as_posix()}?mode=ro", uri=True)
    conn.row_factory = sqlite3.Row
    return conn


def query_all(
    db_name: str,
    sql: str,
    params: tuple[Any, ...] = (),
    dataset_dir: str | Path | None = None,
) -> list[dict[str, Any]]:
    """Execute a read-only SELECT query and return rows as dicts."""
    with open_readonly(db_name, dataset_dir=dataset_dir) as conn:
        rows = conn.execute(sql, params).fetchall()
        return [dict(r) for r in rows]


def query_one(
    db_name: str,
    sql: str,
    params: tuple[Any, ...] = (),
    dataset_dir: str | Path | None = None,
) -> dict[str, Any] | None:
    """Execute a read-only SELECT query and return the first row or None."""
    with open_readonly(db_name, dataset_dir=dataset_dir) as conn:
        row = conn.execute(sql, params).fetchone()
        return dict(row) if row is not None else None


def _parse_optional_float(raw: str | None) -> float | None:
    if raw is None:
        return None
    stripped = raw.strip()
    if not stripped:
        return None
    return float(stripped)


def _row_to_request(row: dict[str, str]) -> Request:
    return Request(
        case_id=row["case_id"].strip(),
        campaign_id=row["campaign_id"].strip(),
        question=row["question"].strip(),
        as_of=row["as_of"].strip(),
        decision_deadline=row["decision_deadline"].strip(),
        budget_usd=float(row["budget_usd"]),
        objective=row["objective"].strip(),  # type: ignore[arg-type]
        success_event=row["success_event"].strip(),
        outcome_value_usd=_parse_optional_float(row.get("outcome_value_usd")),
        incentive_cost_usd=_parse_optional_float(row.get("incentive_cost_usd")),
        secondary_metric=row["secondary_metric"].strip(),
        secondary_operator=row["secondary_operator"].strip(),  # type: ignore[arg-type]
        secondary_limit_pct=float(row["secondary_limit_pct"]),
    )


def load_requests(
    csv_path: str | Path | None = None,
    dataset_dir: str | Path | None = None,
) -> list[Request]:
    """Load marketing requests from a CSV file (defaults to marketing_requests.csv)."""
    if csv_path is not None:
        path = Path(csv_path)
    else:
        path = resolve_dataset_dir(dataset_dir) / "marketing_requests.csv"
    if not path.exists():
        raise FileNotFoundError(f"Requests CSV not found: {path}")
    with path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        return [_row_to_request(row) for row in reader]


def load_request(
    case_id: str,
    csv_path: str | Path | None = None,
    dataset_dir: str | Path | None = None,
) -> Request:
    """Load a single Request by case_id from explicit CSV or dataset request CSVs."""
    if csv_path is not None:
        for req in load_requests(csv_path=csv_path, dataset_dir=dataset_dir):
            if req.case_id == case_id:
                return req
        raise KeyError(f"case_id {case_id!r} not found in {csv_path}")

    base = resolve_dataset_dir(dataset_dir)
    for filename in ("marketing_requests.csv", "sample_marketing_requests.csv"):
        candidate = base / filename
        if not candidate.exists():
            continue
        for req in load_requests(csv_path=candidate, dataset_dir=base):
            if req.case_id == case_id:
                return req
    raise KeyError(f"case_id {case_id!r} not found in marketing_requests.csv or sample_marketing_requests.csv")


def fetch_case_scopes(case_id: str, dataset_dir: str | Path | None = None) -> list[dict[str, Any]]:
    """Fetch all scope rows belonging to a case."""
    return query_all(
        "case_scopes.sqlite",
        "SELECT * FROM case_scopes WHERE case_id = ? ORDER BY scope_id",
        (case_id,),
        dataset_dir=dataset_dir,
    )


def fetch_scopes_by_ids(
    scope_ids: list[str], dataset_dir: str | Path | None = None
) -> list[dict[str, Any]]:
    """Fetch scope rows for a list of scope_ids."""
    if not scope_ids:
        return []
    placeholders = ",".join("?" * len(scope_ids))
    return query_all(
        "case_scopes.sqlite",
        f"SELECT * FROM case_scopes WHERE scope_id IN ({placeholders}) ORDER BY scope_id",
        tuple(scope_ids),
        dataset_dir=dataset_dir,
    )


def fetch_ads_by_ids(
    ad_ids: list[str], dataset_dir: str | Path | None = None
) -> dict[str, dict[str, Any]]:
    """Fetch ad catalog rows indexed by ad_id."""
    if not ad_ids:
        return {}
    placeholders = ",".join("?" * len(ad_ids))
    rows = query_all(
        "ads.sqlite",
        f"SELECT * FROM ads WHERE ad_id IN ({placeholders})",
        tuple(ad_ids),
        dataset_dir=dataset_dir,
    )
    return {r["ad_id"]: r for r in rows}


def fetch_campaign_peer_ads(
    campaign_id: str, dataset_dir: str | Path | None = None
) -> list[dict[str, Any]]:
    """Fetch all peer ads associated with a campaign_id."""
    return query_all(
        "ads.sqlite",
        "SELECT * FROM ads WHERE campaign_id = ? AND ad_source = 'peer' ORDER BY ad_id",
        (campaign_id,),
        dataset_dir=dataset_dir,
    )


def fetch_deliveries_for_scopes(
    scope_ids: list[str],
    as_of: str,
    dataset_dir: str | Path | None = None,
) -> list[dict[str, Any]]:
    """Fetch delivery_report rows in scope_ids with delivery_date <= as_of."""
    if not scope_ids:
        return []
    placeholders = ",".join("?" * len(scope_ids))
    return query_all(
        "delivery_report.sqlite",
        f"""
        SELECT * FROM delivery_report
        WHERE scope_id IN ({placeholders}) AND delivery_date <= ?
        ORDER BY delivery_date, delivery_id
        """,
        (*scope_ids, as_of),
        dataset_dir=dataset_dir,
    )


def fetch_deliveries_for_ads(
    ad_ids: list[str],
    as_of: str,
    dataset_dir: str | Path | None = None,
) -> list[dict[str, Any]]:
    """Fetch delivery_report rows for ad_ids with delivery_date <= as_of."""
    if not ad_ids:
        return []
    placeholders = ",".join("?" * len(ad_ids))
    return query_all(
        "delivery_report.sqlite",
        f"""
        SELECT * FROM delivery_report
        WHERE ad_id IN ({placeholders}) AND delivery_date <= ?
        ORDER BY delivery_date, delivery_id
        """,
        (*ad_ids, as_of),
        dataset_dir=dataset_dir,
    )


def fetch_outcome_reports_for_deliveries(
    delivery_ids: list[str],
    as_of: str,
    dataset_dir: str | Path | None = None,
) -> list[dict[str, Any]]:
    """Fetch outcome_reports with reported_on <= as_of for the given deliveries."""
    if not delivery_ids:
        return []
    placeholders = ",".join("?" * len(delivery_ids))
    return query_all(
        "outcome_reports.sqlite",
        f"""
        SELECT * FROM outcome_reports
        WHERE delivery_id IN ({placeholders}) AND reported_on <= ?
        ORDER BY reported_on DESC, report_id DESC
        """,
        (*delivery_ids, as_of),
        dataset_dir=dataset_dir,
    )


def fetch_secondary_reports_for_deliveries(
    delivery_ids: list[str],
    as_of: str,
    dataset_dir: str | Path | None = None,
) -> list[dict[str, Any]]:
    """Fetch secondary_reports with reported_on <= as_of for the given deliveries."""
    if not delivery_ids:
        return []
    placeholders = ",".join("?" * len(delivery_ids))
    return query_all(
        "secondary_reports.sqlite",
        f"""
        SELECT * FROM secondary_reports
        WHERE delivery_id IN ({placeholders}) AND reported_on <= ?
        ORDER BY reported_on DESC, report_id DESC
        """,
        (*delivery_ids, as_of),
        dataset_dir=dataset_dir,
    )


def fetch_ad_limits_for_scopes(
    scope_ids: list[str],
    as_of: str,
    dataset_dir: str | Path | None = None,
) -> list[dict[str, Any]]:
    """Fetch ad_limits with effective_on <= as_of AND reported_on <= as_of."""
    if not scope_ids:
        return []
    placeholders = ",".join("?" * len(scope_ids))
    return query_all(
        "ad_limits.sqlite",
        f"""
        SELECT * FROM ad_limits
        WHERE scope_id IN ({placeholders})
          AND effective_on <= ?
          AND reported_on <= ?
        ORDER BY effective_on DESC, reported_on DESC, limit_id DESC
        """,
        (*scope_ids, as_of, as_of),
        dataset_dir=dataset_dir,
    )


def fetch_ab_tests_for_deliveries(
    delivery_ids: list[str],
    as_of: str,
    dataset_dir: str | Path | None = None,
) -> list[dict[str, Any]]:
    """Fetch ab_tests rows with reported_on <= as_of for the given deliveries."""
    if not delivery_ids:
        return []
    placeholders = ",".join("?" * len(delivery_ids))
    return query_all(
        "ab_tests.sqlite",
        f"""
        SELECT * FROM ab_tests
        WHERE delivery_id IN ({placeholders}) AND reported_on <= ?
        ORDER BY comparison_id, arm_id, delivery_id
        """,
        (*delivery_ids, as_of),
        dataset_dir=dataset_dir,
    )


def fetch_video_segments_for_deliveries(
    delivery_ids: list[str],
    as_of: str,
    dataset_dir: str | Path | None = None,
) -> list[dict[str, Any]]:
    """Fetch video_segment_metrics rows with reported_on <= as_of."""
    if not delivery_ids:
        return []
    placeholders = ",".join("?" * len(delivery_ids))
    return query_all(
        "video_segment_metrics.sqlite",
        f"""
        SELECT * FROM video_segment_metrics
        WHERE delivery_id IN ({placeholders}) AND reported_on <= ?
        ORDER BY delivery_id, segment_start_ms, segment_report_id
        """,
        (*delivery_ids, as_of),
        dataset_dir=dataset_dir,
    )
