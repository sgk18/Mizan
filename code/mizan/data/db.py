"""Read-only SQLite access helpers for the 8 dataset databases."""

from __future__ import annotations

import sqlite3
from pathlib import Path
from typing import Any

from mizan.config import resolve_dataset_dir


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
