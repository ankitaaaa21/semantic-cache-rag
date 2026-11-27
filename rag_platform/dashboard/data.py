"""Data access for the dashboard (pure pandas, unit-testable)."""

from __future__ import annotations

import json
import time
from pathlib import Path

import pandas as pd

from ..storage.database import Database
from ..storage.repositories import EvalRepository, RequestLogRepository


def load_requests(db_path: Path, *, window_hours: float | None, run_id: str | None) -> pd.DataFrame:
    if not Path(db_path).exists():
        return pd.DataFrame()
    repo = RequestLogRepository(Database(db_path))
    since = time.time() - window_hours * 3600 if window_hours else None
    df = pd.DataFrame(repo.fetch(since_ts=since, run_id=run_id or None))
    if df.empty:
        return df
    df["time"] = pd.to_datetime(df["ts"], unit="s")
    df["cache_hit"] = df["cache_hit"].astype(bool)
    df["escalated"] = df["escalated"].astype(bool)
    df["served_by"] = df.apply(_served_by, axis=1)
    return df


def _served_by(row: pd.Series) -> str:
    if row.get("status") != "ok":
        return "error"
    if row["cache_hit"]:
        return "cache"
    if row["escalated"]:
        return "escalated → large"
    return str(row.get("route") or "baseline") + " model" if row.get("mode") == "optimized" else "large (baseline)"


def load_benchmark_runs(db_path: Path) -> list[dict]:
    if not Path(db_path).exists():
        return []
    runs = EvalRepository(Database(db_path)).runs("benchmark")
    out = []
    for r in runs:
        summary = json.loads(r["summary_json"]) if r.get("summary_json") else None
        out.append({**r, "summary": summary, "config": json.loads(r["config_json"] or "{}")})
    return out
