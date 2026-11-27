"""Thin SQLite wrapper: one short-lived connection per unit of work."""

from __future__ import annotations

import sqlite3
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

SCHEMA = """
CREATE TABLE IF NOT EXISTS request_logs (
    request_id              TEXT PRIMARY KEY,
    ts                      REAL NOT NULL,
    mode                    TEXT NOT NULL,
    tenant_id               TEXT NOT NULL,
    query                   TEXT NOT NULL,
    cache_hit               INTEGER NOT NULL DEFAULT 0,
    cache_similarity        REAL,
    route                   TEXT,
    route_score             REAL,
    initial_model           TEXT,
    final_model             TEXT,
    escalated               INTEGER NOT NULL DEFAULT 0,
    escalation_reason       TEXT,
    input_tokens            INTEGER NOT NULL DEFAULT 0,
    output_tokens           INTEGER NOT NULL DEFAULT 0,
    cost_usd                REAL NOT NULL DEFAULT 0,
    counterfactual_cost_usd REAL NOT NULL DEFAULT 0,
    latency_ms              REAL NOT NULL DEFAULT 0,
    retrieval_top_score     REAL,
    retrieved_doc_ids       TEXT,
    corpus_version          TEXT,
    timings_json            TEXT,
    answer                  TEXT,
    quality_score           REAL,
    run_id                  TEXT,
    status                  TEXT NOT NULL DEFAULT 'ok',
    error                   TEXT
);
CREATE INDEX IF NOT EXISTS idx_req_ts ON request_logs(ts);
CREATE INDEX IF NOT EXISTS idx_req_mode ON request_logs(mode);
CREATE INDEX IF NOT EXISTS idx_req_run ON request_logs(run_id);

CREATE TABLE IF NOT EXISTS corpus_state (
    key   TEXT PRIMARY KEY,
    value TEXT NOT NULL,
    ts    REAL NOT NULL
);

CREATE TABLE IF NOT EXISTS eval_runs (
    run_id      TEXT PRIMARY KEY,
    ts          REAL NOT NULL,
    kind        TEXT NOT NULL,
    config_json TEXT,
    summary_json TEXT
);

CREATE TABLE IF NOT EXISTS eval_results (
    id                INTEGER PRIMARY KEY AUTOINCREMENT,
    run_id            TEXT NOT NULL,
    request_id        TEXT,
    mode              TEXT NOT NULL,
    question_id       TEXT NOT NULL,
    is_paraphrase     INTEGER NOT NULL DEFAULT 0,
    query             TEXT NOT NULL,
    expected_route    TEXT,
    retrieval_hit     INTEGER,
    judge_score       REAL,
    token_f1          REAL,
    judge_notes       TEXT
);
CREATE INDEX IF NOT EXISTS idx_eval_run ON eval_results(run_id);
"""


class Database:
    """Owns the SQLite file and schema."""

    def __init__(self, path: Path | str) -> None:
        self.path = Path(path)
        if str(self.path) != ":memory:":
            self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.connect() as conn:
            conn.executescript(SCHEMA)

    @contextmanager
    def connect(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(self.path, timeout=30)
        conn.row_factory = sqlite3.Row
        try:
            conn.execute("PRAGMA journal_mode=WAL")
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()
