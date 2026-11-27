"""Repositories encapsulating all SQL used by the application."""

from __future__ import annotations

import json
import time
from collections.abc import Iterable
from typing import Any

from ..domain import QueryResult
from .database import Database


class RequestLogRepository:
    def __init__(self, db: Database) -> None:
        self.db = db

    def log_success(self, result: QueryResult, *, tenant_id: str, run_id: str | None = None) -> None:
        with self.db.connect() as conn:
            conn.execute(
                """INSERT INTO request_logs (
                    request_id, ts, mode, tenant_id, query, cache_hit, cache_similarity,
                    route, route_score, initial_model, final_model, escalated, escalation_reason,
                    input_tokens, output_tokens, cost_usd, counterfactual_cost_usd, latency_ms,
                    retrieval_top_score, retrieved_doc_ids, corpus_version, timings_json,
                    answer, run_id, status)
                VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?, 'ok')""",
                (
                    result.request_id,
                    time.time(),
                    result.mode.value,
                    tenant_id,
                    result.query,
                    int(result.cache_hit),
                    result.cache_similarity,
                    result.route.value if result.route else None,
                    result.route_score,
                    result.initial_model,
                    result.final_model,
                    int(result.escalated),
                    result.escalation_reason,
                    result.input_tokens,
                    result.output_tokens,
                    result.cost_usd,
                    result.counterfactual_cost_usd,
                    result.latency_ms,
                    result.retrieval_top_score,
                    json.dumps(result.retrieved_doc_ids),
                    result.corpus_version,
                    json.dumps(result.timings_ms),
                    result.answer,
                    run_id,
                ),
            )

    def log_failure(
        self,
        *,
        request_id: str,
        mode: str,
        tenant_id: str,
        query: str,
        latency_ms: float,
        error: str,
        run_id: str | None = None,
    ) -> None:
        with self.db.connect() as conn:
            conn.execute(
                """INSERT INTO request_logs (request_id, ts, mode, tenant_id, query, latency_ms,
                    run_id, status, error) VALUES (?,?,?,?,?,?,?, 'error', ?)""",
                (request_id, time.time(), mode, tenant_id, query, latency_ms, run_id, error[:2000]),
            )

    def set_quality(self, request_id: str, score: float | None) -> None:
        with self.db.connect() as conn:
            conn.execute("UPDATE request_logs SET quality_score=? WHERE request_id=?", (score, request_id))

    def fetch(
        self,
        *,
        since_ts: float | None = None,
        mode: str | None = None,
        run_id: str | None = None,
        limit: int | None = None,
    ) -> list[dict[str, Any]]:
        clauses, params = [], []  # type: ignore[var-annotated]
        if since_ts is not None:
            clauses.append("ts >= ?")
            params.append(since_ts)
        if mode:
            clauses.append("mode = ?")
            params.append(mode)
        if run_id:
            clauses.append("run_id = ?")
            params.append(run_id)
        sql = "SELECT * FROM request_logs"
        if clauses:
            sql += " WHERE " + " AND ".join(clauses)
        sql += " ORDER BY ts ASC"
        if limit:
            sql += " LIMIT ?"
            params.append(limit)
        with self.db.connect() as conn:
            return [dict(r) for r in conn.execute(sql, params).fetchall()]


class CorpusStateRepository:
    """Key/value state that must survive restarts (e.g. corpus_version)."""

    def __init__(self, db: Database) -> None:
        self.db = db

    def get(self, key: str) -> str | None:
        with self.db.connect() as conn:
            row = conn.execute("SELECT value FROM corpus_state WHERE key=?", (key,)).fetchone()
        return row["value"] if row else None

    def set(self, key: str, value: str) -> None:
        with self.db.connect() as conn:
            conn.execute(
                "INSERT INTO corpus_state(key, value, ts) VALUES (?,?,?) "
                "ON CONFLICT(key) DO UPDATE SET value=excluded.value, ts=excluded.ts",
                (key, value, time.time()),
            )


class EvalRepository:
    def __init__(self, db: Database) -> None:
        self.db = db

    def create_run(self, run_id: str, kind: str, config: dict[str, Any]) -> None:
        with self.db.connect() as conn:
            conn.execute(
                "INSERT INTO eval_runs(run_id, ts, kind, config_json) VALUES (?,?,?,?)",
                (run_id, time.time(), kind, json.dumps(config, default=str)),
            )

    def finish_run(self, run_id: str, summary: dict[str, Any]) -> None:
        with self.db.connect() as conn:
            conn.execute(
                "UPDATE eval_runs SET summary_json=? WHERE run_id=?",
                (json.dumps(summary, default=str), run_id),
            )

    def add_results(self, rows: Iterable[dict[str, Any]]) -> None:
        cols = (
            "run_id",
            "request_id",
            "mode",
            "question_id",
            "is_paraphrase",
            "query",
            "expected_route",
            "retrieval_hit",
            "judge_score",
            "token_f1",
            "judge_notes",
        )
        with self.db.connect() as conn:
            conn.executemany(
                f"INSERT INTO eval_results ({','.join(cols)}) VALUES ({','.join('?' * len(cols))})",
                [tuple(r.get(c) for c in cols) for r in rows],
            )

    def runs(self, kind: str | None = None) -> list[dict[str, Any]]:
        sql = "SELECT * FROM eval_runs"
        params: tuple = ()
        if kind:
            sql += " WHERE kind=?"
            params = (kind,)
        sql += " ORDER BY ts DESC"
        with self.db.connect() as conn:
            return [dict(r) for r in conn.execute(sql, params).fetchall()]

    def results(self, run_id: str) -> list[dict[str, Any]]:
        with self.db.connect() as conn:
            return [dict(r) for r in conn.execute("SELECT * FROM eval_results WHERE run_id=?", (run_id,)).fetchall()]
