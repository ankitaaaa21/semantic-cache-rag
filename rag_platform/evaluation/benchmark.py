"""Reproducible baseline-vs-optimized benchmark.

Replays the eval set (plus paraphrases, to simulate realistic repeat traffic)
through both pipelines, scores every answer, and writes CSV / JSON / Markdown
reports under ``reports/<run_id>/``. Every number in the report comes from
real executions logged in SQLite under the same ``run_id``.

Usage::

    python -m rag_platform.evaluation.benchmark                # full run
    python -m rag_platform.evaluation.benchmark --limit 10     # quick smoke run
    python -m rag_platform.evaluation.benchmark --no-judge     # skip LLM judge
"""

from __future__ import annotations

import argparse
import csv
import json
import logging
import time
import uuid
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from ..config import Settings, get_settings
from ..domain import Mode
from ..logging_config import configure_logging
from ..service import RAGService
from ..storage.repositories import EvalRepository
from .datasets import EvalItem, build_traffic, load_eval_set
from .metrics import cost_reduction_pct, mean, pct_change, retrieval_hit, summarize_requests, token_f1
from .scoring import LLMJudge

logger = logging.getLogger(__name__)


@dataclass
class RequestRecord:
    mode: str
    question_id: str
    is_paraphrase: bool
    query: str
    expected_route: str
    request_id: str | None
    status: str
    cache_hit: bool = False
    cache_similarity: float | None = None
    route: str | None = None
    final_model: str | None = None
    escalated: bool = False
    escalation_reason: str | None = None
    input_tokens: int = 0
    output_tokens: int = 0
    cost_usd: float = 0.0
    counterfactual_cost_usd: float = 0.0
    latency_ms: float = 0.0
    retrieval_hit: bool | None = None
    judge_score: float | None = None
    token_f1: float | None = None
    answer: str = ""
    judge_notes: str = ""
    error: str | None = None


@dataclass
class BenchmarkReport:
    run_id: str
    config: dict[str, Any]
    summaries: dict[str, dict[str, Any]]
    comparison: dict[str, Any]
    records: list[RequestRecord] = field(default_factory=list)


def _summarize_mode(records: list[RequestRecord], settings: Settings) -> dict[str, Any]:
    rows = [{**asdict(r), "quality_score": r.judge_score} for r in records]
    summary = summarize_requests(rows, small_model=settings.llm_small_model, large_model=settings.llm_large_model)
    ok = [r for r in records if r.status == "ok"]
    summary["judge_score_mean"] = mean(r.judge_score for r in ok)
    summary["judged_answers"] = sum(1 for r in ok if r.judge_score is not None)
    summary["token_f1_mean"] = mean(r.token_f1 for r in ok)
    summary["retrieval_hit_rate"] = mean(1.0 if r.retrieval_hit else 0.0 for r in ok if r.retrieval_hit is not None)
    routed = [r for r in ok if r.route is not None]
    summary["router_accuracy_vs_labels"] = (
        mean(1.0 if r.route == r.expected_route else 0.0 for r in routed) if routed else None
    )
    originals = [r for r in ok if not r.is_paraphrase]
    paraphrases = [r for r in ok if r.is_paraphrase]
    summary["judge_score_originals"] = mean(r.judge_score for r in originals)
    summary["judge_score_paraphrases"] = mean(r.judge_score for r in paraphrases)
    summary["cache_hit_judge_score"] = mean(r.judge_score for r in ok if r.cache_hit)
    return summary


def compare(baseline: dict[str, Any], optimized: dict[str, Any]) -> dict[str, Any]:
    def delta(key: str) -> float | None:
        a, b = baseline.get(key), optimized.get(key)
        return None if a is None or b is None else b - a

    return {
        "cost_reduction_pct": cost_reduction_pct(baseline["total_cost_usd"], optimized["total_cost_usd"]),
        "token_reduction_pct": cost_reduction_pct(baseline["total_tokens"], optimized["total_tokens"]),
        "p50_latency_change_pct": pct_change(baseline["latency_p50_ms"], optimized["latency_p50_ms"]),
        "p95_latency_change_pct": pct_change(baseline["latency_p95_ms"], optimized["latency_p95_ms"]),
        "judge_score_delta": delta("judge_score_mean"),
        "token_f1_delta": delta("token_f1_mean"),
        "retrieval_hit_rate_delta": delta("retrieval_hit_rate"),
    }


def _warmup(service: RAGService, models: list[str]) -> None:
    """Load models into memory so first-request load time doesn't skew latency."""
    for m in dict.fromkeys(models):
        try:
            service.generator.llm.complete(m, [{"role": "user", "content": "Reply with OK."}], max_tokens=4)
        except Exception as exc:
            logger.warning("Warm-up failed", extra={"model": m, "error": str(exc)[:200]})


def run_benchmark(
    service: RAGService,
    items: list[EvalItem],
    *,
    judge: LLMJudge | None,
    eval_repo: EvalRepository | None = None,
    include_paraphrases: bool = True,
    seed: int = 42,
    modes: tuple[Mode, ...] = (Mode.BASELINE, Mode.OPTIMIZED),
    warmup: bool = True,
    run_id: str | None = None,
) -> BenchmarkReport:
    settings = service.settings
    run_id = run_id or f"bench-{time.strftime('%Y%m%d-%H%M%S')}-{uuid.uuid4().hex[:6]}"
    traffic = build_traffic(items, include_paraphrases=include_paraphrases, seed=seed)
    config = {
        "questions": len(items),
        "requests_per_mode": len(traffic),
        "include_paraphrases": include_paraphrases,
        "seed": seed,
        "small_model": settings.llm_small_model,
        "large_model": settings.llm_large_model,
        "judge_model": judge.model if judge else None,
        "embedding_model": settings.embedding_model,
        "cache_threshold": settings.cache_similarity_threshold,
        "router_mode": settings.router_mode,
        "top_k": settings.retrieval_top_k,
        "corpus_version": service.corpus_version,
    }
    if eval_repo:
        eval_repo.create_run(run_id, "benchmark", config)
    if warmup:
        _warmup(service, [settings.llm_small_model, settings.llm_large_model])

    records: list[RequestRecord] = []
    for mode in modes:
        if mode == Mode.OPTIMIZED:
            service.invalidate_cache()  # start every optimized run with a cold cache
            if service.cache.count():
                raise RuntimeError("Cache is not empty after invalidation; refusing to run an invalid benchmark")
        logger.info("Benchmark mode started", extra={"mode": mode.value, "requests": len(traffic)})
        for i, t in enumerate(traffic, start=1):
            rec = RequestRecord(
                mode=mode.value,
                question_id=t.item.id,
                is_paraphrase=t.is_paraphrase,
                query=t.query,
                expected_route=t.item.expected_route,
                request_id=None,
                status="ok",
            )
            try:
                res = service.answer(t.query, mode=mode, run_id=run_id)
            except Exception as exc:
                rec.status, rec.error = "error", f"{type(exc).__name__}: {exc}"[:500]
                records.append(rec)
                logger.error("Benchmark request failed", extra={"query": t.query[:80], "error": rec.error})
                continue
            rec.request_id = res.request_id
            rec.cache_hit = res.cache_hit
            rec.cache_similarity = res.cache_similarity
            rec.route = res.route.value if res.route else None
            rec.final_model = res.final_model
            rec.escalated = res.escalated
            rec.escalation_reason = res.escalation_reason
            rec.input_tokens, rec.output_tokens = res.input_tokens, res.output_tokens
            rec.cost_usd, rec.counterfactual_cost_usd = res.cost_usd, res.counterfactual_cost_usd
            rec.latency_ms = res.latency_ms
            rec.answer = res.answer
            rec.retrieval_hit = retrieval_hit(res.retrieved_doc_ids, t.item.source_doc_ids)
            rec.token_f1 = token_f1(res.answer, t.item.reference_answer)
            if judge is not None:
                jr = judge.score(t.query, t.item.reference_answer, res.answer)
                rec.judge_score, rec.judge_notes = jr.score, jr.notes
                service.request_logs.set_quality(res.request_id, jr.score)
            records.append(rec)
            if i % 10 == 0 or i == len(traffic):
                logger.info("Benchmark progress", extra={"mode": mode.value, "done": i, "total": len(traffic)})

    summaries = {m.value: _summarize_mode([r for r in records if r.mode == m.value], settings) for m in modes}
    comparison = (
        compare(summaries[Mode.BASELINE.value], summaries[Mode.OPTIMIZED.value])
        if Mode.BASELINE.value in summaries and Mode.OPTIMIZED.value in summaries
        else {}
    )
    report = BenchmarkReport(run_id, config, summaries, comparison, records)
    if eval_repo:
        eval_repo.add_results(
            {
                "run_id": run_id,
                "request_id": r.request_id,
                "mode": r.mode,
                "question_id": r.question_id,
                "is_paraphrase": int(r.is_paraphrase),
                "query": r.query,
                "expected_route": r.expected_route,
                "retrieval_hit": None if r.retrieval_hit is None else int(r.retrieval_hit),
                "judge_score": r.judge_score,
                "token_f1": r.token_f1,
                "judge_notes": r.judge_notes,
            }
            for r in records
        )
        eval_repo.finish_run(run_id, {"summaries": summaries, "comparison": comparison})
    return report


# ----------------------------------------------------------------- reporting
def _fmt(v: Any, kind: str = "num") -> str:
    if v is None:
        return "n/a"
    if kind == "pct":
        return f"{v * 100:.1f}%"
    if kind == "pctpt":
        return f"{v:+.1f}%"
    if kind == "usd":
        return f"${v:.6f}"
    if kind == "ms":
        return f"{v:,.0f} ms"
    if kind == "int":
        return f"{int(v):,}"
    return f"{v:.3f}"


def render_markdown(report: BenchmarkReport) -> str:
    b = report.summaries.get("baseline", {})
    o = report.summaries.get("optimized", {})
    c = report.comparison
    cfg = report.config
    rows = [
        ("Requests", "requests", "int"),
        ("Errors", "errors", "int"),
        ("Cache hit rate", "cache_hit_rate", "pct"),
        ("Small-model answers", "small_model_answers", "int"),
        ("Large-model answers", "large_model_answers", "int"),
        ("Escalations (of simple-routed)", "escalation_rate", "pct"),
        ("Total tokens", "total_tokens", "int"),
        ("Est. total cost", "total_cost_usd", "usd"),
        ("Est. cost / request", "avg_cost_usd", "usd"),
        ("Latency p50", "latency_p50_ms", "ms"),
        ("Latency p95", "latency_p95_ms", "ms"),
        ("Answer quality (LLM judge, 0-1)", "judge_score_mean", "num"),
        ("Answer token-F1 vs reference", "token_f1_mean", "num"),
        ("Retrieval hit rate (doc@k)", "retrieval_hit_rate", "pct"),
    ]
    lines = [
        f"# Benchmark `{report.run_id}`",
        "",
        f"- Questions: {cfg['questions']} (requests per mode: {cfg['requests_per_mode']}, paraphrases: "
        f"{cfg['include_paraphrases']}, seed {cfg['seed']})",
        f"- Small model: `{cfg['small_model']}` · Large model: `{cfg['large_model']}` · Judge: `{cfg['judge_model']}`",
        f"- Embeddings: `{cfg['embedding_model']}` · cache threshold {cfg['cache_threshold']} · router `{cfg['router_mode']}`",
        "- Costs are **estimated API-equivalent costs** from the configured price table. "
        "Actual spend with local Ollama models is $0.",
        "",
        "| Metric | Baseline (always large, no cache) | Optimized (cache + routing) |",
        "|---|---|---|",
    ]
    for label, key, kind in rows:
        lines.append(f"| {label} | {_fmt(b.get(key), kind)} | {_fmt(o.get(key), kind)} |")
    lines += [
        "",
        "| Comparison | Value |",
        "|---|---|",
        f"| Estimated cost reduction | {_fmt(c.get('cost_reduction_pct'), 'pctpt').lstrip('+')} |",
        f"| Token reduction | {_fmt(c.get('token_reduction_pct'), 'pctpt').lstrip('+')} |",
        f"| p50 latency change | {_fmt(c.get('p50_latency_change_pct'), 'pctpt')} |",
        f"| p95 latency change | {_fmt(c.get('p95_latency_change_pct'), 'pctpt')} |",
        f"| Quality delta (judge) | {_fmt(c.get('judge_score_delta'))} |",
        f"| Quality delta (token-F1) | {_fmt(c.get('token_f1_delta'))} |",
        "",
        f"Router accuracy vs eval-set labels (optimized, non-cached): {_fmt(o.get('router_accuracy_vs_labels'), 'pct')}  ",
        f"Judge score on cache hits: {_fmt(o.get('cache_hit_judge_score'))}  ",
        f"Escalation reasons: {o.get('escalation_reasons', {})}",
        "",
    ]
    return "\n".join(lines)


def write_reports(report: BenchmarkReport, reports_dir: Path) -> Path:
    out = Path(reports_dir) / report.run_id
    out.mkdir(parents=True, exist_ok=True)
    with (out / "requests.csv").open("w", newline="", encoding="utf-8") as f:
        fields = list(asdict(report.records[0]).keys()) if report.records else []
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for r in report.records:
            w.writerow(asdict(r))
    (out / "summary.json").write_text(
        json.dumps(
            {
                "run_id": report.run_id,
                "config": report.config,
                "summaries": report.summaries,
                "comparison": report.comparison,
            },
            indent=2,
            default=str,
        ),
        encoding="utf-8",
    )
    md = render_markdown(report)
    (out / "summary.md").write_text(md, encoding="utf-8")
    (Path(reports_dir) / "latest_benchmark.md").write_text(md, encoding="utf-8")
    return out


def main(argv: list[str] | None = None) -> int:
    from ..container import build_eval_repository, build_llm_client, build_service

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--limit", type=int, default=None, help="Use only the first N questions.")
    parser.add_argument("--no-paraphrases", action="store_true", help="Replay originals only.")
    parser.add_argument("--no-judge", action="store_true", help="Skip LLM-judge quality scoring.")
    parser.add_argument("--no-warmup", action="store_true")
    parser.add_argument("--skip-ingest", action="store_true", help="Reuse the existing index.")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(argv)

    settings = get_settings()
    configure_logging(settings.log_level, settings.log_json)
    service = build_service(settings)
    if not args.skip_ingest:
        rep = service.ingest(reset=True)
        logger.info("Ingested corpus", extra={"documents": rep.documents, "chunks": rep.chunks})
    items = load_eval_set(settings.eval_set_path)
    if args.limit:
        items = items[: args.limit]
    judge = None if args.no_judge else LLMJudge(build_llm_client(settings), settings.llm_judge_model)
    report = run_benchmark(
        service,
        items,
        judge=judge,
        eval_repo=build_eval_repository(settings),
        include_paraphrases=not args.no_paraphrases,
        seed=args.seed,
        warmup=not args.no_warmup,
    )
    out = write_reports(report, settings.reports_dir)
    print(render_markdown(report))
    print(f"Reports written to {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
