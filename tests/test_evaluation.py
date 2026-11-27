import json

import pytest

from rag_platform.domain import Mode
from rag_platform.evaluation.benchmark import render_markdown, run_benchmark, write_reports
from rag_platform.evaluation.datasets import EvalItem, build_traffic
from rag_platform.evaluation.metrics import (
    cost_reduction_pct,
    pct_change,
    percentile,
    retrieval_hit,
    summarize_requests,
    token_f1,
)
from rag_platform.evaluation.router_eval import evaluate_router
from rag_platform.evaluation.scoring import LLMJudge, parse_judge_output
from rag_platform.evaluation.tune_threshold import recommend, sweep
from rag_platform.routing.router import RuleBasedRouter
from rag_platform.storage.repositories import EvalRepository

from .conftest import LARGE, SMALL
from .fakes import ScriptedLLM


def test_percentiles():
    vals = [10, 20, 30, 40, 100]
    assert percentile(vals, 50) == 30
    assert percentile(vals, 95) == pytest.approx(88.0)
    assert percentile([], 50) is None


def test_cost_reduction_and_pct_change():
    assert cost_reduction_pct(10.0, 4.0) == pytest.approx(60.0)
    assert cost_reduction_pct(0.0, 1.0) is None
    assert pct_change(200, 150) == pytest.approx(-25.0)
    assert pct_change(None, 1) is None


def test_token_f1_and_retrieval_hit():
    assert token_f1("20 days of PTO [1]", "20 days of PTO") == pytest.approx(1.0)
    assert token_f1("nothing", "20 days") == 0.0
    assert 0 < token_f1("You get 20 days", "20 days of PTO per year") < 1
    assert retrieval_hit(["a", "b"], ["b"]) and not retrieval_hit(["a"], ["c"])


def test_summarize_requests():
    rows = [
        dict(
            status="ok",
            cache_hit=1,
            route=None,
            final_model=SMALL,
            escalated=0,
            input_tokens=0,
            output_tokens=0,
            cost_usd=0.0,
            counterfactual_cost_usd=1.0,
            latency_ms=10,
            quality_score=1.0,
        ),
        dict(
            status="ok",
            cache_hit=0,
            route="simple",
            final_model=SMALL,
            escalated=0,
            input_tokens=100,
            output_tokens=10,
            cost_usd=0.1,
            counterfactual_cost_usd=1.0,
            latency_ms=100,
            quality_score=0.5,
        ),
        dict(
            status="ok",
            cache_hit=0,
            route="simple",
            final_model=LARGE,
            escalated=1,
            escalation_reason="refusal",
            input_tokens=200,
            output_tokens=20,
            cost_usd=1.1,
            counterfactual_cost_usd=1.0,
            latency_ms=300,
            quality_score=None,
        ),
        dict(status="error", cache_hit=0, latency_ms=5),
    ]
    s = summarize_requests(rows, small_model=SMALL, large_model=LARGE)
    assert s["requests"] == 3 and s["errors"] == 1
    assert s["cache_hit_rate"] == pytest.approx(1 / 3)
    assert s["small_model_answers"] == 1 and s["large_model_answers"] == 1
    assert s["escalation_rate"] == pytest.approx(0.5) and s["escalation_reasons"] == {"refusal": 1}
    assert s["total_tokens"] == 330
    assert s["total_cost_usd"] == pytest.approx(1.2)
    assert s["estimated_savings_pct"] == pytest.approx(60.0)
    assert s["latency_p50_ms"] == 100
    assert s["quality_mean"] == pytest.approx(0.75)


def test_summarize_empty():
    s = summarize_requests([], small_model=SMALL, large_model=LARGE)
    assert s["requests"] == 0 and s["cache_hit_rate"] is None and s["latency_p95_ms"] is None


@pytest.mark.parametrize(
    "text,score",
    [
        ('{"score": 1, "reason": "ok"}', 1.0),
        ('Sure! {"score": 0.5, "reason": "partial"}', 0.5),
        ('"score": 0', 0.0),
        ("garbage", None),
        ('{"score": 7}', None),
    ],
)
def test_parse_judge_output(text, score):
    assert parse_judge_output(text).score == score


def test_judge_failure_returns_none():
    llm = ScriptedLLM()
    llm.fail_models.add("judge")
    assert LLMJudge(llm, "judge").score("q", "r", "c").score is None


def test_threshold_sweep_recommends_lowest_zero_false_hit():
    hit_sims = [0.95, 0.92, 0.88, 0.80]
    miss_sims = [0.86, 0.70]
    rows = sweep(hit_sims, miss_sims, [0.80, 0.85, 0.87, 0.90, 0.95])
    assert [(r.threshold, r.true_hits, r.false_hits) for r in rows] == [
        (0.80, 4, 1),
        (0.85, 3, 1),
        (0.87, 3, 0),
        (0.90, 2, 0),
        (0.95, 1, 0),
    ]
    assert recommend(rows).threshold == 0.87


def test_router_eval_accuracy():
    rows = [
        ("How many PTO days?", "simple"),
        ("Compare US and EU refund policies and explain why.", "complex"),
        ("Why?", "complex"),
    ]
    res = evaluate_router("rules", RuleBasedRouter(1.0).decide, rows)
    assert res.accuracy == pytest.approx(2 / 3)
    assert res.confusion["complex"]["simple"] == 1


def test_build_traffic_is_deterministic():
    items = [EvalItem(f"q{i}", f"Q{i}", "r", ["d"], "simple", [f"P{i}"]) for i in range(5)]
    a = build_traffic(items, include_paraphrases=True, seed=1)
    b = build_traffic(items, include_paraphrases=True, seed=1)
    assert [t.query for t in a] == [t.query for t in b] and len(a) == 10
    assert len(build_traffic(items, include_paraphrases=False, seed=1)) == 5


def test_benchmark_pipeline_end_to_end_with_fakes(service, llm, settings, tmp_path):
    """Integration test of the benchmark machinery (fake LLM; not a performance result)."""

    def responder(model, messages):
        if "grading an answer" in messages[0]["content"]:
            return '{"score": 1, "reason": "fine"}'
        return "Full-time employees receive 20 days of PTO [1]."

    llm.responder = responder
    items = [
        EvalItem(
            "q1",
            "How many PTO days do employees get?",
            "20 days of PTO",
            ["handbook/time-off"],
            "simple",
            ["how many pto days do employees get"],
        ),
        EvalItem(
            "q2",
            "Compare domestic and international meal limits and explain why they differ.",
            "75 vs 120 dollars",
            ["handbook/expenses"],
            "complex",
            [],
        ),
    ]
    repo = EvalRepository(service.request_logs.db)
    report = run_benchmark(service, items, judge=LLMJudge(llm, LARGE), eval_repo=repo, warmup=False)
    b, o = report.summaries["baseline"], report.summaries["optimized"]
    assert b["requests"] == o["requests"] == 3
    assert b["cache_hits"] == 0 and o["cache_hits"] == 1
    assert o["total_cost_usd"] < b["total_cost_usd"]
    assert report.comparison["cost_reduction_pct"] > 0
    assert b["retrieval_hit_rate"] == 1.0 and b["judge_score_mean"] == 1.0
    out = write_reports(report, tmp_path / "reports")
    summary = json.loads((out / "summary.json").read_text())
    assert summary["run_id"] == report.run_id
    assert "Estimated cost reduction" in render_markdown(report)
    assert len(repo.results(report.run_id)) == 6
    assert repo.runs("benchmark")[0]["summary_json"]
    logged = service.request_logs.fetch(run_id=report.run_id)
    assert len(logged) == 6 and all(r["quality_score"] == 1.0 for r in logged)
    assert {r["mode"] for r in logged} == {Mode.BASELINE.value, Mode.OPTIMIZED.value}


def test_mean_ignores_none_and_nan():
    from rag_platform.evaluation.metrics import mean

    assert mean([1.0, None, float("nan"), 0.0]) == 0.5
    assert mean([None, float("nan")]) is None
