"""Pure metric functions (no I/O) so they can be unit-tested directly."""

from __future__ import annotations

import math
import re
from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from typing import Any

import numpy as np


def percentile(values: Sequence[float], p: float) -> float | None:
    """Linear-interpolated percentile; ``None`` for an empty sequence."""
    if not values:
        return None
    return float(np.percentile(np.asarray(values, dtype=float), p))


def mean(values: Iterable[float | None]) -> float | None:
    """Mean ignoring ``None`` and NaN; ``None`` if nothing remains."""
    vals = [float(v) for v in values if v is not None and not math.isnan(float(v))]
    return float(sum(vals) / len(vals)) if vals else None


def pct_change(old: float | None, new: float | None) -> float | None:
    """Percentage change from ``old`` to ``new`` (negative = reduction)."""
    if old is None or new is None or old == 0:
        return None
    return (new - old) / old * 100.0


def cost_reduction_pct(baseline_cost: float, optimized_cost: float) -> float | None:
    if baseline_cost <= 0:
        return None
    return (baseline_cost - optimized_cost) / baseline_cost * 100.0


_TOKEN_RE = re.compile(r"[a-z0-9]+(?:\.[0-9]+)?")
_CITATION_RE = re.compile(r"\[\d+\]")


def token_f1(prediction: str, reference: str) -> float:
    """SQuAD-style token F1 between an answer and the reference answer."""
    pred = _TOKEN_RE.findall(_CITATION_RE.sub(" ", prediction.lower()))
    ref = _TOKEN_RE.findall(reference.lower())
    if not pred or not ref:
        return 0.0
    common = Counter(pred) & Counter(ref)
    overlap = sum(common.values())
    if overlap == 0:
        return 0.0
    precision, recall = overlap / len(pred), overlap / len(ref)
    return 2 * precision * recall / (precision + recall)


def retrieval_hit(retrieved_doc_ids: Sequence[str], source_doc_ids: Sequence[str]) -> bool:
    """True if any ground-truth source document appears in the retrieved set."""
    return bool(set(retrieved_doc_ids) & set(source_doc_ids))


def summarize_requests(rows: Sequence[Mapping[str, Any]], *, small_model: str, large_model: str) -> dict[str, Any]:
    """Aggregate request-log style rows into the headline metrics.

    Expected keys per row: status, cache_hit, route, final_model, escalated,
    escalation_reason, input_tokens, output_tokens, cost_usd,
    counterfactual_cost_usd, latency_ms, quality_score (optional).
    """
    ok = [r for r in rows if r.get("status", "ok") == "ok"]
    n = len(ok)
    hits = sum(1 for r in ok if r.get("cache_hit"))
    generated = [r for r in ok if not r.get("cache_hit")]
    simple_routed = [r for r in generated if r.get("route") == "simple"]
    escalations = sum(1 for r in generated if r.get("escalated"))
    total_cost = sum(float(r.get("cost_usd") or 0) for r in ok)
    counterfactual = sum(float(r.get("counterfactual_cost_usd") or 0) for r in ok)
    latencies = [float(r.get("latency_ms") or 0) for r in ok]
    tok_in = sum(int(r.get("input_tokens") or 0) for r in ok)
    tok_out = sum(int(r.get("output_tokens") or 0) for r in ok)
    reasons = Counter(r.get("escalation_reason") for r in generated if r.get("escalated"))
    return {
        "requests": n,
        "errors": len(rows) - n,
        "cache_hits": hits,
        "cache_misses": n - hits,
        "cache_hit_rate": hits / n if n else None,
        "small_model_answers": sum(1 for r in generated if r.get("final_model") == small_model),
        "large_model_answers": sum(1 for r in generated if r.get("final_model") == large_model),
        "routed_simple": len(simple_routed),
        "routed_complex": sum(1 for r in generated if r.get("route") == "complex"),
        "escalations": escalations,
        "escalation_rate": escalations / len(simple_routed) if simple_routed else None,
        "escalation_reasons": dict(reasons),
        "input_tokens": tok_in,
        "output_tokens": tok_out,
        "total_tokens": tok_in + tok_out,
        "avg_tokens_per_request": (tok_in + tok_out) / n if n else None,
        "total_cost_usd": total_cost,
        "avg_cost_usd": total_cost / n if n else None,
        "counterfactual_cost_usd": counterfactual,
        "estimated_savings_usd": counterfactual - total_cost,
        "estimated_savings_pct": cost_reduction_pct(counterfactual, total_cost),
        "latency_mean_ms": mean(latencies),
        "latency_p50_ms": percentile(latencies, 50),
        "latency_p95_ms": percentile(latencies, 95),
        "quality_mean": mean(r.get("quality_score") for r in ok),
    }
