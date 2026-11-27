"""Measure router accuracy on 100 hand-labelled queries.

Usage::

    python -m rag_platform.evaluation.router_eval              # rules, query features only
    python -m rag_platform.evaluation.router_eval --with-retrieval   # add retrieval features (needs index)
    python -m rag_platform.evaluation.router_eval --with-llm   # also evaluate the small-LLM classifier
"""

from __future__ import annotations

import argparse
import time
from collections.abc import Callable
from dataclasses import dataclass, field

from ..config import get_settings
from ..domain import RetrievedChunk
from ..logging_config import configure_logging
from ..routing.router import RouteDecision, RuleBasedRouter
from .datasets import load_router_labels


@dataclass
class RouterEvalResult:
    name: str
    accuracy: float
    confusion: dict[str, dict[str, int]]
    errors: list[tuple[str, str, str]] = field(default_factory=list)
    avg_latency_ms: float = 0.0

    def complex_recall(self) -> float:
        row = self.confusion["complex"]
        total = row["simple"] + row["complex"]
        return row["complex"] / total if total else 0.0


def evaluate_router(
    name: str,
    decide: Callable[[str], RouteDecision],
    rows: list[tuple[str, str]],
) -> RouterEvalResult:
    confusion = {"simple": {"simple": 0, "complex": 0}, "complex": {"simple": 0, "complex": 0}}
    errors: list[tuple[str, str, str]] = []
    t0 = time.perf_counter()
    for query, label in rows:
        pred = decide(query).route.value
        confusion[label][pred] += 1
        if pred != label:
            errors.append((query, label, pred))
    elapsed = (time.perf_counter() - t0) * 1000
    correct = confusion["simple"]["simple"] + confusion["complex"]["complex"]
    return RouterEvalResult(name, correct / len(rows), confusion, errors, elapsed / max(1, len(rows)))


def render(results: list[RouterEvalResult], n: int) -> str:
    lines = [
        "# Router evaluation",
        "",
        f"{n} hand-labelled queries (`data/eval/router_labels.json`), plus the expected routes on the "
        "eval-set questions (`data/eval/eval_set.json`).",
        "",
        "| Router | Accuracy | Complex recall | Simple→Complex errors | Complex→Simple errors | Avg latency |",
        "|---|---|---|---|---|---|",
    ]
    for r in results:
        lines.append(
            f"| {r.name} | {r.accuracy:.1%} | {r.complex_recall():.1%} | {r.confusion['simple']['complex']} | "
            f"{r.confusion['complex']['simple']} | {r.avg_latency_ms:.1f} ms |"
        )
    for r in results:
        if r.errors:
            lines += ["", f"Misclassified by {r.name}:"]
            lines += [f"- ({label}→{pred}) {q}" for q, label, pred in r.errors]
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--with-retrieval", action="store_true")
    parser.add_argument("--with-llm", action="store_true")
    args = parser.parse_args(argv)
    settings = get_settings()
    configure_logging(settings.log_level, settings.log_json)
    rows = load_router_labels(settings.router_labels_path)
    rules = RuleBasedRouter(settings.router_complexity_threshold)
    results = [evaluate_router("rules (query features)", lambda q: rules.decide(q), rows)]
    # Second, independent check: expected routes annotated on the eval-set questions.
    from .datasets import load_eval_set

    eval_rows = [(i.question, i.expected_route) for i in load_eval_set(settings.eval_set_path)]
    results.append(evaluate_router("rules on eval-set questions (60)", lambda q: rules.decide(q), eval_rows))

    if args.with_retrieval or args.with_llm:
        from ..container import build_service

        service = build_service(settings)
        if args.with_retrieval:

            def with_ret(q: str) -> RouteDecision:
                chunks: list[RetrievedChunk] = service.retriever.retrieve(q)
                return rules.decide(q, chunks)

            results.append(evaluate_router("rules (+ retrieval features)", with_ret, rows))
        if args.with_llm and service.llm_router is not None:
            results.append(evaluate_router(f"LLM ({settings.llm_small_model})", service.llm_router.decide, rows))

    md = render(results, len(rows))
    settings.reports_dir.mkdir(parents=True, exist_ok=True)
    (settings.reports_dir / "router_eval.md").write_text(md, encoding="utf-8")
    print(md)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
