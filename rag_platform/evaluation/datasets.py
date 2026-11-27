"""Loaders for the evaluation assets in ``data/eval``."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class EvalItem:
    id: str
    question: str
    reference_answer: str
    source_doc_ids: list[str]
    expected_route: str
    paraphrases: list[str]


@dataclass(frozen=True)
class TrafficItem:
    """One request in a benchmark replay (an original question or a paraphrase)."""

    item: EvalItem
    query: str
    is_paraphrase: bool


def load_eval_set(path: Path) -> list[EvalItem]:
    rows = json.loads(Path(path).read_text(encoding="utf-8"))
    items = [
        EvalItem(
            id=r["id"],
            question=r["question"],
            reference_answer=r["reference_answer"],
            source_doc_ids=list(r["source_doc_ids"]),
            expected_route=r.get("expected_route", "simple"),
            paraphrases=list(r.get("paraphrases", [])),
        )
        for r in rows
    ]
    ids = [i.id for i in items]
    if len(ids) != len(set(ids)):
        raise ValueError("Duplicate question ids in eval set")
    return items


def load_router_labels(path: Path) -> list[tuple[str, str]]:
    rows = json.loads(Path(path).read_text(encoding="utf-8"))
    return [(r["query"], r["label"]) for r in rows]


def load_cache_pairs(path: Path) -> tuple[list[tuple[str, str]], list[tuple[str, str]]]:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    hits = [(p["a"], p["b"]) for p in data["hit_pairs"]]
    misses = [(p["a"], p["b"]) for p in data["miss_pairs"]]
    return hits, misses


def build_traffic(items: list[EvalItem], *, include_paraphrases: bool, seed: int) -> list[TrafficItem]:
    """Originals plus paraphrases, shuffled deterministically to mimic repeat traffic."""
    import random

    traffic = [TrafficItem(i, i.question, False) for i in items]
    if include_paraphrases:
        traffic += [TrafficItem(i, p, True) for i in items for p in i.paraphrases]
    random.Random(seed).shuffle(traffic)
    return traffic
