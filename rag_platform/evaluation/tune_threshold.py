"""Tune the semantic-cache similarity threshold on labelled query pairs.

``data/eval/cache_pairs.json`` contains paraphrase pairs that should share a
cached answer and near-miss pairs that must not (their answers differ in the
corpus). We sweep the threshold and recommend the lowest value with zero
false hits, i.e. the most cache-friendly setting that never serves a wrong
cached answer on this set.

Usage::

    python -m rag_platform.evaluation.tune_threshold
"""

from __future__ import annotations

import argparse
import csv
import json
from dataclasses import asdict, dataclass

import numpy as np

from ..config import get_settings
from ..embeddings import Embedder, SentenceTransformerEmbedder
from ..logging_config import configure_logging
from ..text import normalize_query
from .datasets import load_cache_pairs


@dataclass(frozen=True)
class SweepRow:
    threshold: float
    true_hits: int
    false_hits: int
    hit_pairs: int
    miss_pairs: int

    @property
    def recall(self) -> float:
        return self.true_hits / self.hit_pairs if self.hit_pairs else 0.0


def pair_similarities(embedder: Embedder, pairs: list[tuple[str, str]]) -> list[float]:
    if not pairs:
        return []
    left = embedder.embed([normalize_query(a) for a, _ in pairs])
    right = embedder.embed([normalize_query(b) for _, b in pairs])
    return [float(x) for x in np.sum(left * right, axis=1)]


def sweep(hit_sims: list[float], miss_sims: list[float], thresholds: list[float]) -> list[SweepRow]:
    return [
        SweepRow(
            threshold=round(t, 4),
            true_hits=sum(s >= t for s in hit_sims),
            false_hits=sum(s >= t for s in miss_sims),
            hit_pairs=len(hit_sims),
            miss_pairs=len(miss_sims),
        )
        for t in thresholds
    ]


def recommend(rows: list[SweepRow]) -> SweepRow | None:
    """Lowest threshold such that it and every higher threshold have zero false hits."""
    best = None
    for row in sorted(rows, key=lambda r: r.threshold, reverse=True):
        if row.false_hits:
            break
        best = row
    return best


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--low", type=float, default=0.80)
    parser.add_argument("--high", type=float, default=0.99)
    parser.add_argument("--step", type=float, default=0.01)
    args = parser.parse_args(argv)

    settings = get_settings()
    configure_logging(settings.log_level, settings.log_json)
    embedder = SentenceTransformerEmbedder(settings.embedding_model, settings.embedding_device)
    hits, misses = load_cache_pairs(settings.cache_pairs_path)
    hit_sims, miss_sims = pair_similarities(embedder, hits), pair_similarities(embedder, misses)
    thresholds = list(np.arange(args.low, args.high + args.step / 2, args.step))
    rows = sweep(hit_sims, miss_sims, thresholds)
    best = recommend(rows)

    out_dir = settings.reports_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    with (out_dir / "threshold_sweep.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["threshold", "true_hits", "false_hits", "hit_pairs", "miss_pairs"])
        w.writeheader()
        for r in rows:
            w.writerow(asdict(r))
    worst_miss = max(zip(miss_sims, misses, strict=False), key=lambda x: x[0])
    lines = [
        "# Semantic-cache threshold sweep",
        "",
        f"Embedding model: `{settings.embedding_model}` · {len(hits)} paraphrase pairs · {len(misses)} near-miss pairs",
        "",
        "| Threshold | Paraphrase recall | False hits (near-miss) |",
        "|---|---|---|",
    ]
    for r in rows:
        star = " **← recommended**" if best and r.threshold == best.threshold else ""
        lines.append(
            f"| {r.threshold:.2f} | {r.true_hits}/{r.hit_pairs} ({r.recall:.0%}) | {r.false_hits}/{r.miss_pairs}{star} |"
        )
    lines += [
        "",
        f"Highest near-miss similarity: {worst_miss[0]:.3f} for {worst_miss[1]!r}",
        f"Recommended CACHE_SIMILARITY_THRESHOLD: {best.threshold:.2f}"
        if best
        else "No zero-false-hit threshold in range.",
    ]
    md = "\n".join(lines) + "\n"
    (out_dir / "threshold_sweep.md").write_text(md, encoding="utf-8")
    (out_dir / "threshold_sweep.json").write_text(
        json.dumps(
            {"recommended": best.threshold if best else None, "hit_sims": hit_sims, "miss_sims": miss_sims}, indent=2
        ),
        encoding="utf-8",
    )
    print(md)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
