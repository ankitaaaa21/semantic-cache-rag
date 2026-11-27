"""Integrity checks for the committed corpus and evaluation data."""

from collections import Counter
from pathlib import Path

from rag_platform.evaluation.datasets import load_cache_pairs, load_eval_set, load_router_labels
from rag_platform.ingestion.chunker import chunk_document
from rag_platform.ingestion.loader import load_documents

ROOT = Path(__file__).resolve().parents[1]


def test_corpus_size_and_chunking():
    docs = load_documents(ROOT / "data" / "corpus")
    assert 40 <= len(docs) <= 200
    chunks = [c for d in docs for c in chunk_document(d, 500, 50)]
    assert len({c.chunk_id for c in chunks}) == len(chunks)


def test_eval_set_references_existing_documents():
    doc_ids = {d.doc_id for d in load_documents(ROOT / "data" / "corpus")}
    items = load_eval_set(ROOT / "data" / "eval" / "eval_set.json")
    assert len(items) >= 50
    for item in items:
        assert item.source_doc_ids and set(item.source_doc_ids) <= doc_ids, item.id
        assert item.reference_answer and item.paraphrases
        assert item.expected_route in ("simple", "complex")
    routes = Counter(i.expected_route for i in items)
    assert routes["simple"] > 0 and routes["complex"] > 0


def test_router_labels_and_cache_pairs():
    labels = load_router_labels(ROOT / "data" / "eval" / "router_labels.json")
    assert len(labels) == 100 and {lbl for _, lbl in labels} == {"simple", "complex"}
    hits, misses = load_cache_pairs(ROOT / "data" / "eval" / "cache_pairs.json")
    assert len(hits) == 50 and len(misses) == 50
