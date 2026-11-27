from pathlib import Path

import pytest

from rag_platform.domain import Document
from rag_platform.ingestion.chunker import chunk_document, chunk_id_for
from rag_platform.ingestion.loader import load_documents
from rag_platform.text import count_words, normalize_query


def test_normalize_query_strips_case_punctuation_and_whitespace():
    assert normalize_query("  How do I RESET my password?!  ") == "how do i reset my password"
    assert normalize_query("e-mail") == "e mail"


def test_loader_produces_stable_ids_and_titles(corpus_dir: Path):
    docs = load_documents(corpus_dir)
    ids = [d.doc_id for d in docs]
    assert ids == sorted(ids)
    assert "handbook/time-off" in ids
    tod = next(d for d in docs if d.doc_id == "handbook/time-off")
    assert tod.title == "Time Off Policy"
    assert load_documents(corpus_dir)[0].content_hash == docs[0].content_hash


def test_loader_missing_dir_raises(tmp_path: Path):
    with pytest.raises(FileNotFoundError):
        load_documents(tmp_path / "nope")


def _doc(text: str) -> Document:
    return Document(doc_id="d", title="T", text=text, source="d.md", content_hash="h")


def test_chunker_respects_size_and_overlap():
    paras = [" ".join(f"w{p}_{i}" for i in range(40)) for p in range(10)]  # 400 words
    chunks = chunk_document(_doc("\n\n".join(paras)), chunk_size=100, overlap=20)
    assert len(chunks) >= 4
    assert all(count_words(c.text) <= 100 for c in chunks)
    # overlap: the last 20 words of chunk i start chunk i+1
    for a, b in zip(chunks, chunks[1:], strict=False):
        assert b.text.split()[:20] == a.text.split()[-20:]
    assert [c.index for c in chunks] == list(range(len(chunks)))
    assert chunks[0].chunk_id == chunk_id_for("d", 0)


def test_chunker_short_document_is_single_chunk_and_deterministic():
    a = chunk_document(_doc("One short paragraph."), 500, 50)
    b = chunk_document(_doc("One short paragraph."), 500, 50)
    assert len(a) == 1 and a[0].chunk_id == b[0].chunk_id


def test_chunker_splits_giant_sentence():
    chunks = chunk_document(_doc(" ".join(["word"] * 1200)), chunk_size=200, overlap=0)
    assert all(count_words(c.text) <= 200 for c in chunks)
    assert sum(count_words(c.text) for c in chunks) == 1200


def test_chunker_rejects_bad_overlap():
    with pytest.raises(ValueError):
        chunk_document(_doc("x"), chunk_size=50, overlap=50)
