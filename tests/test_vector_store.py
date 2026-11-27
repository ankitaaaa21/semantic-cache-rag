import numpy as np
import pytest
from qdrant_client import QdrantClient

from rag_platform.domain import Chunk
from rag_platform.exceptions import ConfigurationError
from rag_platform.vector_store import ChunkStore


def _chunk(i: int, doc: str = "d") -> Chunk:
    from rag_platform.ingestion.chunker import chunk_id_for

    return Chunk(chunk_id=chunk_id_for(doc, i), doc_id=doc, index=i, text=f"t{i}", title="T", source="s")


def test_upsert_is_idempotent_and_search_orders_by_similarity():
    store = ChunkStore(QdrantClient(":memory:"), "c", 3)
    vecs = np.eye(3, dtype=np.float32)
    store.upsert([_chunk(0), _chunk(1), _chunk(2)], vecs)
    store.upsert([_chunk(0), _chunk(1), _chunk(2)], vecs)
    assert store.count() == 3
    hits = store.search(np.array([0.1, 0.9, 0.0], dtype=np.float32), top_k=2)
    assert [h.chunk.index for h in hits] == [1, 0]
    assert hits[0].score > hits[1].score


def test_delete_docs_not_in_and_reset():
    store = ChunkStore(QdrantClient(":memory:"), "c", 3)
    store.upsert([_chunk(0, "a"), _chunk(0, "b")], np.eye(3, dtype=np.float32)[:2])
    store.delete_docs_not_in(["a"])
    assert store.count() == 1
    store.reset()
    assert store.count() == 0


def test_dimension_mismatch_is_reported():
    client = QdrantClient(":memory:")
    ChunkStore(client, "c", 3)
    with pytest.raises(ConfigurationError):
        ChunkStore(client, "c", 4)
