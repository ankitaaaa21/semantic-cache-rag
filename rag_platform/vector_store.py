"""Qdrant-backed store for document chunks."""

from __future__ import annotations

import logging
from collections.abc import Sequence

import numpy as np
from qdrant_client import QdrantClient, models

from .config import Settings
from .domain import Chunk, RetrievedChunk
from .exceptions import ConfigurationError, VectorStoreError

logger = logging.getLogger(__name__)


def recreate_collection(client: QdrantClient, name: str, dimension: int) -> None:
    """Drop and recreate ``name``, guaranteeing it is empty afterwards.

    On Windows, embedded (on-disk) Qdrant cannot always remove a collection's open files, and the old
    points reappear when the collection is recreated. Any points that survive are deleted explicitly.
    """
    try:
        if client.collection_exists(name):
            client.delete_collection(name)
        ensure_collection(client, name, dimension)
        if client.count(name, exact=True).count:
            client.delete(name, points_selector=models.FilterSelector(filter=models.Filter()))
        remaining = client.count(name, exact=True).count
    except Exception as exc:
        raise VectorStoreError(f"Failed to recreate '{name}': {exc}") from exc
    if remaining:
        raise VectorStoreError(f"Collection '{name}' still has {remaining} points after reset")


def make_qdrant_client(settings: Settings) -> QdrantClient:
    """Server mode if QDRANT_URL is set, otherwise embedded on-disk mode."""
    if settings.qdrant_url:
        api_key = settings.qdrant_api_key.get_secret_value() if settings.qdrant_api_key else None
        return QdrantClient(url=settings.qdrant_url, api_key=api_key, timeout=30)
    settings.qdrant_path.mkdir(parents=True, exist_ok=True)
    return QdrantClient(path=str(settings.qdrant_path))


def ensure_collection(client: QdrantClient, name: str, dimension: int) -> None:
    """Create ``name`` if missing; fail loudly on a dimension mismatch."""
    try:
        if client.collection_exists(name):
            info = client.get_collection(name)
            vectors = info.config.params.vectors
            size = vectors.size if isinstance(vectors, models.VectorParams) else None
            if size is not None and size != dimension:
                raise ConfigurationError(
                    f"Collection '{name}' has dimension {size} but the embedder produces "
                    f"{dimension}. Re-ingest with reset=true after changing EMBEDDING_MODEL."
                )
            return
        client.create_collection(
            collection_name=name,
            vectors_config=models.VectorParams(size=dimension, distance=models.Distance.COSINE),
        )
    except ConfigurationError:
        raise
    except Exception as exc:  # network / server errors
        raise VectorStoreError(f"Qdrant unavailable while preparing '{name}': {exc}") from exc


class ChunkStore:
    """CRUD + similarity search over the chunks collection."""

    def __init__(self, client: QdrantClient, collection: str, dimension: int) -> None:
        self.client = client
        self.collection = collection
        self.dimension = dimension
        ensure_collection(client, collection, dimension)

    def reset(self) -> None:
        recreate_collection(self.client, self.collection, self.dimension)

    def upsert(self, chunks: Sequence[Chunk], vectors: np.ndarray) -> int:
        if len(chunks) != len(vectors):
            raise ValueError("chunks and vectors must have the same length")
        points = [
            models.PointStruct(
                id=c.chunk_id,
                vector=v.tolist(),
                payload={
                    "doc_id": c.doc_id,
                    "index": c.index,
                    "text": c.text,
                    "title": c.title,
                    "source": c.source,
                },
            )
            for c, v in zip(chunks, vectors, strict=True)
        ]
        try:
            for start in range(0, len(points), 256):
                self.client.upsert(self.collection, points=points[start : start + 256])
        except Exception as exc:
            raise VectorStoreError(f"Upsert into '{self.collection}' failed: {exc}") from exc
        return len(points)

    def delete_docs_not_in(self, doc_ids: Sequence[str]) -> None:
        """Remove chunks of documents that are no longer in the corpus."""
        try:
            self.client.delete(
                self.collection,
                points_selector=models.FilterSelector(
                    filter=models.Filter(
                        must_not=[models.FieldCondition(key="doc_id", match=models.MatchAny(any=list(doc_ids)))]
                    )
                ),
            )
        except Exception as exc:
            raise VectorStoreError(f"Delete from '{self.collection}' failed: {exc}") from exc

    def count(self) -> int:
        try:
            return int(self.client.count(self.collection, exact=True).count)
        except Exception as exc:
            raise VectorStoreError(f"Count on '{self.collection}' failed: {exc}") from exc

    def search(self, vector: np.ndarray, top_k: int) -> list[RetrievedChunk]:
        try:
            hits = self.client.query_points(
                self.collection, query=vector.tolist(), limit=top_k, with_payload=True
            ).points
        except Exception as exc:
            raise VectorStoreError(f"Search on '{self.collection}' failed: {exc}") from exc
        results: list[RetrievedChunk] = []
        for h in hits:
            p = h.payload or {}
            results.append(
                RetrievedChunk(
                    chunk=Chunk(
                        chunk_id=str(h.id),
                        doc_id=str(p.get("doc_id", "")),
                        index=int(p.get("index", 0)),
                        text=str(p.get("text", "")),
                        title=str(p.get("title", "")),
                        source=str(p.get("source", "")),
                    ),
                    score=float(h.score),
                )
            )
        return results
