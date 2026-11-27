"""Embedding-similarity cache stored in its own Qdrant collection.

Lookup rules (all must hold for a hit):
  * same tenant (answers never cross tenants),
  * same ``corpus_version`` (answers never outlive the data they came from),
  * younger than the TTL (second safety net),
  * cosine similarity of the normalised query >= threshold.

Only clean answers are stored: never errors, empty answers, refusals,
answers without citations, or personalised answers.
"""

from __future__ import annotations

import logging
import time
import uuid
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
from qdrant_client import QdrantClient, models

from ..domain import Citation
from ..exceptions import VectorStoreError
from ..rag.prompts import is_refusal
from ..vector_store import ensure_collection, recreate_collection

logger = logging.getLogger(__name__)

CACHE_NAMESPACE = uuid.UUID("b8f1e7f4-2a71-4c55-8f0e-1f3c9c5a7d20")
DEFAULT_TENANT = "public"


@dataclass(frozen=True)
class CacheEntry:
    query: str
    normalized_query: str
    answer: str
    citations: list[Citation]
    model: str
    input_tokens: int
    output_tokens: int
    cost_usd: float
    counterfactual_cost_usd: float
    retrieval_top_score: float | None
    retrieved_doc_ids: list[str]
    corpus_version: str
    tenant_id: str
    created_at: float


@dataclass(frozen=True)
class CacheLookup:
    """Result of a lookup. ``nearest_similarity`` is reported even on a miss."""

    hit: bool
    entry: CacheEntry | None
    nearest_similarity: float | None
    reason: str


def is_cacheable(answer: str, citations: list[Citation]) -> tuple[bool, str]:
    if not answer.strip():
        return False, "empty_answer"
    if is_refusal(answer):
        return False, "refusal"
    if not citations:
        return False, "no_citations"
    return True, "ok"


class SemanticCache:
    def __init__(
        self,
        client: QdrantClient,
        collection: str,
        dimension: int,
        *,
        threshold: float,
        ttl_seconds: int,
        clock: Callable[[], float] = time.time,
    ) -> None:
        self.client = client
        self.collection = collection
        self.dimension = dimension
        self.threshold = threshold
        self.ttl_seconds = ttl_seconds
        self.clock = clock
        ensure_collection(client, collection, dimension)

    @staticmethod
    def point_id(tenant_id: str, corpus_version: str, normalized_query: str) -> str:
        """Deterministic UUID: re-storing the same question overwrites the entry."""
        return str(uuid.uuid5(CACHE_NAMESPACE, f"{tenant_id}|{corpus_version}|{normalized_query}"))

    def _filter(self, tenant_id: str, corpus_version: str) -> models.Filter:
        return models.Filter(
            must=[
                models.FieldCondition(key="tenant_id", match=models.MatchValue(value=tenant_id)),
                models.FieldCondition(key="corpus_version", match=models.MatchValue(value=corpus_version)),
                models.FieldCondition(key="created_at", range=models.Range(gte=self.clock() - self.ttl_seconds)),
            ]
        )

    def lookup(self, vector: np.ndarray, *, tenant_id: str, corpus_version: str) -> CacheLookup:
        try:
            points = self.client.query_points(
                self.collection,
                query=vector.tolist(),
                query_filter=self._filter(tenant_id, corpus_version),
                limit=1,
                with_payload=True,
            ).points
        except Exception as exc:
            # A broken cache must never break answering: degrade to a miss.
            logger.warning("Cache lookup failed; treating as miss", extra={"error": str(exc)[:200]})
            return CacheLookup(hit=False, entry=None, nearest_similarity=None, reason="cache_error")
        if not points:
            return CacheLookup(hit=False, entry=None, nearest_similarity=None, reason="empty")
        best = points[0]
        sim = float(best.score)
        if sim < self.threshold:
            return CacheLookup(hit=False, entry=None, nearest_similarity=sim, reason="below_threshold")
        return CacheLookup(
            hit=True, entry=self._entry_from_payload(best.payload or {}), nearest_similarity=sim, reason="hit"
        )

    def store(self, vector: np.ndarray, entry: CacheEntry) -> str | None:
        ok, reason = is_cacheable(entry.answer, entry.citations)
        if not ok:
            logger.debug("Not caching answer", extra={"reason": reason})
            return None
        pid = self.point_id(entry.tenant_id, entry.corpus_version, entry.normalized_query)
        payload = {
            "query": entry.query,
            "normalized_query": entry.normalized_query,
            "answer": entry.answer,
            "citations": [c.to_dict() for c in entry.citations],
            "model": entry.model,
            "input_tokens": entry.input_tokens,
            "output_tokens": entry.output_tokens,
            "cost_usd": entry.cost_usd,
            "counterfactual_cost_usd": entry.counterfactual_cost_usd,
            "retrieval_top_score": entry.retrieval_top_score,
            "retrieved_doc_ids": entry.retrieved_doc_ids,
            "corpus_version": entry.corpus_version,
            "tenant_id": entry.tenant_id,
            "created_at": entry.created_at,
        }
        try:
            self.client.upsert(
                self.collection, points=[models.PointStruct(id=pid, vector=vector.tolist(), payload=payload)]
            )
        except Exception as exc:
            logger.warning("Cache store failed", extra={"error": str(exc)[:200]})
            return None
        return pid

    def count(self) -> int:
        try:
            return int(self.client.count(self.collection, exact=True).count)
        except Exception as exc:
            raise VectorStoreError(f"Cache count failed: {exc}") from exc

    def clear(self) -> None:
        """Drop every cache entry."""
        recreate_collection(self.client, self.collection, self.dimension)

    def purge_stale(self, current_version: str) -> int:
        """Physically delete entries from old corpus versions or past their TTL."""
        stale = models.Filter(
            should=[
                models.Filter(
                    must_not=[
                        models.FieldCondition(key="corpus_version", match=models.MatchValue(value=current_version))
                    ]
                ),
                models.Filter(
                    must=[
                        models.FieldCondition(key="created_at", range=models.Range(lt=self.clock() - self.ttl_seconds))
                    ]
                ),
            ]
        )
        try:
            n = int(self.client.count(self.collection, count_filter=stale, exact=True).count)
            if n:
                self.client.delete(self.collection, points_selector=models.FilterSelector(filter=stale))
        except Exception as exc:
            raise VectorStoreError(f"Cache purge failed: {exc}") from exc
        return n

    @staticmethod
    def _entry_from_payload(p: dict) -> CacheEntry:
        return CacheEntry(
            query=str(p.get("query", "")),
            normalized_query=str(p.get("normalized_query", "")),
            answer=str(p.get("answer", "")),
            citations=[Citation.from_dict(c) for c in p.get("citations", [])],
            model=str(p.get("model", "")),
            input_tokens=int(p.get("input_tokens", 0)),
            output_tokens=int(p.get("output_tokens", 0)),
            cost_usd=float(p.get("cost_usd", 0.0)),
            counterfactual_cost_usd=float(p.get("counterfactual_cost_usd", 0.0)),
            retrieval_top_score=p.get("retrieval_top_score"),
            retrieved_doc_ids=list(p.get("retrieved_doc_ids", [])),
            corpus_version=str(p.get("corpus_version", "")),
            tenant_id=str(p.get("tenant_id", "")),
            created_at=float(p.get("created_at", 0.0)),
        )
