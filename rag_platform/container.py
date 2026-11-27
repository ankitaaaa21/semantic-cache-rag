"""Composition root: wires concrete components from settings.

Tests and the benchmark can pass their own embedder / LLM / Qdrant client.
"""

from __future__ import annotations

import time
from collections.abc import Callable

from qdrant_client import QdrantClient

from .caching.semantic_cache import SemanticCache
from .config import Settings
from .embeddings import Embedder, SentenceTransformerEmbedder
from .llm.client import LiteLLMClient, LLMClient
from .llm.pricing import PriceTable
from .rag.pipeline import Generator, Retriever
from .routing.escalation import EscalationPolicy
from .routing.router import LLMRouteClassifier, RuleBasedRouter
from .service import RAGService
from .storage.database import Database
from .storage.repositories import CorpusStateRepository, EvalRepository, RequestLogRepository
from .vector_store import ChunkStore, make_qdrant_client


def build_llm_client(settings: Settings) -> LiteLLMClient:
    return LiteLLMClient(
        ollama_api_base=settings.ollama_api_base,
        timeout_s=settings.llm_timeout_s,
        max_retries=settings.llm_max_retries,
        default_max_tokens=settings.llm_max_tokens,
        default_temperature=settings.llm_temperature,
    )


def build_service(
    settings: Settings,
    *,
    embedder: Embedder | None = None,
    llm: LLMClient | None = None,
    qdrant_client: QdrantClient | None = None,
    database: Database | None = None,
    clock: Callable[[], float] = time.time,
) -> RAGService:
    settings.ensure_dirs()
    embedder = embedder or SentenceTransformerEmbedder(settings.embedding_model, settings.embedding_device)
    llm = llm or build_llm_client(settings)
    client = qdrant_client or make_qdrant_client(settings)
    db = database or Database(settings.database_path)
    dim = embedder.dimension
    prices = PriceTable(settings.model_prices)
    chunk_store = ChunkStore(client, settings.qdrant_chunks_collection, dim)
    cache = SemanticCache(
        client,
        settings.qdrant_cache_collection,
        dim,
        threshold=settings.cache_similarity_threshold,
        ttl_seconds=settings.cache_ttl_seconds,
        clock=clock,
    )
    rule_router = RuleBasedRouter(settings.router_complexity_threshold)
    return RAGService(
        settings=settings,
        embedder=embedder,
        chunk_store=chunk_store,
        cache=cache,
        retriever=Retriever(embedder, chunk_store, settings.retrieval_top_k),
        generator=Generator(llm, prices, settings.llm_max_tokens, settings.llm_temperature),
        rule_router=rule_router,
        llm_router=LLMRouteClassifier(llm, settings.llm_small_model, rule_router),
        escalation=EscalationPolicy(settings.escalation_min_retrieval_score, settings.escalation_min_answer_chars),
        prices=prices,
        request_logs=RequestLogRepository(db),
        corpus_state=CorpusStateRepository(db),
        clock=clock,
    )


def build_eval_repository(settings: Settings, database: Database | None = None) -> EvalRepository:
    return EvalRepository(database or Database(settings.database_path))
