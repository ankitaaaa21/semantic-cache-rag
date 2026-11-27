"""Application service: ingestion plus the baseline and optimized query flows.

Optimized request flow (RAG Build Guide, Project 1)::

    vec = embed(normalize(query))
    hit = cache.lookup(vec, tenant, corpus_version)       # threshold + TTL
    if hit: return cached answer (cost 0)
    chunks = retrieve(vec)
    route  = router.decide(query, chunks)                  # simple | complex
    gen    = generate(small if simple else large)
    if simple and weak(gen): gen = generate(large)         # escalation
    cache.store(vec, gen); log(request)

The baseline flow is the same retrieval with the large model every time and
no cache, which is the comparison point for cost, latency and quality.
"""

from __future__ import annotations

import hashlib
import json
import logging
import time
import uuid
from collections.abc import Callable
from dataclasses import dataclass

from .caching.semantic_cache import DEFAULT_TENANT, CacheEntry, SemanticCache
from .config import Settings
from .domain import Generation, Mode, QueryResult, RetrievedChunk, Route
from .embeddings import Embedder
from .exceptions import CorpusNotIngestedError
from .ingestion.chunker import chunk_document
from .ingestion.loader import load_documents
from .llm.pricing import PriceTable
from .rag.pipeline import Generator, Retriever
from .routing.escalation import EscalationPolicy
from .routing.router import LLMRouteClassifier, RouteDecision, RuleBasedRouter
from .storage.repositories import CorpusStateRepository, RequestLogRepository
from .text import normalize_query
from .vector_store import ChunkStore

logger = logging.getLogger(__name__)

CORPUS_VERSION_KEY = "corpus_version"


@dataclass(frozen=True)
class IngestReport:
    documents: int
    chunks: int
    corpus_version: str
    previous_version: str | None
    version_changed: bool
    cache_entries_purged: int


def compute_corpus_version(
    doc_hashes: list[tuple[str, str]], *, chunk_size: int, overlap: int, embedding_model: str
) -> str:
    """Content-addressed version: changes iff documents or indexing settings change."""
    material = json.dumps(
        {"docs": sorted(doc_hashes), "chunk": [chunk_size, overlap], "embedding": embedding_model},
        sort_keys=True,
    )
    return "c-" + hashlib.sha256(material.encode("utf-8")).hexdigest()[:12]


class RAGService:
    def __init__(
        self,
        *,
        settings: Settings,
        embedder: Embedder,
        chunk_store: ChunkStore,
        cache: SemanticCache,
        retriever: Retriever,
        generator: Generator,
        rule_router: RuleBasedRouter,
        llm_router: LLMRouteClassifier | None,
        escalation: EscalationPolicy,
        prices: PriceTable,
        request_logs: RequestLogRepository,
        corpus_state: CorpusStateRepository,
        clock: Callable[[], float] = time.time,
    ) -> None:
        self.settings = settings
        self.embedder = embedder
        self.chunk_store = chunk_store
        self.cache = cache
        self.retriever = retriever
        self.generator = generator
        self.rule_router = rule_router
        self.llm_router = llm_router
        self.escalation = escalation
        self.prices = prices
        self.request_logs = request_logs
        self.corpus_state = corpus_state
        self.clock = clock

    # ------------------------------------------------------------------ state
    @property
    def corpus_version(self) -> str | None:
        return self.corpus_state.get(CORPUS_VERSION_KEY)

    def _require_corpus_version(self) -> str:
        version = self.corpus_version
        if version is None:
            raise CorpusNotIngestedError("No documents ingested yet. Call POST /v1/ingest first.")
        return version

    # ------------------------------------------------------------- ingestion
    def ingest(self, *, reset: bool = False, force_new_version: bool = False) -> IngestReport:
        s = self.settings
        docs = load_documents(s.corpus_dir)
        if not docs:
            raise ValueError(f"No .md/.txt documents found in {s.corpus_dir}")
        chunks = [c for d in docs for c in chunk_document(d, s.chunk_size_tokens, s.chunk_overlap_tokens)]
        vectors = self.embedder.embed([c.text for c in chunks])
        if reset:
            self.chunk_store.reset()
        else:
            self.chunk_store.delete_docs_not_in([d.doc_id for d in docs])
        self.chunk_store.upsert(chunks, vectors)

        previous = self.corpus_version
        version = compute_corpus_version(
            [(d.doc_id, d.content_hash) for d in docs],
            chunk_size=s.chunk_size_tokens,
            overlap=s.chunk_overlap_tokens,
            embedding_model=self.embedder.model_name,
        )
        if force_new_version:
            version = f"{version}.{int(self.clock())}"
        changed = version != previous
        purged = 0
        if changed:
            self.corpus_state.set(CORPUS_VERSION_KEY, version)
            purged = self.cache.purge_stale(version)
        logger.info(
            "Ingestion complete",
            extra={"documents": len(docs), "chunks": len(chunks), "corpus_version": version, "purged": purged},
        )
        return IngestReport(len(docs), len(chunks), version, previous, changed, purged)

    def invalidate_cache(self) -> int:
        """Remove all cache entries (e.g. after a prompt change)."""
        n = self.cache.count()
        self.cache.clear()
        return n

    # --------------------------------------------------------------- routing
    def _decide_route(self, query: str, chunks: list[RetrievedChunk]) -> RouteDecision:
        mode = self.settings.router_mode
        if mode == "always_small":
            return RouteDecision(Route.SIMPLE, 0.0, "always_small")
        if mode == "always_large":
            return RouteDecision(Route.COMPLEX, 0.0, "always_large")
        if mode == "llm" and self.llm_router is not None:
            return self.llm_router.decide(query, chunks)
        return self.rule_router.decide(query, chunks)

    # ---------------------------------------------------------------- answer
    def answer(
        self,
        query: str,
        *,
        mode: Mode = Mode.OPTIMIZED,
        tenant_id: str | None = None,
        use_cache: bool = True,
        personalized: bool = False,
        run_id: str | None = None,
    ) -> QueryResult:
        request_id = str(uuid.uuid4())
        tenant = tenant_id or DEFAULT_TENANT
        t0 = time.perf_counter()
        try:
            version = self._require_corpus_version()
            if mode == Mode.BASELINE:
                result = self._answer_baseline(request_id, query, version, t0)
            else:
                cache_allowed = self.settings.cache_enabled and use_cache and not personalized
                result = self._answer_optimized(request_id, query, version, tenant, cache_allowed, t0)
        except Exception as exc:
            latency = (time.perf_counter() - t0) * 1000
            self.request_logs.log_failure(
                request_id=request_id,
                mode=mode.value,
                tenant_id=tenant,
                query=query,
                latency_ms=latency,
                error=f"{type(exc).__name__}: {exc}",
                run_id=run_id,
            )
            logger.error("Request failed", extra={"request_id": request_id, "error": str(exc)[:300]})
            raise
        self.request_logs.log_success(result, tenant_id=tenant, run_id=run_id)
        logger.info(
            "Request served",
            extra={
                "request_id": request_id,
                "mode": mode.value,
                "cache_hit": result.cache_hit,
                "route": result.route.value if result.route else None,
                "model": result.final_model,
                "escalated": result.escalated,
                "latency_ms": round(result.latency_ms, 1),
                "cost_usd": round(result.cost_usd, 8),
            },
        )
        return result

    def _answer_baseline(self, request_id: str, query: str, version: str, t0: float) -> QueryResult:
        timings: dict[str, float] = {}
        t = time.perf_counter()
        vec = self.embedder.embed([normalize_query(query)])[0]
        chunks = self.retriever.retrieve(query, vector=vec)
        timings["retrieval_ms"] = (time.perf_counter() - t) * 1000
        large = self.settings.llm_large_model
        gen = self.generator.generate(query, chunks, large)
        timings["generation_ms"] = gen.latency_ms
        return self._result(
            request_id,
            query,
            Mode.BASELINE,
            version,
            gen,
            chunks,
            t0,
            timings,
            route=None,
            route_score=None,
            initial_model=large,
            escalated=False,
            escalation_reason=None,
            counterfactual=gen.cost_usd,
            input_tokens=gen.input_tokens,
            output_tokens=gen.output_tokens,
            cost=gen.cost_usd,
        )

    def _answer_optimized(
        self, request_id: str, query: str, version: str, tenant: str, cache_allowed: bool, t0: float
    ) -> QueryResult:
        timings: dict[str, float] = {}
        normalized = normalize_query(query)
        t = time.perf_counter()
        vec = self.embedder.embed([normalized])[0]
        timings["embed_ms"] = (time.perf_counter() - t) * 1000

        nearest: float | None = None
        if cache_allowed:
            t = time.perf_counter()
            lookup = self.cache.lookup(vec, tenant_id=tenant, corpus_version=version)
            timings["cache_ms"] = (time.perf_counter() - t) * 1000
            nearest = lookup.nearest_similarity
            if lookup.hit and lookup.entry is not None:
                e = lookup.entry
                return QueryResult(
                    request_id=request_id,
                    query=query,
                    mode=Mode.OPTIMIZED,
                    answer=e.answer,
                    citations=e.citations,
                    cache_hit=True,
                    cache_similarity=nearest,
                    route=None,
                    route_score=None,
                    initial_model=None,
                    final_model=e.model,
                    escalated=False,
                    escalation_reason=None,
                    input_tokens=0,
                    output_tokens=0,
                    cost_usd=0.0,
                    counterfactual_cost_usd=e.counterfactual_cost_usd,
                    latency_ms=(time.perf_counter() - t0) * 1000,
                    retrieval_top_score=e.retrieval_top_score,
                    retrieved_doc_ids=e.retrieved_doc_ids,
                    corpus_version=version,
                    timings_ms=timings,
                )

        t = time.perf_counter()
        chunks = self.retriever.retrieve(query, vector=vec)
        timings["retrieval_ms"] = (time.perf_counter() - t) * 1000

        decision = self._decide_route(query, chunks)
        s = self.settings
        initial_model = s.llm_small_model if decision.route == Route.SIMPLE else s.llm_large_model
        gen = self.generator.generate(query, chunks, initial_model)
        timings["generation_ms"] = gen.latency_ms
        in_tok, out_tok, cost = gen.input_tokens, gen.output_tokens, gen.cost_usd
        counterfactual = self.prices.cost(s.llm_large_model, gen.input_tokens, gen.output_tokens)

        escalated, reason = False, None
        if decision.route == Route.SIMPLE and s.escalation_enabled:
            reason = self.escalation.check(gen, chunks)
            if reason is not None:
                logger.info(
                    "Escalating to large model",
                    extra={"request_id": request_id, "reason": reason, "small_answer": gen.answer[:200]},
                )
                escalated = True
                gen = self.generator.generate(query, chunks, s.llm_large_model)
                timings["escalation_ms"] = gen.latency_ms
                in_tok += gen.input_tokens
                out_tok += gen.output_tokens
                cost += gen.cost_usd
                counterfactual = gen.cost_usd

        result = self._result(
            request_id,
            query,
            Mode.OPTIMIZED,
            version,
            gen,
            chunks,
            t0,
            timings,
            route=decision.route,
            route_score=decision.score,
            initial_model=initial_model,
            escalated=escalated,
            escalation_reason=reason,
            counterfactual=counterfactual,
            input_tokens=in_tok,
            output_tokens=out_tok,
            cost=cost,
        )
        result.cache_similarity = nearest
        if cache_allowed:
            t = time.perf_counter()
            self.cache.store(
                vec,
                CacheEntry(
                    query=query,
                    normalized_query=normalized,
                    answer=result.answer,
                    citations=result.citations,
                    model=gen.model,
                    input_tokens=in_tok,
                    output_tokens=out_tok,
                    cost_usd=cost,
                    counterfactual_cost_usd=counterfactual,
                    retrieval_top_score=result.retrieval_top_score,
                    retrieved_doc_ids=result.retrieved_doc_ids,
                    corpus_version=version,
                    tenant_id=tenant,
                    created_at=self.clock(),
                ),
            )
            timings["cache_store_ms"] = (time.perf_counter() - t) * 1000
            result.latency_ms = (time.perf_counter() - t0) * 1000
        return result

    @staticmethod
    def _result(
        request_id: str,
        query: str,
        mode: Mode,
        version: str,
        gen: Generation,
        chunks: list[RetrievedChunk],
        t0: float,
        timings: dict[str, float],
        *,
        route: Route | None,
        route_score: float | None,
        initial_model: str,
        escalated: bool,
        escalation_reason: str | None,
        counterfactual: float,
        input_tokens: int,
        output_tokens: int,
        cost: float,
    ) -> QueryResult:
        doc_ids: list[str] = []
        for c in chunks:
            if c.chunk.doc_id not in doc_ids:
                doc_ids.append(c.chunk.doc_id)
        return QueryResult(
            request_id=request_id,
            query=query,
            mode=mode,
            answer=gen.answer,
            citations=gen.citations,
            cache_hit=False,
            cache_similarity=None,
            route=route,
            route_score=route_score,
            initial_model=initial_model,
            final_model=gen.model,
            escalated=escalated,
            escalation_reason=escalation_reason,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            cost_usd=cost,
            counterfactual_cost_usd=counterfactual,
            latency_ms=(time.perf_counter() - t0) * 1000,
            retrieval_top_score=max((c.score for c in chunks), default=None),
            retrieved_doc_ids=doc_ids,
            corpus_version=version,
            timings_ms=timings,
        )
