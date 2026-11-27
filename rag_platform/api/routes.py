"""HTTP endpoints. Business logic lives in RAGService; this layer only adapts."""

from __future__ import annotations

import time

from fastapi import APIRouter, Depends, Query, Request
from starlette.concurrency import run_in_threadpool

from .. import __version__
from ..evaluation.metrics import summarize_requests
from ..service import RAGService
from .schemas import (
    CacheInvalidateResponse,
    CacheStatsResponse,
    CitationOut,
    ErrorResponse,
    HealthResponse,
    IngestRequest,
    IngestResponse,
    QueryRequest,
    QueryResponse,
)
from .security import api_key_header, require_api_key

router = APIRouter()
_ERRORS = {401: {"model": ErrorResponse}, 409: {"model": ErrorResponse}, 503: {"model": ErrorResponse}}


def get_service(request: Request) -> RAGService:
    return request.app.state.service


def auth(request: Request, key: str | None = Depends(api_key_header)) -> None:
    require_api_key(request, key)


@router.get("/health", response_model=HealthResponse, tags=["ops"])
def health(service: RAGService = Depends(get_service)) -> HealthResponse:
    try:
        chunks: int | None = service.chunk_store.count()
        vs = "ok"
    except Exception:
        chunks, vs = None, "unavailable"
    version = service.corpus_version
    status = "ok" if vs == "ok" and version else ("not_ingested" if vs == "ok" else "degraded")
    return HealthResponse(
        status=status,
        version=__version__,
        vector_store=vs,
        indexed_chunks=chunks,
        corpus_version=version,
        small_model=service.settings.llm_small_model,
        large_model=service.settings.llm_large_model,
    )


@router.post("/v1/query", response_model=QueryResponse, responses=_ERRORS, tags=["rag"], dependencies=[Depends(auth)])
async def query(body: QueryRequest, service: RAGService = Depends(get_service)) -> QueryResponse:
    r = await run_in_threadpool(
        service.answer,
        body.query,
        mode=body.mode,
        tenant_id=body.tenant_id,
        use_cache=body.use_cache,
        personalized=body.personalized,
    )
    return QueryResponse(
        request_id=r.request_id,
        answer=r.answer,
        citations=[
            CitationOut(ref=c.ref, doc_id=c.doc_id, chunk_id=c.chunk_id, title=c.title, inferred=c.inferred)
            for c in r.citations
        ],
        mode=r.mode,
        cache_hit=r.cache_hit,
        cache_similarity=r.cache_similarity,
        route=r.route.value if r.route else None,
        model=r.final_model,
        escalated=r.escalated,
        escalation_reason=r.escalation_reason,
        input_tokens=r.input_tokens,
        output_tokens=r.output_tokens,
        estimated_cost_usd=r.cost_usd,
        latency_ms=r.latency_ms,
        corpus_version=r.corpus_version,
    )


@router.post(
    "/v1/ingest", response_model=IngestResponse, responses=_ERRORS, tags=["admin"], dependencies=[Depends(auth)]
)
async def ingest(body: IngestRequest, service: RAGService = Depends(get_service)) -> IngestResponse:
    rep = await run_in_threadpool(service.ingest, reset=body.reset, force_new_version=body.force_new_version)
    return IngestResponse(**rep.__dict__)


@router.get("/v1/cache/stats", response_model=CacheStatsResponse, tags=["cache"])
def cache_stats(service: RAGService = Depends(get_service)) -> CacheStatsResponse:
    return CacheStatsResponse(
        entries=service.cache.count(),
        threshold=service.cache.threshold,
        ttl_seconds=service.cache.ttl_seconds,
        corpus_version=service.corpus_version,
    )


@router.post(
    "/v1/cache/invalidate",
    response_model=CacheInvalidateResponse,
    responses=_ERRORS,
    tags=["cache"],
    dependencies=[Depends(auth)],
)
def cache_invalidate(service: RAGService = Depends(get_service)) -> CacheInvalidateResponse:
    return CacheInvalidateResponse(entries_removed=service.invalidate_cache())


@router.get("/v1/metrics/summary", tags=["metrics"])
def metrics_summary(
    service: RAGService = Depends(get_service),
    mode: str | None = Query(None, pattern="^(baseline|optimized)$"),
    window_hours: float | None = Query(None, gt=0, le=24 * 365),
    run_id: str | None = Query(None, max_length=100),
) -> dict:
    since = time.time() - window_hours * 3600 if window_hours else None
    rows = service.request_logs.fetch(since_ts=since, mode=mode, run_id=run_id)
    s = service.settings
    return summarize_requests(rows, small_model=s.llm_small_model, large_model=s.llm_large_model)
