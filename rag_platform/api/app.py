"""FastAPI application factory.

Run with::

    uvicorn rag_platform.api.app:create_app --factory --port 8000
"""

from __future__ import annotations

import logging
import time
import uuid
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
from starlette.exceptions import HTTPException as StarletteHTTPException

from .. import __version__
from ..config import Settings, get_settings
from ..exceptions import RAGError
from ..logging_config import configure_logging
from ..service import RAGService
from .routes import router

logger = logging.getLogger(__name__)


def create_app(settings: Settings | None = None, service: RAGService | None = None) -> FastAPI:
    """Build the app. Pass ``service`` to inject a pre-built (e.g. test) service."""
    settings = settings or get_settings()

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        configure_logging(settings.log_level, settings.log_json)
        if service is None:
            from ..container import build_service

            app.state.service = build_service(settings)
        else:
            app.state.service = service
        if settings.api_key is None:
            logger.warning("API_KEY is not set: endpoints are unauthenticated (fine for local development only)")
        if app.state.service.corpus_version is None:
            if settings.auto_ingest:
                report = app.state.service.ingest(reset=True)
                logger.info("Auto-ingested corpus", extra={"documents": report.documents, "chunks": report.chunks})
            else:
                logger.warning("No corpus ingested yet: call POST /v1/ingest")
        yield

    app = FastAPI(
        title="Semantic Cache & Cost-Aware Routing RAG API",
        version=__version__,
        description="RAG service with an embedding-similarity answer cache and small/large model routing.",
        lifespan=lifespan,
    )
    app.state.settings = settings
    if service is not None:
        app.state.service = service
    app.include_router(router)

    @app.middleware("http")
    async def request_context(request: Request, call_next):  # type: ignore[no-untyped-def]
        rid = request.headers.get("X-Request-ID") or str(uuid.uuid4())
        request.state.request_id = rid
        t0 = time.perf_counter()
        response = await call_next(request)
        response.headers["X-Request-ID"] = rid
        logger.info(
            "http",
            extra={
                "method": request.method,
                "path": request.url.path,
                "status": response.status_code,
                "duration_ms": round((time.perf_counter() - t0) * 1000, 1),
                "http_request_id": rid,
            },
        )
        return response

    @app.exception_handler(RAGError)
    async def rag_error_handler(request: Request, exc: RAGError) -> JSONResponse:
        return JSONResponse(
            status_code=exc.status_code,
            content={
                "error": {
                    "code": exc.code,
                    "message": str(exc),
                    "request_id": getattr(request.state, "request_id", None),
                }
            },
        )

    @app.exception_handler(StarletteHTTPException)
    async def http_error_handler(request: Request, exc: StarletteHTTPException) -> JSONResponse:
        code = {401: "unauthorized", 404: "not_found", 405: "method_not_allowed"}.get(exc.status_code, "http_error")
        return JSONResponse(
            status_code=exc.status_code,
            content={
                "error": {
                    "code": code,
                    "message": str(exc.detail),
                    "request_id": getattr(request.state, "request_id", None),
                }
            },
            headers=getattr(exc, "headers", None),
        )

    @app.exception_handler(Exception)
    async def unhandled(request: Request, exc: Exception) -> JSONResponse:
        logger.exception("Unhandled error")
        return JSONResponse(
            status_code=500,
            content={
                "error": {
                    "code": "internal_error",
                    "message": "Internal server error",
                    "request_id": getattr(request.state, "request_id", None),
                }
            },
        )

    return app
