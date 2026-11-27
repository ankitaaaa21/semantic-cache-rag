"""Request/response models for the HTTP API."""

from __future__ import annotations

from pydantic import BaseModel, Field, field_validator

from ..domain import Mode


class QueryRequest(BaseModel):
    query: str = Field(..., min_length=1, max_length=2000, description="The user's question.")
    mode: Mode = Field(Mode.OPTIMIZED, description="'optimized' (cache + routing) or 'baseline' (always large).")
    tenant_id: str | None = Field(None, max_length=64, pattern=r"^[A-Za-z0-9_.-]+$", description="Cache partition key.")
    use_cache: bool = Field(True, description="Set false to bypass the semantic cache.")
    personalized: bool = Field(False, description="Mark answers that depend on who is asking; they are never cached.")

    @field_validator("query")
    @classmethod
    def _not_blank(cls, v: str) -> str:
        if not v.strip():
            raise ValueError("query must not be blank")
        return v.strip()


class CitationOut(BaseModel):
    ref: int
    doc_id: str
    chunk_id: str
    title: str
    inferred: bool = Field(False, description="Matched by text overlap; the model gave no [n] marker.")


class QueryResponse(BaseModel):
    request_id: str
    answer: str
    citations: list[CitationOut]
    mode: Mode
    cache_hit: bool
    cache_similarity: float | None
    route: str | None
    model: str | None
    escalated: bool
    escalation_reason: str | None
    input_tokens: int
    output_tokens: int
    estimated_cost_usd: float = Field(description="API-equivalent estimate; local inference costs $0.")
    latency_ms: float
    corpus_version: str


class IngestRequest(BaseModel):
    reset: bool = Field(False, description="Drop and rebuild the chunk collection.")
    force_new_version: bool = Field(False, description="Bump corpus_version even if content is unchanged.")


class IngestResponse(BaseModel):
    documents: int
    chunks: int
    corpus_version: str
    previous_version: str | None
    version_changed: bool
    cache_entries_purged: int


class CacheStatsResponse(BaseModel):
    entries: int
    threshold: float
    ttl_seconds: int
    corpus_version: str | None


class CacheInvalidateResponse(BaseModel):
    entries_removed: int


class HealthResponse(BaseModel):
    status: str
    version: str
    vector_store: str
    indexed_chunks: int | None
    corpus_version: str | None
    small_model: str
    large_model: str


class ErrorBody(BaseModel):
    code: str
    message: str
    request_id: str | None = None


class ErrorResponse(BaseModel):
    error: ErrorBody
