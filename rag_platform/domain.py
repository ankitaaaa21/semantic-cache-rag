"""Core domain models shared by the pipeline, API, evaluation and dashboard."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any


class Route(str, Enum):
    """Which model tier the router selected."""

    SIMPLE = "simple"
    COMPLEX = "complex"


class Mode(str, Enum):
    """Pipeline variant.

    ``baseline`` is the always-large-model RAG pipeline with no caching.
    ``optimized`` adds the semantic cache, cost-aware routing and escalation.
    """

    BASELINE = "baseline"
    OPTIMIZED = "optimized"


@dataclass(frozen=True)
class Document:
    doc_id: str
    title: str
    text: str
    source: str
    content_hash: str


@dataclass(frozen=True)
class Chunk:
    chunk_id: str
    doc_id: str
    index: int
    text: str
    title: str
    source: str


@dataclass(frozen=True)
class RetrievedChunk:
    chunk: Chunk
    score: float


@dataclass(frozen=True)
class Citation:
    """A source the answer referenced, by its 1-based context position."""

    ref: int
    chunk_id: str
    doc_id: str
    title: str
    inferred: bool = False  # True when matched by text overlap instead of an explicit [n] marker

    def to_dict(self) -> dict[str, Any]:
        return {
            "ref": self.ref,
            "chunk_id": self.chunk_id,
            "doc_id": self.doc_id,
            "title": self.title,
            "inferred": self.inferred,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Citation:
        return cls(
            ref=int(data["ref"]),
            chunk_id=str(data["chunk_id"]),
            doc_id=str(data["doc_id"]),
            title=str(data.get("title", "")),
            inferred=bool(data.get("inferred", False)),
        )


@dataclass
class LLMResponse:
    text: str
    model: str
    input_tokens: int
    output_tokens: int
    latency_ms: float


@dataclass
class Generation:
    """One LLM generation over a retrieval context."""

    answer: str
    citations: list[Citation]
    model: str
    input_tokens: int
    output_tokens: int
    cost_usd: float
    latency_ms: float


@dataclass
class QueryResult:
    """Full trace of one request through the service."""

    request_id: str
    query: str
    mode: Mode
    answer: str
    citations: list[Citation]
    cache_hit: bool
    cache_similarity: float | None
    route: Route | None
    route_score: float | None
    initial_model: str | None
    final_model: str | None
    escalated: bool
    escalation_reason: str | None
    input_tokens: int
    output_tokens: int
    cost_usd: float
    counterfactual_cost_usd: float
    latency_ms: float
    retrieval_top_score: float | None
    retrieved_doc_ids: list[str]
    corpus_version: str
    timings_ms: dict[str, float] = field(default_factory=dict)
