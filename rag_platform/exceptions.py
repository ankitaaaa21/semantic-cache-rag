"""Domain exceptions mapped to HTTP errors by the API layer."""

from __future__ import annotations


class RAGError(Exception):
    """Base class for application errors."""

    code = "internal_error"
    status_code = 500


class LLMUnavailableError(RAGError):
    """The language model backend could not produce a response."""

    code = "llm_unavailable"
    status_code = 503


class VectorStoreError(RAGError):
    """The vector database is unreachable or misconfigured."""

    code = "vector_store_unavailable"
    status_code = 503


class CorpusNotIngestedError(RAGError):
    """A query was issued before any documents were ingested."""

    code = "corpus_not_ingested"
    status_code = 409


class ConfigurationError(RAGError):
    """Settings are inconsistent (e.g. embedding dimension mismatch)."""

    code = "configuration_error"
    status_code = 500
