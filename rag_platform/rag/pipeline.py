"""Retriever and generator used by both baseline and optimized flows."""

from __future__ import annotations

import time

import numpy as np

from ..domain import Generation, RetrievedChunk
from ..embeddings import Embedder
from ..llm.client import LLMClient
from ..llm.pricing import PriceTable
from ..vector_store import ChunkStore
from .prompts import build_messages, infer_citations, parse_citations


class Retriever:
    def __init__(self, embedder: Embedder, store: ChunkStore, top_k: int) -> None:
        self.embedder = embedder
        self.store = store
        self.top_k = top_k

    def embed_query(self, query: str) -> np.ndarray:
        return self.embedder.embed([query])[0]

    def retrieve(self, query: str, *, vector: np.ndarray | None = None) -> list[RetrievedChunk]:
        vec = vector if vector is not None else self.embed_query(query)
        return self.store.search(vec, self.top_k)


class Generator:
    def __init__(self, llm: LLMClient, prices: PriceTable, max_tokens: int, temperature: float) -> None:
        self.llm = llm
        self.prices = prices
        self.max_tokens = max_tokens
        self.temperature = temperature

    def generate(self, query: str, chunks: list[RetrievedChunk], model: str) -> Generation:
        t0 = time.perf_counter()
        resp = self.llm.complete(
            model, build_messages(query, chunks), max_tokens=self.max_tokens, temperature=self.temperature
        )
        return Generation(
            answer=resp.text,
            citations=parse_citations(resp.text, chunks) or infer_citations(resp.text, chunks),
            model=model,
            input_tokens=resp.input_tokens,
            output_tokens=resp.output_tokens,
            cost_usd=self.prices.cost(model, resp.input_tokens, resp.output_tokens),
            latency_ms=(time.perf_counter() - t0) * 1000,
        )
