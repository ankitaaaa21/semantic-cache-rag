"""Deterministic test doubles. They exist only for automated tests and are
never used to produce reported performance metrics."""

from __future__ import annotations

import hashlib
import re
from collections.abc import Callable, Sequence

import numpy as np

from rag_platform.domain import LLMResponse
from rag_platform.embeddings import l2_normalize
from rag_platform.exceptions import LLMUnavailableError


class HashingEmbedder:
    """Bag-of-words hashing embedder: same words → same vector."""

    def __init__(self, dimension: int = 256) -> None:
        self._dim = dimension
        self.calls = 0

    @property
    def model_name(self) -> str:
        return f"test-hashing-{self._dim}"

    @property
    def dimension(self) -> int:
        return self._dim

    def embed(self, texts: Sequence[str]) -> np.ndarray:
        self.calls += 1
        out = np.zeros((len(texts), self._dim), dtype=np.float32)
        for i, t in enumerate(texts):
            for tok in re.findall(r"[a-z0-9]+", t.lower()):
                h = int(hashlib.md5(tok.encode()).hexdigest(), 16)
                out[i, h % self._dim] += 1.0
            if not out[i].any():
                out[i, 0] = 1.0
        return l2_normalize(out)


class FixedVectorEmbedder:
    """Returns pre-registered vectors, letting tests control cosine similarity exactly."""

    def __init__(self, vectors: dict[str, np.ndarray], fallback: HashingEmbedder | None = None) -> None:
        self.vectors = {k: v / np.linalg.norm(v) for k, v in vectors.items()}
        self.fallback = fallback or HashingEmbedder(len(next(iter(vectors.values()))))

    @property
    def model_name(self) -> str:
        return "test-fixed"

    @property
    def dimension(self) -> int:
        return self.fallback.dimension

    def embed(self, texts: Sequence[str]) -> np.ndarray:
        rows = [self.vectors[t] if t in self.vectors else self.fallback.embed([t])[0] for t in texts]
        return np.asarray(rows, dtype=np.float32)


class ScriptedLLM:
    """Returns responses produced by a per-model function; records every call."""

    def __init__(self, responder: Callable[[str, list[dict[str, str]]], str] | None = None) -> None:
        self.responder = responder or (lambda model, messages: "Answer from context [1].")
        self.calls: list[tuple[str, list[dict[str, str]]]] = []
        self.fail_models: set[str] = set()

    def complete(self, model, messages, *, max_tokens=None, temperature=None) -> LLMResponse:  # noqa: ANN001
        self.calls.append((model, messages))
        if model in self.fail_models:
            raise LLMUnavailableError(f"{model} is down")
        text = self.responder(model, messages)
        prompt_chars = sum(len(m["content"]) for m in messages)
        return LLMResponse(
            text=text, model=model, input_tokens=prompt_chars // 4, output_tokens=max(1, len(text) // 4), latency_ms=1.0
        )

    def models_called(self) -> list[str]:
        return [m for m, _ in self.calls]
