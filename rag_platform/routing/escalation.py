"""Detect weak small-model answers that should be retried on the large model."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

from ..domain import Generation, RetrievedChunk
from ..rag.prompts import is_refusal


@dataclass(frozen=True)
class EscalationPolicy:
    min_retrieval_score: float = 0.30
    min_answer_chars: int = 20

    def check(self, gen: Generation, chunks: Sequence[RetrievedChunk]) -> str | None:
        """Return the escalation reason, or ``None`` if the answer looks fine."""
        text = gen.answer.strip()
        if not text:
            return "empty_answer"
        if is_refusal(text):
            return "refusal"
        if not gen.citations:
            return "no_citations"
        if len(text) < self.min_answer_chars:
            return "too_short"
        top = max((c.score for c in chunks), default=0.0)
        if top < self.min_retrieval_score:
            return "low_retrieval_score"
        return None
