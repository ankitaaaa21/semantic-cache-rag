"""Decide whether a query can be answered by the small model.

The rule-based router scores interpretable features of the query and of the
retrieval results. Its accuracy is measured against hand-labelled queries in
``data/eval/router_labels.json`` (see ``rag_platform.evaluation.router_eval``).
An optional LLM classifier is provided for comparison.
"""

from __future__ import annotations

import json
import logging
import re
from collections.abc import Sequence
from dataclasses import dataclass, field

from ..domain import RetrievedChunk, Route
from ..llm.client import LLMClient
from ..text import count_words

logger = logging.getLogger(__name__)

REASONING_PATTERNS: tuple[str, ...] = (
    r"\bcompar\w*",
    r"\bdifferen\w*",
    r"\bdiffer\b",
    r"\bversus\b",
    r"\bvs\.?\b",
    r"\bwhy\b",
    r"\bexplain\w*",
    r"\bpros and cons\b",
    r"\btrade-?offs?\b",
    r"\bimplications?\b",
    r"\bimpact\b",
    r"\banaly[sz]\w*",
    r"\bevaluate\b",
    r"\bsummari[sz]e\b",
    r"\boverview\b",
    r"\brelationship\b",
    r"\bwhat (would|happens|should)\b",
    r"\bshould (i|we)\b",
    r"\bwhich is better\b",
    r"\bhow does .+ (affect|interact|relate)\b",
    r"\bwalk me through\b",
    r"\bend[- ]to[- ]end\b",
    r"\bboth\b",
    r"\bscenario\b",
    r"\bif (i|we|a|an|my|our)\b",
)
_REASONING_RES = [re.compile(p) for p in REASONING_PATTERNS]
_MULTI_PART_RE = re.compile(r"\band (how|what|when|who|which|why|where|is|are|can|do|does)\b")
_ENTITY_RE = re.compile(r"(?<!^)(?<![.?!]\s)\b(?:[A-Z][A-Za-z0-9]+|[A-Z]{2,}\d*|\d+(?:\.\d+)?)\b")


@dataclass(frozen=True)
class RouteFeatures:
    words: int
    reasoning_hits: int
    multi_part: bool
    question_marks: int
    entities: int
    near_top_docs: int


@dataclass(frozen=True)
class RouteDecision:
    route: Route
    score: float
    method: str
    reasons: list[str] = field(default_factory=list)


def extract_features(query: str, chunks: Sequence[RetrievedChunk] | None = None) -> RouteFeatures:
    q = query.strip()
    lowered = q.lower()
    top = max((c.score for c in chunks), default=None) if chunks else None
    near_top_docs = 0
    if chunks and top is not None:
        near_top_docs = len({c.chunk.doc_id for c in chunks if c.score >= top - 0.05})
    return RouteFeatures(
        words=count_words(q),
        reasoning_hits=sum(1 for r in _REASONING_RES if r.search(lowered)),
        multi_part=bool(_MULTI_PART_RE.search(lowered)),
        question_marks=q.count("?"),
        entities=len(_ENTITY_RE.findall(q)),
        near_top_docs=near_top_docs,
    )


class RuleBasedRouter:
    """Interpretable weighted-feature router. Score >= threshold → COMPLEX."""

    def __init__(self, threshold: float = 1.0) -> None:
        self.threshold = threshold

    def score(self, f: RouteFeatures) -> tuple[float, list[str]]:
        score, reasons = 0.0, []
        if f.reasoning_hits:
            score += min(f.reasoning_hits, 2) * 1.0
            reasons.append(f"reasoning_markers={f.reasoning_hits}")
        if f.multi_part or f.question_marks > 1:
            score += 0.8
            reasons.append("multi_part")
        if f.words >= 25:
            score += 1.0
            reasons.append(f"long({f.words}w)")
        elif f.words >= 16:
            score += 0.5
            reasons.append(f"medium({f.words}w)")
        elif f.words <= 7:
            score -= 0.5
            reasons.append(f"short({f.words}w)")
        if f.entities >= 3:
            score += 0.3
            reasons.append(f"entities={f.entities}")
        if f.near_top_docs >= 3:
            score += 0.5
            reasons.append(f"evidence_spread={f.near_top_docs}docs")
        return score, reasons

    def decide(self, query: str, chunks: Sequence[RetrievedChunk] | None = None) -> RouteDecision:
        feats = extract_features(query, chunks)
        score, reasons = self.score(feats)
        route = Route.COMPLEX if score >= self.threshold else Route.SIMPLE
        return RouteDecision(route=route, score=round(score, 3), method="rules", reasons=reasons)


_LLM_ROUTER_PROMPT = (
    "Classify the user question for a document Q&A system.\n"
    'Answer "simple" if it asks for one fact, number, name, date, definition or a single short procedure.\n'
    'Answer "complex" if it needs comparison, explanation of reasons, combining several facts or documents, '
    "multi-step reasoning, or applying a policy to a scenario.\n"
    'Respond with JSON only: {"route": "simple"} or {"route": "complex"}.\n\n'
    "Question: "
)


class LLMRouteClassifier:
    """Small-model classifier. Falls back to the rule-based router on bad output."""

    def __init__(self, llm: LLMClient, model: str, fallback: RuleBasedRouter) -> None:
        self.llm = llm
        self.model = model
        self.fallback = fallback

    def decide(self, query: str, chunks: Sequence[RetrievedChunk] | None = None) -> RouteDecision:
        try:
            resp = self.llm.complete(
                self.model,
                [{"role": "user", "content": _LLM_ROUTER_PROMPT + query}],
                max_tokens=16,
                temperature=0.0,
            )
            match = re.search(r"\b(simple|complex)\b", resp.text.lower())
            if match is None:
                data = json.loads(resp.text)
                label = str(data.get("route", "")).lower()
            else:
                label = match.group(1)
            if label not in ("simple", "complex"):
                raise ValueError(f"unexpected label {label!r}")
            return RouteDecision(route=Route(label), score=1.0 if label == "complex" else 0.0, method="llm")
        except Exception as exc:
            logger.warning("LLM router failed; using rules", extra={"error": str(exc)[:200]})
            decision = self.fallback.decide(query, chunks)
            return RouteDecision(decision.route, decision.score, "llm_fallback_rules", decision.reasons)
