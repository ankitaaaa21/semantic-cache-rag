"""Prompt templates and citation parsing."""

from __future__ import annotations

import re
from collections.abc import Sequence

from ..domain import Citation, RetrievedChunk

REFUSAL = "I don't know based on the provided documents."

SYSTEM_PROMPT = (
    "You are a precise assistant answering questions about Acme Corp's internal documents. "
    "Use ONLY the numbered context passages. Cite every fact with the passage number in square "
    "brackets, e.g. [1] or [2][3]. Be concise (at most 4 sentences or a short list). "
    f'If the context does not contain the answer, reply exactly: "{REFUSAL}"'
)

# Accepts [1], [1, 2], [1][2], [Passage 1] and [source 2]: small models vary the format.
_CITATION_RE = re.compile(r"\[(?:passage|source|context|doc)?\s*(\d{1,2}(?:\s*,\s*\d{1,2})*)\]", re.IGNORECASE)
_WORD_RE = re.compile(r"[a-z0-9]+")
_STOPWORDS = frozenset(
    [
        "a",
        "an",
        "the",
        "and",
        "or",
        "of",
        "to",
        "in",
        "on",
        "for",
        "with",
        "at",
        "by",
        "from",
        "is",
        "are",
        "was",
        "were",
        "be",
        "been",
        "it",
        "this",
        "that",
        "as",
        "per",
        "can",
        "you",
        "your",
        "we",
        "our",
        "they",
        "their",
        "has",
        "have",
        "had",
        "do",
        "does",
        "not",
        "no",
        "if",
        "then",
        "than",
        "must",
        "should",
        "will",
        "may",
    ]
)


def build_context(chunks: Sequence[RetrievedChunk], max_chars_per_chunk: int = 2500) -> str:
    parts = []
    for i, rc in enumerate(chunks, start=1):
        text = rc.chunk.text[:max_chars_per_chunk]
        parts.append(f"[{i}] (source: {rc.chunk.title})\n{text}")
    return "\n\n".join(parts)


def build_messages(query: str, chunks: Sequence[RetrievedChunk]) -> list[dict[str, str]]:
    context = build_context(chunks) if chunks else "(no passages retrieved)"
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": f"Context passages:\n{context}\n\nQuestion: {query}\nAnswer:"},
    ]


def parse_citations(answer: str, chunks: Sequence[RetrievedChunk]) -> list[Citation]:
    """Map ``[n]`` markers in the answer to the n-th retrieved chunk (deduplicated)."""
    seen: set[int] = set()
    out: list[Citation] = []
    for m in _CITATION_RE.finditer(answer):
        for part in m.group(1).split(","):
            ref = int(part)
            if ref in seen or not 1 <= ref <= len(chunks):
                continue
            seen.add(ref)
            c = chunks[ref - 1].chunk
            out.append(Citation(ref=ref, chunk_id=c.chunk_id, doc_id=c.doc_id, title=c.title))
    return out


def _content_words(text: str) -> set[str]:
    return {w for w in _WORD_RE.findall(text.lower()) if w not in _STOPWORDS and (len(w) > 2 or w.isdigit())}


def infer_citations(answer: str, chunks: Sequence[RetrievedChunk], min_overlap: float = 0.6) -> list[Citation]:
    """Fallback when the model omitted markers: cite the passage the answer is grounded in.

    The answer counts as grounded if at least ``min_overlap`` of its content words (numbers included)
    appear in a single retrieved passage. Answers that don't match any passage get no citation,
    so they still trigger escalation and are never cached.
    """
    words = _content_words(answer)
    if len(words) < 3 or is_refusal(answer):
        return []
    best_ref, best = 0, 0.0
    for i, rc in enumerate(chunks, start=1):
        overlap = len(words & _content_words(rc.chunk.text)) / len(words)
        if overlap > best:
            best_ref, best = i, overlap
    if best < min_overlap:
        return []
    c = chunks[best_ref - 1].chunk
    return [Citation(ref=best_ref, chunk_id=c.chunk_id, doc_id=c.doc_id, title=c.title, inferred=True)]


_REFUSAL_PATTERNS = (
    "i don't know",
    "i do not know",
    "i don’t know",
    "cannot answer",
    "can't answer",
    "not enough information",
    "does not contain",
    "doesn't contain",
    "no information",
    "not mentioned in the",
    "not provided in the",
)


def is_refusal(answer: str) -> bool:
    lowered = answer.strip().lower()
    return any(p in lowered for p in _REFUSAL_PATTERNS)
