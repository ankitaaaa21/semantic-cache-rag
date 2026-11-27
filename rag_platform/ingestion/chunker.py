"""Paragraph-aware chunker with word-level size limits and overlap."""

from __future__ import annotations

import re
import uuid

from ..domain import Chunk, Document
from ..text import count_words

_PARA_SPLIT = re.compile(r"\n\s*\n")
_SENT_SPLIT = re.compile(r"(?<=[.!?])\s+")
CHUNK_NAMESPACE = uuid.UUID("6f1c3e1a-0d3b-4b8e-9a51-7f6f0b8c2e11")


def chunk_id_for(doc_id: str, index: int) -> str:
    """Deterministic UUID so re-ingesting the same document is idempotent."""
    return str(uuid.uuid5(CHUNK_NAMESPACE, f"{doc_id}#{index}"))


def _units(text: str, max_tokens: int) -> list[str]:
    """Split into paragraphs; split paragraphs that are too long into sentences."""
    units: list[str] = []
    for para in (p.strip() for p in _PARA_SPLIT.split(text)):
        if not para:
            continue
        if count_words(para) <= max_tokens:
            units.append(para)
            continue
        for sent in _SENT_SPLIT.split(para):
            sent = sent.strip()
            if not sent:
                continue
            words = sent.split()
            # Hard-wrap pathological sentences longer than the chunk size.
            for start in range(0, len(words), max_tokens):
                units.append(" ".join(words[start : start + max_tokens]))
    return units


def chunk_document(doc: Document, chunk_size: int = 500, overlap: int = 50) -> list[Chunk]:
    """Greedily pack paragraphs into chunks of at most ``chunk_size`` words.

    The last ``overlap`` words of each chunk are repeated at the start of the
    next one so facts that straddle a boundary remain retrievable.
    """
    if overlap >= chunk_size:
        raise ValueError("overlap must be smaller than chunk_size")
    units = _units(doc.text, chunk_size - overlap if overlap else chunk_size)
    chunks: list[Chunk] = []
    current: list[str] = []
    current_len = 0

    def emit() -> None:
        text = "\n\n".join(current).strip()
        if text:
            idx = len(chunks)
            chunks.append(
                Chunk(
                    chunk_id=chunk_id_for(doc.doc_id, idx),
                    doc_id=doc.doc_id,
                    index=idx,
                    text=text,
                    title=doc.title,
                    source=doc.source,
                )
            )

    for unit in units:
        n = count_words(unit)
        if current and current_len + n > chunk_size:
            emit()
            tail = " ".join(" ".join(current).split()[-overlap:]) if overlap else ""
            current = [tail] if tail else []
            current_len = count_words(tail)
        current.append(unit)
        current_len += n
    if current and (not chunks or current_len > (overlap if overlap else 0)):
        emit()
    return chunks
