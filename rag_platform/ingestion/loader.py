"""Load Markdown/text documents from a directory with stable identifiers."""

from __future__ import annotations

import hashlib
import logging
import re
from pathlib import Path

from ..domain import Document

logger = logging.getLogger(__name__)

SUPPORTED_SUFFIXES = (".md", ".txt")
_TITLE_RE = re.compile(r"^#\s+(.+)$", re.MULTILINE)


def _doc_id_for(path: Path, root: Path) -> str:
    """Stable id derived from the relative path, e.g. ``handbook/time-off``."""
    rel = path.relative_to(root).with_suffix("")
    return rel.as_posix().lower()


def load_documents(corpus_dir: Path) -> list[Document]:
    """Load every supported file under ``corpus_dir`` (recursively, sorted)."""
    root = Path(corpus_dir)
    if not root.is_dir():
        raise FileNotFoundError(f"Corpus directory not found: {root.resolve()}")
    docs: list[Document] = []
    for path in sorted(p for p in root.rglob("*") if p.suffix.lower() in SUPPORTED_SUFFIXES):
        text = path.read_text(encoding="utf-8").strip()
        if not text:
            logger.warning("Skipping empty document", extra={"path": str(path)})
            continue
        match = _TITLE_RE.search(text)
        title = match.group(1).strip() if match else path.stem.replace("-", " ").title()
        docs.append(
            Document(
                doc_id=_doc_id_for(path, root),
                title=title,
                text=text,
                source=path.relative_to(root).as_posix(),
                content_hash=hashlib.sha256(text.encode("utf-8")).hexdigest(),
            )
        )
    return docs
