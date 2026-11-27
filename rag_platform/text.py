"""Small text utilities shared across modules."""

from __future__ import annotations

import re
import string

_PUNCT_TABLE = str.maketrans({c: " " for c in string.punctuation})
_WORD_RE = re.compile(r"\b\w+\b")


def normalize_query(text: str) -> str:
    """Lowercase, strip punctuation and collapse whitespace.

    Used as the semantic-cache key so trivially different spellings of the
    same question ("Reset password?" vs "reset password") collapse together.
    """
    return " ".join(text.lower().translate(_PUNCT_TABLE).split())


def count_words(text: str) -> int:
    """Approximate token count used for chunk sizing (word-level)."""
    return len(_WORD_RE.findall(text))
