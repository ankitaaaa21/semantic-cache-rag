"""LiteLLM-based chat client with bounded retries on transient failures.

Unlike the previous implementation, a failing model is never silently
swapped for another one: routing decisions and cost accounting must reflect
the model that was actually used.
"""

from __future__ import annotations

import logging
import time
from typing import Protocol

from ..domain import LLMResponse
from ..exceptions import LLMUnavailableError

logger = logging.getLogger(__name__)

_TRANSIENT_MARKERS = (
    "timeout",
    "timed out",
    "rate limit",
    "429",
    "502",
    "503",
    "504",
    "connection reset",
    "temporarily",
    "overloaded",
)


class LLMClient(Protocol):
    def complete(
        self,
        model: str,
        messages: list[dict[str, str]],
        *,
        max_tokens: int | None = None,
        temperature: float | None = None,
    ) -> LLMResponse: ...


def _is_transient(exc: Exception) -> bool:
    msg = str(exc).lower()
    return any(m in msg for m in _TRANSIENT_MARKERS)


def _estimate_tokens(text: str) -> int:
    return max(1, len(text) // 4)


class LiteLLMClient:
    """Calls any LiteLLM-supported model; Ollama models get the local api_base."""

    def __init__(
        self,
        *,
        ollama_api_base: str,
        timeout_s: float,
        max_retries: int,
        default_max_tokens: int,
        default_temperature: float,
        backoff_s: float = 1.0,
    ) -> None:
        self.ollama_api_base = ollama_api_base
        self.timeout_s = timeout_s
        self.max_retries = max_retries
        self.default_max_tokens = default_max_tokens
        self.default_temperature = default_temperature
        self.backoff_s = backoff_s

    def complete(
        self,
        model: str,
        messages: list[dict[str, str]],
        *,
        max_tokens: int | None = None,
        temperature: float | None = None,
    ) -> LLMResponse:
        import litellm

        kwargs: dict = {
            "model": model,
            "messages": messages,
            "max_tokens": max_tokens or self.default_max_tokens,
            "temperature": self.default_temperature if temperature is None else temperature,
            "timeout": self.timeout_s,
        }
        if model.startswith(("ollama/", "ollama_chat/")):
            kwargs["api_base"] = self.ollama_api_base

        attempts = self.max_retries + 1
        last_exc: Exception | None = None
        for attempt in range(1, attempts + 1):
            t0 = time.perf_counter()
            try:
                resp = litellm.completion(**kwargs)
            except Exception as exc:  # LiteLLM raises many provider-specific types
                last_exc = exc
                if attempt < attempts and _is_transient(exc):
                    delay = self.backoff_s * (2 ** (attempt - 1))
                    logger.warning(
                        "Transient LLM error, retrying",
                        extra={"model": model, "attempt": attempt, "delay_s": delay, "error": str(exc)[:200]},
                    )
                    time.sleep(delay)
                    continue
                break
            latency_ms = (time.perf_counter() - t0) * 1000
            text = (resp.choices[0].message.content or "").strip() if resp.choices else ""
            usage = getattr(resp, "usage", None)
            in_tok = int(getattr(usage, "prompt_tokens", 0) or 0)
            out_tok = int(getattr(usage, "completion_tokens", 0) or 0)
            # Some providers omit usage; fall back to a ~4 chars/token estimate.
            if in_tok == 0:
                in_tok = sum(_estimate_tokens(m["content"]) for m in messages)
            if out_tok == 0 and text:
                out_tok = _estimate_tokens(text)
            return LLMResponse(
                text=text,
                model=model,
                input_tokens=in_tok,
                output_tokens=out_tok,
                latency_ms=latency_ms,
            )
        raise LLMUnavailableError(f"Model '{model}' failed after {attempts} attempt(s): {last_exc}") from last_exc
