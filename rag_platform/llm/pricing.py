"""Token-to-cost conversion using a configurable price table.

With local Ollama models the *actual* spend is $0. Costs computed here are
API-equivalent estimates used to compare routing strategies.
"""

from __future__ import annotations

import logging
from collections.abc import Mapping

logger = logging.getLogger(__name__)


class PriceTable:
    """Prices in USD per one million tokens, keyed by LiteLLM model string."""

    def __init__(self, prices: Mapping[str, Mapping[str, float]]) -> None:
        self._prices = {k: {"input": float(v["input"]), "output": float(v["output"])} for k, v in prices.items()}
        self._warned: set[str] = set()

    def cost(self, model: str, input_tokens: int, output_tokens: int) -> float:
        price = self._prices.get(model)
        if price is None:
            if model not in self._warned:
                logger.warning("No price configured for model; cost counted as 0", extra={"model": model})
                self._warned.add(model)
            return 0.0
        return (input_tokens * price["input"] + output_tokens * price["output"]) / 1_000_000
