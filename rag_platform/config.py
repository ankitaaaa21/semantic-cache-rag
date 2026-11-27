"""Centralised, environment-driven configuration.

Every tunable (model names, thresholds, paths, secrets) is read from
environment variables or a ``.env`` file. Nothing in the code base should
hard-code these values.
"""

from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import Field, SecretStr, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

RouterMode = Literal["rules", "llm", "always_small", "always_large"]

# Reference prices in USD per 1M tokens. Local Ollama inference costs $0;
# these numbers translate token usage into an *estimated* API-equivalent
# cost so that routing and caching savings can be quantified. Override with
# MODEL_PRICES_JSON to match whichever hosted price list you want to compare
# against.
DEFAULT_MODEL_PRICES: dict[str, dict[str, float]] = {
    "ollama_chat/qwen2.5:1.5b": {"input": 0.05, "output": 0.10},
    "ollama_chat/qwen2.5:3b": {"input": 0.15, "output": 0.30},
}


class Settings(BaseSettings):
    """Application settings. Field names map to upper-case env variables."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # ---- application ----
    log_level: str = "INFO"
    log_json: bool = False
    api_key: SecretStr | None = Field(
        default=None,
        description="If set, mutating and query endpoints require the X-API-Key header.",
    )

    # ---- LLMs (LiteLLM model strings) ----
    llm_small_model: str = "ollama_chat/qwen2.5:1.5b"
    llm_large_model: str = "ollama_chat/qwen2.5:3b"
    llm_judge_model: str = "ollama_chat/qwen2.5:3b"
    ollama_api_base: str = "http://localhost:11434"
    llm_temperature: float = 0.0
    llm_max_tokens: int = Field(default=400, ge=16, le=4096)
    llm_timeout_s: float = Field(default=120.0, gt=0)
    llm_max_retries: int = Field(default=2, ge=0, le=10)
    model_prices_json: str = ""

    # ---- embeddings ----
    embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2"
    embedding_device: str = "cpu"

    # ---- Qdrant ----
    qdrant_url: str = Field(
        default="",
        description="Qdrant server URL. Empty = embedded on-disk mode at QDRANT_PATH.",
    )
    qdrant_api_key: SecretStr | None = None
    qdrant_path: Path = Path("./local_data/qdrant")
    qdrant_chunks_collection: str = "rag_chunks"
    qdrant_cache_collection: str = "rag_semantic_cache"

    # ---- ingestion / retrieval ----
    corpus_dir: Path = Path("./data/corpus")
    chunk_size_tokens: int = Field(default=500, ge=50, le=4000)
    chunk_overlap_tokens: int = Field(default=50, ge=0, le=1000)
    retrieval_top_k: int = Field(default=5, ge=1, le=50)

    # ---- semantic cache ----
    cache_enabled: bool = True
    cache_similarity_threshold: float = Field(default=0.96, ge=0.0, le=1.0)
    cache_ttl_seconds: int = Field(default=7 * 24 * 3600, ge=1)

    # ---- routing / escalation ----
    router_mode: RouterMode = "rules"
    router_complexity_threshold: float = 1.0
    escalation_enabled: bool = True
    escalation_min_retrieval_score: float = Field(default=0.30, ge=0.0, le=1.0)
    escalation_min_answer_chars: int = Field(default=20, ge=0)

    # ---- storage ----
    database_path: Path = Path("./local_data/app.db")

    # ---- evaluation ----
    eval_set_path: Path = Path("./data/eval/eval_set.json")
    router_labels_path: Path = Path("./data/eval/router_labels.json")
    cache_pairs_path: Path = Path("./data/eval/cache_pairs.json")
    reports_dir: Path = Path("./reports")

    # ---- startup ----
    auto_ingest: bool = Field(default=False, description="Ingest CORPUS_DIR on API startup if nothing is indexed.")

    @field_validator("api_key", "qdrant_api_key", mode="before")
    @classmethod
    def _blank_secret_is_none(cls, v: object) -> object:
        # `API_KEY=` in .env means "not set", not "require an empty key".
        if v is None or (isinstance(v, str) and not v.strip()):
            return None
        return v

    @field_validator("chunk_overlap_tokens")
    @classmethod
    def _overlap_smaller_than_chunk(cls, v: int, info) -> int:  # type: ignore[no-untyped-def]
        size = info.data.get("chunk_size_tokens", 500)
        if v >= size:
            raise ValueError("CHUNK_OVERLAP_TOKENS must be smaller than CHUNK_SIZE_TOKENS")
        return v

    @property
    def model_prices(self) -> dict[str, dict[str, float]]:
        """Price table (USD per 1M tokens), defaults merged with overrides."""
        prices = dict(DEFAULT_MODEL_PRICES)
        if self.model_prices_json.strip():
            try:
                overrides = json.loads(self.model_prices_json)
            except json.JSONDecodeError as exc:
                raise ValueError(f"MODEL_PRICES_JSON is not valid JSON: {exc}") from exc
            prices.update(overrides)
        return prices

    def ensure_dirs(self) -> None:
        """Create local directories used for state."""
        self.database_path.parent.mkdir(parents=True, exist_ok=True)
        if not self.qdrant_url:
            self.qdrant_path.mkdir(parents=True, exist_ok=True)


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return the process-wide settings instance."""
    return Settings()
