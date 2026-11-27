import pytest
from pydantic import ValidationError

from rag_platform.config import Settings


def test_blank_api_key_disables_auth(monkeypatch):
    monkeypatch.setenv("API_KEY", "")
    monkeypatch.setenv("QDRANT_API_KEY", "  ")
    s = Settings(_env_file=None)
    assert s.api_key is None and s.qdrant_api_key is None


def test_api_key_is_secret(monkeypatch):
    monkeypatch.setenv("API_KEY", "s3cret")
    s = Settings(_env_file=None)
    assert s.api_key.get_secret_value() == "s3cret" and "s3cret" not in repr(s)


def test_invalid_values_rejected(monkeypatch):
    monkeypatch.setenv("CACHE_SIMILARITY_THRESHOLD", "1.5")
    with pytest.raises(ValidationError):
        Settings(_env_file=None)
    monkeypatch.delenv("CACHE_SIMILARITY_THRESHOLD")
    with pytest.raises(ValidationError):
        Settings(_env_file=None, chunk_size_tokens=100, chunk_overlap_tokens=100)


def test_model_prices_override(monkeypatch):
    monkeypatch.setenv("MODEL_PRICES_JSON", '{"x/y": {"input": 1, "output": 2}}')
    assert Settings(_env_file=None).model_prices["x/y"] == {"input": 1, "output": 2}
