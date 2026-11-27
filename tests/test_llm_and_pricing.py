from types import SimpleNamespace

import pytest

from rag_platform.exceptions import LLMUnavailableError
from rag_platform.llm.client import LiteLLMClient
from rag_platform.llm.pricing import PriceTable


def test_price_table_cost_and_unknown_model():
    prices = PriceTable({"m": {"input": 1.0, "output": 2.0}})
    assert prices.cost("m", 1_000_000, 500_000) == pytest.approx(2.0)
    assert prices.cost("unknown", 100, 100) == 0.0


def _resp(text="hi", prompt=12, completion=3):
    return SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content=text))],
        usage=SimpleNamespace(prompt_tokens=prompt, completion_tokens=completion),
    )


def _client(retries=2):
    return LiteLLMClient(
        ollama_api_base="http://ollama:11434",
        timeout_s=5,
        max_retries=retries,
        default_max_tokens=50,
        default_temperature=0.0,
        backoff_s=0.0,
    )


def test_ollama_models_get_api_base_and_usage_is_parsed(monkeypatch):
    seen = {}

    def fake_completion(**kw):
        seen.update(kw)
        return _resp()

    monkeypatch.setattr("litellm.completion", fake_completion)
    r = _client().complete("ollama_chat/qwen2.5:1.5b", [{"role": "user", "content": "x"}])
    assert seen["api_base"] == "http://ollama:11434" and seen["max_tokens"] == 50
    assert (r.text, r.input_tokens, r.output_tokens) == ("hi", 12, 3)


def test_transient_errors_are_retried_on_same_model(monkeypatch):
    calls = []

    def flaky(**kw):
        calls.append(kw["model"])
        if len(calls) < 3:
            raise RuntimeError("503 Service Unavailable")
        return _resp()

    monkeypatch.setattr("litellm.completion", flaky)
    assert _client(retries=2).complete("m", [{"role": "user", "content": "x"}]).text == "hi"
    assert calls == ["m", "m", "m"]  # never silently switched to another model


def test_non_transient_error_fails_fast(monkeypatch):
    calls = []

    def bad(**kw):
        calls.append(1)
        raise ValueError("model not found")

    monkeypatch.setattr("litellm.completion", bad)
    with pytest.raises(LLMUnavailableError):
        _client(retries=3).complete("m", [{"role": "user", "content": "x"}])
    assert len(calls) == 1


def test_missing_usage_is_estimated(monkeypatch):
    monkeypatch.setattr("litellm.completion", lambda **kw: _resp("abcdefgh", 0, 0))
    r = _client().complete("m", [{"role": "user", "content": "x" * 40}])
    assert r.input_tokens == 10 and r.output_tokens == 2
