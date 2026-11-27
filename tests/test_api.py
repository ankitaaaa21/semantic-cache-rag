import pytest
from fastapi.testclient import TestClient

from rag_platform.api.app import create_app

from .conftest import SMALL


@pytest.fixture
def client(service):
    with TestClient(create_app(service.settings, service)) as c:
        yield c


def test_health(client):
    r = client.get("/health")
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "ok" and body["indexed_chunks"] == 3 and body["corpus_version"].startswith("c-")
    assert "X-Request-ID" in r.headers


def test_query_miss_then_hit(client):
    payload = {"query": "How many PTO days do I get?"}
    first = client.post("/v1/query", json=payload).json()
    assert first["cache_hit"] is False and first["model"] == SMALL and first["route"] == "simple"
    assert first["citations"][0]["doc_id"]
    second = client.post("/v1/query", json=payload).json()
    assert second["cache_hit"] is True and second["estimated_cost_usd"] == 0


def test_baseline_mode(client):
    r = client.post("/v1/query", json={"query": "How many PTO days do I get?", "mode": "baseline"}).json()
    assert r["mode"] == "baseline" and r["route"] is None


@pytest.mark.parametrize(
    "payload",
    [
        {},
        {"query": ""},
        {"query": "   "},
        {"query": "x" * 2001},
        {"query": "ok", "mode": "turbo"},
        {"query": "ok", "tenant_id": "bad tenant!"},
    ],
)
def test_query_validation(client, payload):
    assert client.post("/v1/query", json=payload).status_code == 422


def test_llm_failure_returns_structured_503(client, llm):
    llm.fail_models.add(SMALL)
    llm.fail_models.add("test/large")
    r = client.post("/v1/query", json={"query": "How many PTO days do I get?", "use_cache": False})
    assert r.status_code == 503
    assert r.json()["error"]["code"] == "llm_unavailable"


def test_cache_stats_invalidate_and_metrics(client):
    client.post("/v1/query", json={"query": "How many PTO days do I get?"})
    client.post("/v1/query", json={"query": "How many PTO days do I get?"})
    assert client.get("/v1/cache/stats").json()["entries"] == 1
    m = client.get("/v1/metrics/summary", params={"mode": "optimized"}).json()
    assert m["requests"] == 2 and m["cache_hit_rate"] == 0.5
    assert client.post("/v1/cache/invalidate").json() == {"entries_removed": 1}
    assert client.get("/v1/cache/stats").json()["entries"] == 0
    assert client.get("/v1/metrics/summary", params={"mode": "bogus"}).status_code == 422


def test_ingest_endpoint(client):
    r = client.post("/v1/ingest", json={"reset": True})
    assert r.status_code == 200 and r.json()["documents"] == 3


def test_api_key_enforced(service):
    from pydantic import SecretStr

    service.settings.api_key = SecretStr("s3cret")
    with TestClient(create_app(service.settings, service)) as c:
        assert c.post("/v1/query", json={"query": "PTO?"}).status_code == 401
        assert c.post("/v1/query", json={"query": "PTO?"}, headers={"X-API-Key": "wrong"}).status_code == 401
        r = c.post("/v1/query", json={"query": "PTO?"}, headers={"X-API-Key": "s3cret"})
        assert r.status_code == 200
        assert c.post("/v1/ingest", json={}).json()["error"]["code"] == "unauthorized"
        assert c.get("/health").status_code == 200  # health stays public


def test_not_ingested_returns_409(settings, embedder, llm):
    from qdrant_client import QdrantClient

    from rag_platform.container import build_service

    svc = build_service(settings, embedder=embedder, llm=llm, qdrant_client=QdrantClient(":memory:"))
    with TestClient(create_app(settings, svc)) as c:
        r = c.post("/v1/query", json={"query": "PTO?"})
        assert r.status_code == 409 and r.json()["error"]["code"] == "corpus_not_ingested"
        assert c.get("/health").json()["status"] == "not_ingested"


def test_auto_ingest_on_startup(settings, embedder, llm):
    from qdrant_client import QdrantClient

    from rag_platform.container import build_service

    settings.auto_ingest = True
    svc = build_service(settings, embedder=embedder, llm=llm, qdrant_client=QdrantClient(":memory:"))
    with TestClient(create_app(settings, svc)) as c:
        assert c.get("/health").json()["status"] == "ok"
