import numpy as np
import pytest
from qdrant_client import QdrantClient

from rag_platform.caching.semantic_cache import CacheEntry, SemanticCache, is_cacheable
from rag_platform.domain import Citation

from .conftest import Clock

CIT = [Citation(1, "c1", "doc", "Doc")]


def unit(angle_deg: float) -> np.ndarray:
    """2-D unit vector; cosine between unit(0) and unit(a) is cos(a)."""
    a = np.deg2rad(angle_deg)
    return np.array([np.cos(a), np.sin(a)], dtype=np.float32)


def angle_for(sim: float) -> float:
    return float(np.rad2deg(np.arccos(sim)))


def entry(clock: Clock, *, answer="Twenty days [1].", citations=CIT, tenant="public", version="v1") -> CacheEntry:
    return CacheEntry(
        query="q",
        normalized_query="q",
        answer=answer,
        citations=citations,
        model="m",
        input_tokens=10,
        output_tokens=5,
        cost_usd=0.01,
        counterfactual_cost_usd=0.02,
        retrieval_top_score=0.8,
        retrieved_doc_ids=["doc"],
        corpus_version=version,
        tenant_id=tenant,
        created_at=clock(),
    )


@pytest.fixture
def cache(clock: Clock) -> SemanticCache:
    return SemanticCache(QdrantClient(":memory:"), "cache", 2, threshold=0.90, ttl_seconds=3600, clock=clock)


def test_exact_query_hits(cache, clock):
    assert cache.store(unit(0), entry(clock)) is not None
    res = cache.lookup(unit(0), tenant_id="public", corpus_version="v1")
    assert res.hit and res.entry.answer == "Twenty days [1]."
    assert res.nearest_similarity == pytest.approx(1.0, abs=1e-5)
    assert res.entry.citations == CIT


def test_empty_cache_is_miss(cache):
    res = cache.lookup(unit(0), tenant_id="public", corpus_version="v1")
    assert not res.hit and res.reason == "empty"


@pytest.mark.parametrize("sim,expected_hit", [(0.95, True), (0.905, True), (0.895, False), (0.80, False)])
def test_threshold_boundary(cache, clock, sim, expected_hit):
    cache.store(unit(0), entry(clock))
    res = cache.lookup(unit(angle_for(sim)), tenant_id="public", corpus_version="v1")
    assert res.hit is expected_hit
    assert res.nearest_similarity == pytest.approx(sim, abs=1e-3)
    if not expected_hit:
        assert res.reason == "below_threshold"


def test_near_miss_query_does_not_hit(cache, clock):
    # "refund policy in the EU" vs "... in the US": similar wording, different answer
    cache.store(unit(0), entry(clock))
    res = cache.lookup(unit(angle_for(0.88)), tenant_id="public", corpus_version="v1")
    assert not res.hit


def test_ttl_expiry(cache, clock):
    cache.store(unit(0), entry(clock))
    clock.advance(3599)
    assert cache.lookup(unit(0), tenant_id="public", corpus_version="v1").hit
    clock.advance(2)
    assert not cache.lookup(unit(0), tenant_id="public", corpus_version="v1").hit


def test_corpus_version_invalidation(cache, clock):
    cache.store(unit(0), entry(clock, version="v1"))
    assert not cache.lookup(unit(0), tenant_id="public", corpus_version="v2").hit
    assert cache.purge_stale("v2") == 1
    assert cache.count() == 0


def test_purge_removes_expired_but_keeps_fresh(cache, clock):
    cache.store(unit(0), entry(clock))
    clock.advance(4000)
    e2 = entry(clock)
    cache.store(unit(90), CacheEntry(**{**e2.__dict__, "normalized_query": "other"}))
    assert cache.purge_stale("v1") == 1
    assert cache.count() == 1


def test_tenant_isolation(cache, clock):
    cache.store(unit(0), entry(clock, tenant="acme"))
    assert not cache.lookup(unit(0), tenant_id="globex", corpus_version="v1").hit
    assert cache.lookup(unit(0), tenant_id="acme", corpus_version="v1").hit


def test_same_question_overwrites_instead_of_duplicating(cache, clock):
    cache.store(unit(0), entry(clock))
    cache.store(unit(0), entry(clock, answer="Updated [1]."))
    assert cache.count() == 1
    assert cache.lookup(unit(0), tenant_id="public", corpus_version="v1").entry.answer == "Updated [1]."


@pytest.mark.parametrize(
    "answer,citations,reason",
    [
        ("", CIT, "empty_answer"),
        ("I don't know based on the provided documents.", CIT, "refusal"),
        ("Twenty days.", [], "no_citations"),
    ],
)
def test_uncacheable_answers_are_rejected(cache, clock, answer, citations, reason):
    assert is_cacheable(answer, citations) == (False, reason)
    assert cache.store(unit(0), entry(clock, answer=answer, citations=citations)) is None
    assert cache.count() == 0


def test_clear(cache, clock):
    cache.store(unit(0), entry(clock))
    cache.clear()
    assert cache.count() == 0


def test_clear_empties_cache_even_if_collection_files_survive(cache, clock, monkeypatch):
    """Windows embedded-Qdrant quirk: delete_collection may leave data behind."""
    cache.store(unit(0), entry(clock))
    monkeypatch.setattr(cache.client, "delete_collection", lambda name: True)  # simulate a no-op delete
    cache.clear()
    assert cache.count() == 0
    assert not cache.lookup(unit(0), tenant_id="public", corpus_version="v1").hit
