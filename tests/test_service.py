import pytest

from rag_platform.domain import Mode, Route
from rag_platform.exceptions import CorpusNotIngestedError, LLMUnavailableError
from rag_platform.rag.prompts import REFUSAL

from .conftest import LARGE, SMALL

SIMPLE_Q = "How many PTO days do I get?"
COMPLEX_Q = "Compare the travel expense rules for domestic and international meals and explain why they differ."


def _rows(service):
    return service.request_logs.fetch()


def test_baseline_always_uses_large_model_and_no_cache(service, llm):
    r1 = service.answer(SIMPLE_Q, mode=Mode.BASELINE)
    r2 = service.answer(SIMPLE_Q, mode=Mode.BASELINE)
    assert llm.models_called() == [LARGE, LARGE]
    assert not r1.cache_hit and not r2.cache_hit
    assert r1.route is None and r1.final_model == LARGE
    assert r1.cost_usd > 0 and r1.counterfactual_cost_usd == pytest.approx(r1.cost_usd)
    assert service.cache.count() == 0


def test_cache_miss_then_hit_on_repeat_and_trivial_variant(service, llm):
    first = service.answer(SIMPLE_Q)
    assert not first.cache_hit and first.route == Route.SIMPLE
    second = service.answer("how many pto days do i get")  # normalises to the same key
    assert second.cache_hit
    assert second.cost_usd == 0 and second.input_tokens == 0
    assert second.answer == first.answer and second.citations == first.citations
    assert second.counterfactual_cost_usd > 0
    assert len(llm.calls) == 1


def test_simple_query_uses_small_model_when_answer_is_good(service, llm):
    r = service.answer(SIMPLE_Q)
    assert llm.models_called() == [SMALL]
    assert r.final_model == SMALL and not r.escalated
    # counterfactual = same tokens priced at the large model
    assert r.counterfactual_cost_usd > r.cost_usd


def test_complex_query_uses_large_model(service, llm):
    r = service.answer(COMPLEX_Q)
    assert r.route == Route.COMPLEX and llm.models_called() == [LARGE] and not r.escalated


def test_escalation_on_weak_small_answer(service, llm):
    llm.responder = lambda model, msgs: REFUSAL if model == SMALL else "Twenty days per year [1]."
    r = service.answer(SIMPLE_Q)
    assert r.escalated and r.escalation_reason == "refusal"
    assert llm.models_called() == [SMALL, LARGE]
    assert r.final_model == LARGE and r.answer == "Twenty days per year [1]."
    assert r.input_tokens > 0 and r.cost_usd > r.counterfactual_cost_usd  # paid for both calls
    row = _rows(service)[-1]
    assert row["escalated"] == 1 and row["escalation_reason"] == "refusal" and row["initial_model"] == SMALL


def test_escalation_without_citations(service, llm):
    llm.responder = lambda model, msgs: "Twenty days." if model == SMALL else "Twenty days [1]."
    r = service.answer(SIMPLE_Q)
    assert r.escalation_reason == "no_citations" and r.final_model == LARGE


def test_refusals_are_never_cached(service, llm):
    llm.responder = lambda model, msgs: REFUSAL
    service.answer(SIMPLE_Q)
    assert service.cache.count() == 0
    assert not service.answer(SIMPLE_Q).cache_hit


def test_personalized_and_opt_out_requests_skip_cache(service, llm):
    service.answer(SIMPLE_Q, personalized=True)
    assert service.cache.count() == 0
    service.answer(SIMPLE_Q)
    assert not service.answer(SIMPLE_Q, use_cache=False).cache_hit


def test_tenants_do_not_share_cache(service):
    service.answer(SIMPLE_Q, tenant_id="acme")
    assert not service.answer(SIMPLE_Q, tenant_id="globex").cache_hit
    assert service.answer(SIMPLE_Q, tenant_id="acme").cache_hit


def test_ttl_expiry_through_service(service, clock):
    service.answer(SIMPLE_Q)
    clock.advance(service.settings.cache_ttl_seconds + 1)
    assert not service.answer(SIMPLE_Q).cache_hit


def test_reingest_unchanged_corpus_keeps_cache(service):
    service.answer(SIMPLE_Q)
    rep = service.ingest()
    assert not rep.version_changed and rep.cache_entries_purged == 0
    assert service.answer(SIMPLE_Q).cache_hit


def test_corpus_change_bumps_version_and_invalidates_cache(service, settings):
    service.answer(SIMPLE_Q)
    old = service.corpus_version
    (settings.corpus_dir / "handbook" / "time-off.md").write_text(
        "# Time Off Policy\n\nFull-time employees receive 25 days of paid time off per year.", encoding="utf-8"
    )
    rep = service.ingest()
    assert rep.version_changed and rep.previous_version == old and rep.cache_entries_purged == 1
    assert not service.answer(SIMPLE_Q).cache_hit


def test_force_new_version(service):
    old = service.corpus_version
    assert service.ingest(force_new_version=True).corpus_version != old


def test_corpus_version_survives_restart(service, settings, embedder, llm, clock):
    from qdrant_client import QdrantClient

    from rag_platform.container import build_service

    restarted = build_service(settings, embedder=embedder, llm=llm, qdrant_client=QdrantClient(":memory:"), clock=clock)
    assert restarted.corpus_version == service.corpus_version


def test_query_before_ingest_raises(settings, embedder, llm):
    from qdrant_client import QdrantClient

    from rag_platform.container import build_service

    svc = build_service(settings, embedder=embedder, llm=llm, qdrant_client=QdrantClient(":memory:"))
    with pytest.raises(CorpusNotIngestedError):
        svc.answer(SIMPLE_Q)


def test_llm_failure_is_logged_and_raised(service, llm):
    llm.fail_models.update({SMALL, LARGE})
    with pytest.raises(LLMUnavailableError):
        service.answer(SIMPLE_Q)
    row = _rows(service)[-1]
    assert row["status"] == "error" and "LLMUnavailableError" in row["error"]
    assert service.cache.count() == 0


def test_request_log_contents(service):
    service.answer(SIMPLE_Q)
    service.answer(SIMPLE_Q)
    miss, hit = _rows(service)
    assert miss["cache_hit"] == 0 and miss["route"] == "simple" and miss["final_model"] == SMALL
    assert miss["input_tokens"] > 0 and miss["latency_ms"] > 0 and miss["cost_usd"] > 0
    assert miss["corpus_version"] == service.corpus_version
    assert hit["cache_hit"] == 1 and hit["cache_similarity"] == pytest.approx(1.0, abs=1e-4)
    assert hit["cost_usd"] == 0


@pytest.mark.parametrize("mode,expected", [("always_small", [SMALL]), ("always_large", [LARGE])])
def test_router_modes(service, llm, mode, expected):
    service.settings.router_mode = mode
    service.answer(COMPLEX_Q if mode == "always_small" else SIMPLE_Q, use_cache=False)
    assert llm.models_called() == expected
