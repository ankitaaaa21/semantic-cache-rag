import pytest

from rag_platform.domain import Chunk, Citation, Generation, RetrievedChunk, Route
from rag_platform.routing.escalation import EscalationPolicy
from rag_platform.routing.router import LLMRouteClassifier, RuleBasedRouter, extract_features

from .fakes import ScriptedLLM


@pytest.mark.parametrize(
    "query",
    [
        "How many PTO days do I get?",
        "What is the VPN timeout?",
        "Who can delete a Widget Pro workspace?",
        "What is the Gizmo batch size limit?",
    ],
)
def test_simple_queries_route_to_small_model(query):
    assert RuleBasedRouter(1.0).decide(query).route == Route.SIMPLE


@pytest.mark.parametrize(
    "query",
    [
        "Compare the refund policies for US and EU customers.",
        "Why does Acme ban SMS codes and what should admins use instead?",
        "Walk me through the SEV1 process from paging to the postmortem.",
        "If I leave after 8 months, do I repay my certification and how much?",
        "What are the pros and cons of annual versus monthly billing?",
    ],
)
def test_complex_queries_route_to_large_model(query):
    d = RuleBasedRouter(1.0).decide(query)
    assert d.route == Route.COMPLEX
    assert d.reasons


def _rc(doc: str, score: float) -> RetrievedChunk:
    return RetrievedChunk(Chunk(f"id-{doc}-{score}", doc, 0, "t", "T", "s"), score)


def test_retrieval_spread_feature_pushes_towards_complex():
    q = "What rules apply to contractors?"  # short, no reasoning words
    concentrated = [_rc("a", 0.8), _rc("a", 0.6), _rc("b", 0.5)]
    spread = [_rc("a", 0.80), _rc("b", 0.79), _rc("c", 0.78)]
    assert extract_features(q, concentrated).near_top_docs == 1
    assert extract_features(q, spread).near_top_docs == 3
    r = RuleBasedRouter(0.0)
    assert r.decide(q, spread).score > r.decide(q, concentrated).score


def test_llm_classifier_parses_label_and_falls_back():
    llm = ScriptedLLM(lambda m, msgs: '{"route": "complex"}')
    clf = LLMRouteClassifier(llm, "small", RuleBasedRouter(1.0))
    assert clf.decide("How many PTO days?").route == Route.COMPLEX
    bad = LLMRouteClassifier(ScriptedLLM(lambda m, msgs: "no idea"), "small", RuleBasedRouter(1.0))
    d = bad.decide("How many PTO days?")
    assert d.route == Route.SIMPLE and d.method == "llm_fallback_rules"
    down = ScriptedLLM()
    down.fail_models.add("small")
    assert LLMRouteClassifier(down, "small", RuleBasedRouter(1.0)).decide("x").method == "llm_fallback_rules"


def _gen(answer: str, citations=True) -> Generation:
    cits = [Citation(1, "c", "d", "T")] if citations else []
    return Generation(answer, cits, "small", 10, 5, 0.0, 1.0)


@pytest.mark.parametrize(
    "answer,citations,top,reason",
    [
        ("", True, 0.8, "empty_answer"),
        ("I don't know based on the provided documents.", True, 0.8, "refusal"),
        ("The context does not contain this information.", True, 0.8, "refusal"),
        ("Employees get 20 days of PTO.", False, 0.8, "no_citations"),
        ("20 [1]", True, 0.8, "too_short"),
        ("Employees get 20 days of PTO per year [1].", True, 0.1, "low_retrieval_score"),
        ("Employees get 20 days of PTO per year [1].", True, 0.8, None),
    ],
)
def test_escalation_policy(answer, citations, top, reason):
    policy = EscalationPolicy(min_retrieval_score=0.3, min_answer_chars=20)
    assert policy.check(_gen(answer, citations), [_rc("d", top)]) == reason
