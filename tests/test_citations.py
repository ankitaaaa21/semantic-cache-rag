import pytest

from rag_platform.domain import Chunk, RetrievedChunk
from rag_platform.rag.prompts import infer_citations, parse_citations


def _chunks():
    texts = [
        "Full-time employees receive 20 days of paid time off (PTO) per year, plus 10 public holidays.",
        "Meals are reimbursed up to $75 per day for domestic travel and $120 per day for international travel.",
        "Laptops auto-lock after 5 minutes of inactivity.",
    ]
    return [RetrievedChunk(Chunk(f"c{i}", f"d{i}", 0, t, f"T{i}", "s"), 0.8) for i, t in enumerate(texts)]


@pytest.mark.parametrize(
    "answer,refs",
    [
        ("Twenty days [1].", [1]),
        ("See [1, 2].", [1, 2]),
        ("See [1][3] and [1].", [1, 3]),
        ("Per [Passage 2], it is $120.", [2]),
        ("[source 3] five minutes", [3]),
        ("Out of range [9].", []),
        ("No markers here.", []),
    ],
)
def test_parse_citation_formats(answer, refs):
    assert [c.ref for c in parse_citations(answer, _chunks())] == refs


def test_infer_citation_for_grounded_answer_without_markers():
    cits = infer_citations("Domestic travel meals are reimbursed up to $75 per day, international $120.", _chunks())
    assert [c.ref for c in cits] == [2] and cits[0].inferred


def test_no_inferred_citation_for_ungrounded_or_refusal_answers():
    assert infer_citations("Employees get unlimited vacation and a company car.", _chunks()) == []
    assert infer_citations("I don't know based on the provided documents.", _chunks()) == []
    assert infer_citations("Yes.", _chunks()) == []


def test_small_model_answer_without_markers_is_not_escalated(service, llm):
    from .conftest import SMALL

    llm.responder = lambda model, msgs: "Full-time employees receive 20 days of paid time off per year."
    r = service.answer("How many PTO days do I get?")
    assert not r.escalated and r.final_model == SMALL
    assert r.citations and r.citations[0].inferred
    assert service.answer("How many PTO days do I get?").citations[0].inferred  # survives the cache round trip
