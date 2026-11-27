"""Answer-quality scoring with an LLM judge (plus deterministic token F1)."""

from __future__ import annotations

import json
import logging
import re
from dataclasses import dataclass

from ..llm.client import LLMClient

logger = logging.getLogger(__name__)

JUDGE_PROMPT = """You are grading an answer produced by a question-answering system.
Compare the CANDIDATE answer with the REFERENCE answer for the QUESTION.

Scoring:
- 1   = correct: contains the key facts of the reference and nothing that contradicts it
- 0.5 = partially correct: some key facts missing or slightly wrong
- 0   = wrong, contradicts the reference, or says it does not know

Ignore citation markers like [1]. Respond with JSON only, e.g. {{"score": 1, "reason": "short reason"}}.

QUESTION: {question}
REFERENCE: {reference}
CANDIDATE: {candidate}
"""

_SCORE_RE = re.compile(r'"?score"?\s*[:=]\s*"?(0(?:\.5)?|1(?:\.0)?|0?\.5)')


@dataclass(frozen=True)
class JudgeResult:
    score: float | None
    notes: str


def parse_judge_output(text: str) -> JudgeResult:
    """Extract a score in {0, 0.5, 1} from judge output; ``None`` if unparseable."""
    match = re.search(r"\{.*\}", text, re.S)
    if match:
        try:
            data = json.loads(match.group(0))
            score = float(data["score"])
            if score in (0.0, 0.5, 1.0):
                return JudgeResult(score, str(data.get("reason", ""))[:300])
        except (ValueError, KeyError, TypeError):
            pass
    m = _SCORE_RE.search(text)
    if m:
        return JudgeResult(float(m.group(1)), "parsed_with_regex")
    return JudgeResult(None, f"unparseable judge output: {text[:120]!r}")


class LLMJudge:
    def __init__(self, llm: LLMClient, model: str) -> None:
        self.llm = llm
        self.model = model

    def score(self, question: str, reference: str, candidate: str) -> JudgeResult:
        prompt = JUDGE_PROMPT.format(question=question, reference=reference, candidate=candidate or "(empty)")
        try:
            resp = self.llm.complete(self.model, [{"role": "user", "content": prompt}], max_tokens=120, temperature=0.0)
        except Exception as exc:
            logger.warning("Judge call failed", extra={"error": str(exc)[:200]})
            return JudgeResult(None, f"judge_error: {exc}"[:300])
        return parse_judge_output(resp.text)
