from __future__ import annotations

from pathlib import Path

import pytest
from qdrant_client import QdrantClient

from rag_platform.config import Settings
from rag_platform.container import build_service
from rag_platform.storage.database import Database

from .fakes import HashingEmbedder, ScriptedLLM

SMALL = "test/small"
LARGE = "test/large"
PRICES = '{"test/small": {"input": 0.1, "output": 0.2}, "test/large": {"input": 1.0, "output": 2.0}}'


class Clock:
    def __init__(self, start: float = 1_700_000_000.0) -> None:
        self.now = start

    def __call__(self) -> float:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += seconds


@pytest.fixture
def corpus_dir(tmp_path: Path) -> Path:
    d = tmp_path / "corpus"
    (d / "handbook").mkdir(parents=True)
    (d / "handbook" / "time-off.md").write_text(
        "# Time Off Policy\n\nFull-time employees receive 20 days of paid time off per year plus 10 public "
        "holidays.\n\nUp to 5 unused PTO days roll over into the next calendar year.",
        encoding="utf-8",
    )
    (d / "handbook" / "expenses.md").write_text(
        "# Travel Expenses\n\nSubmit travel expenses in Expensify within 30 days of the trip. Domestic meals are "
        "reimbursed up to 75 dollars per day and international meals up to 120 dollars per day.",
        encoding="utf-8",
    )
    (d / "security.md").write_text(
        "# Laptop Security\n\nReport a lost laptop to security@acme.example within 1 hour. Laptops auto-lock "
        "after 5 minutes of inactivity.",
        encoding="utf-8",
    )
    return d


@pytest.fixture
def settings(tmp_path: Path, corpus_dir: Path) -> Settings:
    return Settings(
        _env_file=None,
        llm_small_model=SMALL,
        llm_large_model=LARGE,
        llm_judge_model=LARGE,
        model_prices_json=PRICES,
        corpus_dir=corpus_dir,
        database_path=tmp_path / "app.db",
        qdrant_url="",
        qdrant_path=tmp_path / "qdrant",
        cache_similarity_threshold=0.95,
        escalation_min_retrieval_score=0.0,
        reports_dir=tmp_path / "reports",
    )


@pytest.fixture
def clock() -> Clock:
    return Clock()


@pytest.fixture
def llm() -> ScriptedLLM:
    return ScriptedLLM()


@pytest.fixture
def embedder() -> HashingEmbedder:
    return HashingEmbedder()


@pytest.fixture
def service(settings: Settings, embedder: HashingEmbedder, llm: ScriptedLLM, clock: Clock):
    svc = build_service(
        settings,
        embedder=embedder,
        llm=llm,
        qdrant_client=QdrantClient(":memory:"),
        database=Database(settings.database_path),
        clock=clock,
    )
    svc.ingest(reset=True)
    return svc
