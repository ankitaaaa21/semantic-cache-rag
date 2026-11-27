"""Render the Streamlit app headlessly against a populated database."""

import pytest

pytest.importorskip("streamlit")


def test_dashboard_renders_without_errors(service, monkeypatch):
    from streamlit.testing.v1 import AppTest

    service.answer("How many PTO days do I get?")
    service.answer("How many PTO days do I get?")
    service.request_logs.set_quality(service.request_logs.fetch()[0]["request_id"], 1.0)
    monkeypatch.setenv("DATABASE_PATH", str(service.settings.database_path))
    from rag_platform.config import get_settings

    get_settings.cache_clear()
    at = AppTest.from_file("../rag_platform/dashboard/app.py", default_timeout=60).run()
    get_settings.cache_clear()
    assert not at.exception
    metrics = {m.label: m.value for m in at.metric}
    assert metrics["Total requests"] == "2"
    assert metrics["Cache hit rate"] == "50.0%"
    assert metrics["Answer quality (judge)"] == "1.00"


def test_dashboard_empty_state(tmp_path, monkeypatch):
    from streamlit.testing.v1 import AppTest

    from rag_platform.config import get_settings

    monkeypatch.setenv("DATABASE_PATH", str(tmp_path / "empty.db"))
    get_settings.cache_clear()
    at = AppTest.from_file("../rag_platform/dashboard/app.py", default_timeout=60).run()
    get_settings.cache_clear()
    assert not at.exception
    assert any("No requests logged yet" in i.value for i in at.info)
