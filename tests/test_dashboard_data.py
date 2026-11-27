from rag_platform.dashboard.data import load_benchmark_runs, load_requests


def test_dashboard_loads_logged_requests(service):
    service.answer("How many PTO days do I get?")
    service.answer("How many PTO days do I get?")
    df = load_requests(service.settings.database_path, window_hours=None, run_id=None)
    assert len(df) == 2
    assert list(df["served_by"]) == ["simple model", "cache"]
    assert load_benchmark_runs(service.settings.database_path) == []


def test_dashboard_handles_missing_db(tmp_path):
    assert load_requests(tmp_path / "none.db", window_hours=1, run_id=None).empty
