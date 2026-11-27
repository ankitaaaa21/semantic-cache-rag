"""Streamlit dashboard over the request log in SQLite.

Run with::

    streamlit run rag_platform/dashboard/app.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st

if __package__ in (None, ""):  # allow `streamlit run path/to/app.py`
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from rag_platform.config import get_settings  # noqa: E402
from rag_platform.dashboard.data import load_benchmark_runs, load_requests  # noqa: E402
from rag_platform.evaluation.metrics import summarize_requests  # noqa: E402

# Reference categorical palette (validated: slots 1-2 adjacent CVD ΔE ≥ 8).
MODE_COLORS = alt.Scale(domain=["baseline", "optimized"], range=["#eb6834", "#2a78d6"])
SERVED_ORDER = ["cache", "simple model", "escalated → large", "complex model", "large (baseline)", "error"]
SERVED_COLORS = ["#2a78d6", "#1baf7a", "#eda100", "#6250d6", "#eb6834", "#8c8b86"]  # errors in neutral gray

st.set_page_config(page_title="RAG cost & cache dashboard", layout="wide")
settings = get_settings()

with st.sidebar:
    st.header("Filters")
    db_path = Path(st.text_input("SQLite database", str(settings.database_path)))
    window_label = st.selectbox("Time window", ["All time", "Last 1h", "Last 24h", "Last 7d", "Last 30d"])
    window = {"All time": None, "Last 1h": 1, "Last 24h": 24, "Last 7d": 168, "Last 30d": 720}[window_label]
    runs = load_benchmark_runs(db_path)
    run_choice = st.selectbox(
        "Benchmark run", ["(all traffic)"] + [r["run_id"] for r in runs], help="Restrict to one benchmark replay."
    )
    run_id = None if run_choice == "(all traffic)" else run_choice
    if st.button("Refresh"):
        st.cache_data.clear()

st.title("Semantic cache & cost-aware routing")
st.caption(
    "All figures are read from the application's request log. Costs are **estimated** API-equivalent "
    "costs from the configured price table; local Ollama inference has no monetary cost."
)

df = load_requests(db_path, window_hours=window, run_id=run_id)
if df.empty:
    st.info(
        "No requests logged yet. Ingest the corpus and send queries to the API, or run "
        "`python -m rag_platform.evaluation.benchmark`."
    )
    st.stop()

modes = sorted(df["mode"].unique())
mode_filter = st.segmented_control("Pipeline", options=modes, default=modes, selection_mode="multi") or modes
view = df[df["mode"].isin(mode_filter)]
summary = summarize_requests(
    view.astype(object).where(view.notna(), None).to_dict("records"),
    small_model=settings.llm_small_model,
    large_model=settings.llm_large_model,
)


def _pct(v: float | None) -> str:
    return "n/a" if v is None else f"{v * 100:.1f}%"


def _ms(v: float | None) -> str:
    return "n/a" if v is None else f"{v:,.0f} ms"


# ------------------------------------------------------------------ KPI tiles
c = st.columns(4)
c[0].metric("Total requests", f"{summary['requests']:,}", help=f"{summary['errors']} errors")
c[1].metric(
    "Cache hit rate",
    _pct(summary["cache_hit_rate"]),
    help=f"{summary['cache_hits']} hits / {summary['cache_misses']} misses",
)
c[2].metric("Avg est. cost / request", f"${(summary['avg_cost_usd'] or 0):.6f}")
c[3].metric(
    "Est. savings vs always-large",
    f"${summary['estimated_savings_usd']:.4f}",
    help=f"{_pct((summary['estimated_savings_pct'] or 0) / 100)} of the counterfactual cost",
)
c = st.columns(4)
c[0].metric("Latency p50", _ms(summary["latency_p50_ms"]))
c[1].metric("Latency p95", _ms(summary["latency_p95_ms"]))
c[2].metric(
    "Escalation rate",
    _pct(summary["escalation_rate"]),
    help=f"{summary['escalations']} of {summary['routed_simple']} small-routed requests",
)
c[3].metric("Answer quality (judge)", "n/a" if summary["quality_mean"] is None else f"{summary['quality_mean']:.2f}")

# ------------------------------------------------------------ routing split
left, right = st.columns(2)
with left:
    st.subheader("Who answered each request")
    counts = view.groupby("served_by").size().reset_index(name="requests")
    chart = (
        alt.Chart(counts)
        .mark_bar(cornerRadiusEnd=4, height=18)
        .encode(
            y=alt.Y("served_by:N", sort=SERVED_ORDER, title=None),
            x=alt.X("requests:Q", title="Requests"),
            color=alt.Color("served_by:N", scale=alt.Scale(domain=SERVED_ORDER, range=SERVED_COLORS), legend=None),
            tooltip=["served_by", "requests"],
        )
    )
    st.altair_chart(chart, width="stretch")
with right:
    st.subheader("Escalations")
    esc = view[view["escalated"]]
    if esc.empty:
        st.write("No escalations in this selection.")
    else:
        st.dataframe(
            esc.groupby("escalation_reason").size().reset_index(name="count").sort_values("count", ascending=False),
            hide_index=True,
            width="stretch",
        )
    st.write(
        f"Small model answered **{summary['small_model_answers']}**, large model **{summary['large_model_answers']}** "
        f"(cache served {summary['cache_hits']})."
    )

# ----------------------------------------------------------- time series
ok = view[view["status"] == "ok"].sort_values("time").copy()
ok["seq"] = ok.groupby("mode").cumcount() + 1
roll = max(1, min(20, len(ok) // 10))
ok["latency_roll"] = ok.groupby("mode")["latency_ms"].transform(lambda s: s.rolling(roll, min_periods=1).mean())
ok["cost_roll"] = ok.groupby("mode")["cost_usd"].transform(lambda s: s.rolling(roll, min_periods=1).mean())

left, right = st.columns(2)
for col, field, title, fmt in (
    (left, "latency_roll", f"Latency (rolling mean of {roll})", ",.0f"),
    (right, "cost_roll", f"Est. cost per request (rolling mean of {roll})", "$.6f"),
):
    with col:
        st.subheader(title)
        st.altair_chart(
            alt.Chart(ok)
            .mark_line(strokeWidth=2)
            .encode(
                x=alt.X("seq:Q", title="Request # within pipeline"),
                y=alt.Y(f"{field}:Q", title=None, axis=alt.Axis(format=fmt)),
                color=alt.Color("mode:N", scale=MODE_COLORS, title="Pipeline"),
                tooltip=["mode", "seq", alt.Tooltip(f"{field}:Q", format=fmt), "query"],
            ),
            width="stretch",
        )

# --------------------------------------------------------------- quality
st.subheader("Answer quality trend (LLM-judge score, 0-1)")
q = ok.dropna(subset=["quality_score"]).copy()
if q.empty:
    st.write("No judged requests yet. Quality scores are written by the benchmark (`--no-judge` disables them).")
else:
    q["group"] = q.apply(lambda r: "baseline" if r["mode"] == "baseline" else r["served_by"], axis=1)
    q["quality_roll"] = q.groupby("group")["quality_score"].transform(lambda s: s.rolling(roll, min_periods=1).mean())
    q["seq"] = q.groupby("group").cumcount() + 1
    st.altair_chart(
        alt.Chart(q)
        .mark_line(strokeWidth=2, point=alt.OverlayMarkDef(size=30))
        .encode(
            x=alt.X("seq:Q", title="Judged request # within group"),
            y=alt.Y("quality_roll:Q", title="Rolling mean score", scale=alt.Scale(domain=[0, 1])),
            color=alt.Color(
                "group:N",
                scale=alt.Scale(domain=["baseline", *SERVED_ORDER[:4]], range=["#eb6834", *SERVED_COLORS[:4]]),
                title="Served by",
            ),
            tooltip=["group", "seq", alt.Tooltip("quality_roll:Q", format=".2f")],
        ),
        width="stretch",
    )
    by_group = q.groupby("group")["quality_score"].agg(["mean", "count"]).reset_index()
    st.dataframe(by_group.rename(columns={"mean": "mean score", "count": "judged"}), hide_index=True)

# ------------------------------------------------------------ benchmark
st.subheader("Benchmark runs")
done = [r for r in runs if r["summary"]]
if not done:
    st.write("No completed benchmark runs.")
else:
    run = next((r for r in done if r["run_id"] == run_id), done[0])
    b, o = run["summary"]["summaries"].get("baseline", {}), run["summary"]["summaries"].get("optimized", {})
    comp = run["summary"]["comparison"]
    st.caption(f"Run `{run['run_id']}` · {run['config'].get('requests_per_mode')} requests per pipeline")
    keys = [
        ("Est. total cost ($)", "total_cost_usd"),
        ("Est. cost / request ($)", "avg_cost_usd"),
        ("Cache hit rate", "cache_hit_rate"),
        ("Total tokens", "total_tokens"),
        ("p50 latency (ms)", "latency_p50_ms"),
        ("p95 latency (ms)", "latency_p95_ms"),
        ("Judge score", "judge_score_mean"),
        ("Token F1", "token_f1_mean"),
        ("Retrieval hit rate", "retrieval_hit_rate"),
    ]
    st.dataframe(
        pd.DataFrame([{"metric": k, "baseline": b.get(v), "optimized": o.get(v)} for k, v in keys]),
        hide_index=True,
        width="stretch",
    )
    cc = st.columns(3)
    cr = comp.get("cost_reduction_pct")
    cc[0].metric("Est. cost reduction", "n/a" if cr is None else f"{cr:.1f}%")
    p95 = comp.get("p95_latency_change_pct")
    cc[1].metric("p95 latency change", "n/a" if p95 is None else f"{p95:+.1f}%")
    qd = comp.get("judge_score_delta")
    cc[2].metric("Quality delta (judge)", "n/a" if qd is None else f"{qd:+.3f}")

# ----------------------------------------------------------- raw table
with st.expander("Recent requests"):
    cols = [
        "time",
        "mode",
        "query",
        "served_by",
        "final_model",
        "cache_similarity",
        "latency_ms",
        "cost_usd",
        "input_tokens",
        "output_tokens",
        "quality_score",
        "status",
    ]
    st.dataframe(view.sort_values("time", ascending=False)[cols].head(200), hide_index=True, width="stretch")
