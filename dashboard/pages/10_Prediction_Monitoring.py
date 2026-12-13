"""Prediction Monitoring: every prediction made by the API, dashboard, CLI and live stream."""

import json

import httpx
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from components import charts as C
from components import ui
from src.live import prediction_log

ui.page("Prediction Monitoring", "Every prediction served by the system: which model, which channel, how fast.", "🛰️")

API_URL = "http://127.0.0.1:8000"


@st.fragment(run_every=5)
def api_status():
    try:
        r = httpx.get(f"{API_URL}/health", timeout=0.5).json()
        st.success(f"**REST API online** at {API_URL} · status `{r['status']}` · "
                   f"[Swagger docs]({API_URL}/docs)", icon="🟢")
    except (httpx.HTTPError, ValueError, KeyError):
        st.info("**REST API offline.** Start it with `python main.py api`, then open "
                f"[{API_URL}/docs]({API_URL}/docs).", icon="⚪")


api_status()


@st.fragment(run_every=5)
def monitor():
    summ = prediction_log.summary()
    rec = prediction_log.recent(300)
    if summ.empty:
        st.caption("No predictions logged yet. Use the Prediction Center, the Live Transaction Monitor, the "
                   "REST API or `python main.py check-line ...` and they will appear here.")
        return
    by_model = summ.groupby("model").agg(n=("predictions", "sum"))
    ui.kpi_row([
        ("Predictions logged", f"{int(summ['predictions'].sum()):,}", "All channels, all models."),
        ("Channels in use", f"{summ['source'].nunique()}", "api · dashboard · cli · stream"),
        ("Median latency", f"{rec['latency_ms'].median():,.0f} ms", "Over the latest 300 predictions."),
        ("Last prediction", f"{summ['last_prediction'].max():%H:%M:%S}", f"{summ['last_prediction'].max():%d %b %Y}"),
    ])

    left, right = st.columns(2)
    with left:
        st.subheader("Predictions by model and channel")
        pivot = summ.pivot_table(index="model", columns="source", values="predictions", fill_value=0)
        fig = go.Figure()
        for src, color in zip(pivot.columns, C.CATEGORICAL):
            fig.add_trace(go.Bar(y=pivot.index, x=pivot[src], name=src, orientation="h", marker_color=color,
                                 hovertemplate=f"{src}<br>%{{y}}: %{{x:,}}<extra></extra>"))
        fig.update_layout(barmode="stack")
        st.plotly_chart(C.style(fig, height=300), width="stretch", key="by_model")
    with right:
        st.subheader("Latency per model")
        fig = go.Figure()
        for model, part in rec.groupby("model"):
            fig.add_trace(go.Box(x=part["latency_ms"], name=model, marker_color=C.BLUE, boxpoints=False,
                                 hovertemplate="%{x:,.0f} ms<extra></extra>"))
        C.style(fig, height=300, legend=False)
        fig.update_xaxes(type="log", title="milliseconds (log)")
        st.plotly_chart(fig, width="stretch", key="latency")

    st.subheader("Latest predictions")
    model = st.segmented_control("Model", ["all", *prediction_log.MODELS], default="all", key="mon_model")
    show = rec if model in (None, "all") else rec[rec["model"] == model]
    show = show.head(50).assign(
        inputs=show["inputs"].map(lambda s: _short(json.loads(s))),
        outputs=show["outputs"].map(lambda s: _short(json.loads(s))))
    st.dataframe(show[["created_at", "model", "source", "latency_ms", "inputs", "outputs"]].rename(columns={
        "created_at": "Time", "model": "Model", "source": "Channel", "latency_ms": "Latency",
        "inputs": "Request", "outputs": "Response"}).style.format({"Time": "{:%d %b %H:%M:%S}", "Latency": "{:,.0f} ms"}),
        hide_index=True, width="stretch", height=420)


def _short(obj, limit=140):
    text = json.dumps(obj, default=str)
    return text if len(text) <= limit else text[:limit] + "…"


monitor()

with st.expander("Maintenance"):
    st.caption(f"Log database: `{prediction_log.db_path()}`")
    if st.button("Clear the prediction log"):
        prediction_log.clear()
        st.rerun()
