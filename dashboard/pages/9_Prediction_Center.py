"""Prediction Center: ask any of the four models for a live prediction, one at a time or in a batch."""

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from components import charts as C
from components import ui
from src.live import service
from src.models import predict

ui.page("Prediction Center", "Live predictions from the four trained models. Every request is logged; see "
                             "Prediction Monitoring.", "🎯")
ss = st.session_state

tab_sales, tab_demand, tab_segment, tab_anomaly = st.tabs(
    ["📈 Sales forecast", "📦 Product demand", "👥 Customer segment", "🚨 Order-line check"])


def run(key, func, *args, **kwargs):
    """Call the prediction service and keep the answer (or the error) across reruns."""
    try:
        ss[key] = ("ok", func(*args, source="dashboard", **kwargs))
    except (KeyError, ValueError, FileNotFoundError) as e:
        ss[key] = ("error", e.args[0] if e.args else str(e))


def result(key):
    status, value = ss.get(key, (None, None))
    if status == "error":
        st.error(value, icon="⚠️")
        return None
    return value


# --------------------------------------------------------------------------
# Sales
# --------------------------------------------------------------------------
with tab_sales:
    b = predict.load_bundle("sales")
    st.caption(f"Model: **{b['model_family']}** ({b['model_name']}), trained up to {b['trained_on'][1]}. "
               "Recursive: each forecast day is fed back as history for the next.")
    with st.form("f_sales"):
        days = st.slider("Trading days ahead", 1, predict.MAX_SALES_HORIZON, 12)
        if st.form_submit_button("Forecast sales", type="primary"):
            run("p_sales", service.sales, days)
    f = result("p_sales")
    if f is not None:
        ui.kpi_row([("Total forecast", ui.money(f["forecast"].sum()), "Sum over the forecast days."),
                    ("Per trading day", ui.money(f["forecast"].mean()), "Average forecast per day."),
                    ("Busiest day", f"{f.loc[f['forecast'].idxmax(), 'date']:%a %d %b}", "Highest forecast."),
                    ("Days", f"{len(f)}", "Saturdays are skipped: the business never trades on Saturday.")])
        daily = pd.read_parquet(predict.DAILY_FILE)["net_sales"].tail(36)
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=list(f["date"]) + list(f["date"])[::-1], y=list(f["high_80"]) + list(f["low_80"])[::-1],
                                 fill="toself", fillcolor="rgba(217,89,38,0.15)", line=dict(width=0),
                                 name="80% range", hoverinfo="skip"))
        C.line(fig, daily.index, daily.values, "Actual (last 36 trading days)", C.BLUE)
        C.line(fig, f["date"], f["forecast"], "Forecast", C.ORANGE, markers=True)
        st.plotly_chart(C.style(fig, height=360, money_y=True), width="stretch")
        st.dataframe(f.style.format({"date": "{:%a %d %b %Y}", "forecast": "£{:,.0f}", "low_80": "£{:,.0f}",
                                     "high_80": "£{:,.0f}"}), hide_index=True, width="stretch")

# --------------------------------------------------------------------------
# Demand
# --------------------------------------------------------------------------
with tab_demand:
    b = predict.load_bundle("demand")
    st.caption(f"Model: **{b['model_name']}**. It beat Ridge, Random Forest and XGBoost in cross-validation, "
               "so the simpler model was kept.")
    with st.form("f_demand"):
        a, c = st.columns([3, 1], vertical_alignment="bottom")
        codes = a.text_input("Stock codes (comma separated), or leave empty for the top products",
                             placeholder="85123A, 22423, 84879")
        top = c.number_input("Top N", 1, 500, 20)
        if st.form_submit_button("Forecast demand", type="primary"):
            parsed = [x.strip() for x in codes.split(",") if x.strip()]
            run("p_demand", service.demand, top=None if parsed else int(top), codes=parsed or None)
    f = result("p_demand")
    if f is not None:
        st.markdown(f"Units forecast for the week starting **{pd.Timestamp(f['week'].iloc[0]):%d %b %Y}**")
        fig = C.hbar(f["product"].str.slice(0, 34).head(20), f["forecast"].head(20), money=False,
                     height=80 + 26 * min(len(f), 20))
        st.plotly_chart(fig, width="stretch")
        st.dataframe(f.drop(columns="week"), hide_index=True, width="stretch")
        st.download_button("Download (CSV)", f.to_csv(index=False).encode("utf-8"), "demand_forecast.csv", "text/csv")

# --------------------------------------------------------------------------
# Segments
# --------------------------------------------------------------------------
with tab_segment:
    left, right = st.columns(2)
    with left:
        st.markdown("**Existing customer**")
        with st.form("f_customer"):
            cid = st.number_input("Customer ID", min_value=1, value=12347, step=1)
            if st.form_submit_button("Find segment", type="primary"):
                run("p_customer", service.customer_segment, int(cid))
        s = result("p_customer")
        if s is not None:
            st.metric("Segment", s["segment"])
            st.markdown(f"{s['country']} · last order **{s['recency_days']} days** ago · **{s['orders']}** orders · "
                        f"net spend **£{s['net_spend']:,.0f}**")
            if s["lapsing"]:
                st.warning("Lapsing: a valuable customer with no order for 90+ days. On the win-back list.", icon="⏳")
            st.info(f"**Recommended action:** {s['action']}", icon="💡")
    with right:
        st.markdown("**What-if profile**")
        with st.form("f_profile"):
            r = st.slider("Days since last order", 0, 373, 30)
            fq = st.slider("Number of orders", 1, 100, 5)
            m = st.number_input("Net spend (£)", min_value=0.0, value=1500.0, step=100.0)
            if st.form_submit_button("Predict segment", type="primary"):
                run("p_profile", service.profile_segment, r, fq, m)
        s = result("p_profile")
        if s is not None:
            st.metric("Predicted segment", s["segment"])
            st.info(f"**Recommended action:** {s['action']}", icon="💡")

# --------------------------------------------------------------------------
# Anomaly: editable batch + CSV upload
# --------------------------------------------------------------------------
with tab_anomaly:
    b = predict.load_bundle("anomaly")
    st.caption(f"Detector: **{b['family']} – {b['method']}**. Lines above the alert threshold (top 1% of all "
               "historical lines) are flagged, with a plain-language reason.")
    source = st.radio("Input", ["Type order lines", "Upload a CSV"], horizontal=True, label_visibility="collapsed")
    if source == "Type order lines":
        default = pd.DataFrame({"StockCode": ["85123A", "85123A", "22423", "84879"],
                                "Quantity": [6, 5000, 2, 32], "UnitPrice": [2.55, 2.55, 649.50, 1.69]})
        lines = st.data_editor(default, num_rows="dynamic", width="stretch", key="lines_editor",
                               column_config={"Quantity": st.column_config.NumberColumn(min_value=1, step=1),
                                              "UnitPrice": st.column_config.NumberColumn("Unit price (£)",
                                                                                         min_value=0.01, format="£%.2f")})
    else:
        st.caption("CSV columns: `StockCode`, `Quantity`, `UnitPrice` (optional: `Country`, `CustomerID`, `InvoiceNo`).")
        up = st.file_uploader("Order lines CSV", type="csv")
        lines = pd.read_csv(up, dtype={"StockCode": str}) if up else None
    if st.button("Score order lines", type="primary", disabled=lines is None):
        missing = {"StockCode", "Quantity", "UnitPrice"} - set(lines.columns)
        if missing:
            ss["p_anomaly"] = ("error", f"Missing columns: {', '.join(sorted(missing))}")
        else:
            run("p_anomaly", service.anomaly, lines.dropna(subset=["StockCode", "Quantity", "UnitPrice"]))
    out = result("p_anomaly")
    if out is not None:
        n = int(out["flagged"].sum())
        (st.error if n else st.success)(f"**{n} of {len(out)} lines flagged** for review.", icon="🚨" if n else "✅")
        show = out.assign(value=out["Quantity"] * out["UnitPrice"],
                          status=out["flagged"].map({True: "🚨 check", False: "✅ ok"}))
        show = show[["status", "StockCode", "Quantity", "UnitPrice", "value", "usual_qty", "usual_price",
                     "anomaly_score", "reason"]].rename(columns={
            "status": "Status", "StockCode": "Stock code", "UnitPrice": "Unit price", "value": "Line value",
            "usual_qty": "Usual qty", "usual_price": "Usual price", "anomaly_score": "Score", "reason": "Reason"})
        st.dataframe(show.style.format({"Unit price": "£{:,.2f}", "Line value": "£{:,.2f}", "Usual qty": "{:,.0f}",
                                        "Usual price": "£{:,.2f}", "Score": "{:.2f}"}, na_rep="new product"),
                     hide_index=True, width="stretch")
        st.download_button("Download scored lines (CSV)", out.to_csv(index=False).encode("utf-8"),
                           "scored_order_lines.csv", "text/csv")
