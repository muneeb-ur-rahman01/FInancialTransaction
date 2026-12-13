"""Live Transaction Monitor: a real trading day replayed as a live stream, scored by the models as it arrives."""

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from components import charts as C
from components import data as D
from components import ui
from src.live import stream

ui.page("Live Transaction Monitor",
        "A real trading day from the test period, replayed as a live stream. Every order is scored by the "
        "trained models the moment it arrives.", "📡")

D.require(stream.TEST_PREDICTIONS_FILE, "sales")
D.require(D.CLEAN_DATA_FILE, "clean")
ss = st.session_state
days = list(stream.replay_days())
data_end = stream.transactions()["InvoiceDate"].max()
partial_day = data_end.normalize()            # the dataset stops mid-day on its last day


def day_label(d):
    return f"{d:%a %d %b %Y}" + (f" · partial (data ends {data_end:%H:%M})" if d == partial_day else "")


# --------------------------------------------------------------------------
# Controls
# --------------------------------------------------------------------------
c1, c2, c3, c4, c5 = st.columns([2.2, 1.6, 1, 1, 1], vertical_alignment="bottom")
day = c1.selectbox("Trading day to replay", days, index=1 if days[0] == partial_day else 0, format_func=day_label,
                   help="Only test-period days: the sales model forecast them without seeing them.")
speed = c2.select_slider("Speed (business minutes / second)", [5, 10, 15, 30, 60], value=15)
start = c3.button("▶ Start" if not ss.get("live_running") else "⏸ Pause", width="stretch", type="primary")
step = c4.button("⏭ Step", width="stretch", help="Advance one step while paused")
reset = c5.button("↺ Reset", width="stretch")


def new_session(d):
    ss["live_day"] = d
    ss["live_replay"] = stream.TransactionReplay(d)
    ss["live_monitor"] = stream.LiveMonitor.for_day(d)
    ss["live_running"] = False


if reset or ss.get("live_day") != day or "live_monitor" not in ss:
    new_session(day)
if start:
    ss["live_running"] = not ss["live_running"]
    st.rerun()


def tick():
    replay, monitor = ss["live_replay"], ss["live_monitor"]
    if replay.done:
        return
    batch = replay.advance(speed)
    monitor.process(batch, replay.clock)


if step and not ss["live_running"]:
    tick()


# --------------------------------------------------------------------------
# Live view (a fragment: only this part re-runs every second)
# --------------------------------------------------------------------------
@st.fragment(run_every=1.0 if ss["live_running"] else None)
def live_view():
    replay, monitor = ss["live_replay"], ss["live_monitor"]
    if ss["live_running"]:
        tick()
        if replay.done:
            ss["live_running"] = False
            st.rerun()                      # full rerun: stops the timer and resets the Start button
    finished = replay.done
    s = monitor.snapshot(replay.clock, finished=finished)

    status = "🔴 LIVE" if ss["live_running"] else ("✅ Replay complete" if finished else "⏸ Paused")
    st.markdown(f"#### {status} &nbsp;·&nbsp; {replay.clock:%A %d %b %Y, %H:%M}")
    st.progress(replay.progress, text=f"{monitor.lines:,} of {len(replay.lines):,} order lines received "
                                     f"· typically {s['share_done']:.0%} of a day's sales are in by now")

    gap = s["net_sales"] - s["expected_so_far"]
    ui.kpi_row([
        ("Net sales so far", ui.money(s["net_sales"]), "Product sales minus returns received so far today."),
        ("vs expected by now", f"{'+' if gap >= 0 else '−'}{ui.money(abs(gap))}",
         "Sales so far minus (day-ahead forecast × usual share of the day done by this time)."),
        ("Orders · customers", f"{s['orders']:,} · {s['customers']:,}", "Distinct sale invoices and known customers."),
        ("Anomaly alerts", f"{s['alerts']:,}", "Order lines the detector flagged for review."),
        ("End-of-day nowcast", ui.money(s["nowcast"]),
         f"Live estimate of today's total. Day-ahead forecast was {ui.money(s['forecast'])}."),
    ])

    # cumulative sales vs the expected path
    prof = monitor.profile
    slots = pd.date_range(replay.opening, replay.closing.ceil("15min"), freq="15min")
    expected = [monitor.forecast * stream.share_done_at(prof, t) for t in slots]
    tl = pd.DataFrame(monitor.timeline)
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=slots, y=expected, name="Expected path (day-ahead forecast)", mode="lines",
                             line=dict(color=C.GREY, dash="dash", width=1.5),
                             hovertemplate="Expected by %{x|%H:%M}: £%{y:,.0f}<extra></extra>"))
    if len(tl):
        fig.add_trace(go.Scatter(x=tl["clock"], y=tl["net_sales"], name="Actual net sales (live)", mode="lines",
                                 line=dict(color=C.BLUE, width=3), fill="tozeroy", fillcolor="rgba(57,135,229,0.12)",
                                 hovertemplate="%{x|%H:%M}: £%{y:,.0f}<extra></extra>"))
        fig.add_trace(go.Scatter(x=tl["clock"], y=tl["nowcast"], name="End-of-day nowcast", mode="lines",
                                 line=dict(color=C.ORANGE, width=2),
                                 hovertemplate="Nowcast at %{x|%H:%M}: £%{y:,.0f}<extra></extra>"))
    fig.add_hline(y=monitor.forecast, line_dash="dot", line_color=C.GREY, line_width=1,
                  annotation_text=f"Day-ahead forecast {ui.money(monitor.forecast)}", annotation_position="top left")
    C.style(fig, height=360, money_y=True)
    fig.update_xaxes(range=[slots[0], slots[-1]], tickformat="%H:%M")
    st.plotly_chart(fig, width="stretch", key="live_chart")

    if finished and monitor.day == partial_day:
        st.warning(f"**End of the data.** The dataset stops at {data_end:%H:%M} on this day, so the day is "
                   f"incomplete and can't be compared with the full-day forecast. {len(monitor.alerts)} order lines "
                   "were flagged for review.", icon="⏹️")
    elif finished:
        err_f = monitor.forecast - monitor.actual_total
        st.success(f"**Day complete.** Actual net sales {ui.money(monitor.net_sales)}. The day-ahead forecast was "
                   f"{ui.money(monitor.forecast)} ({'+' if err_f >= 0 else '−'}{ui.money(abs(err_f))}). "
                   f"{len(monitor.alerts)} order lines were flagged for review.", icon="✅")

    left, right = st.columns([3, 2])
    with left:
        st.subheader("Live order feed")
        feed = pd.DataFrame(monitor.feed[:25])
        if feed.empty:
            st.caption("Waiting for the first order... press **Start** or **Step**.")
        else:
            feed["flag"] = feed["flagged_lines"].map(lambda n: f"🚨 {n}" if n else "")
            st.dataframe(feed[["time", "invoice", "type", "customer", "country", "lines", "value", "segment", "flag"]]
                         .rename(columns=str.capitalize).style.format({"Time": "{:%H:%M}", "Value": "£{:,.2f}"}),
                         hide_index=True, width="stretch", height=380)
    with right:
        st.subheader(f"Alerts ({len(monitor.alerts)})")
        if not monitor.alerts:
            st.caption("No suspicious order lines yet.")
        for a in reversed(monitor.alerts[-6:]):
            st.error(f"**{a['time']:%H:%M} · invoice {a['invoice']}** — {a['product'].title()}  \n"
                     f"{a['quantity']:,} × £{a['unit_price']:,.2f} = **£{a['line_value']:,.0f}**  \n{a['reason']}",
                     icon="🚨")
        if monitor.segment_counts:
            st.subheader("Who is buying today")
            seg = pd.Series(monitor.segment_counts).sort_values(ascending=False)
            fig = C.hbar(seg.index, seg.values, money=False, height=60 + 38 * len(seg))
            fig.update_xaxes(range=[0, seg.max() * 1.18])          # room for the value labels
            st.plotly_chart(fig, width="stretch", key="live_segments")


live_view()

# --------------------------------------------------------------------------
# How good is the nowcast? (all 48 test days)
# --------------------------------------------------------------------------
st.divider()
st.subheader("How accurate is the live nowcast?")
if stream.NOWCAST_REPORT.exists():
    rep = D.load_report(stream.NOWCAST_REPORT.name, "live")
    summ = pd.DataFrame(rep["summary"])
    left, right = st.columns([3, 2])
    with left:
        colors = [C.GREY] + [C.ORANGE] * (len(summ) - 1)
        fig = go.Figure(go.Bar(x=summ["estimate"], y=summ["MAE"], marker_color=colors,
                               text=[f"£{v:,.0f}" for v in summ["MAE"]], textposition="outside", cliponaxis=False,
                               hovertemplate="%{x}<br>MAE £%{y:,.0f}<extra></extra>"))
        C.style(fig, height=320, money_y=True, legend=False)
        st.plotly_chart(fig, width="stretch")
    with right:
        st.markdown(f"Mean absolute error of the end-of-day estimate over **{rep['days']} test-period days** "
                    f"({rep['period'][0]} to {rep['period'][1]}).")
        st.dataframe(summ.rename(columns={"estimate": "Estimate", "improvement_vs_forecast": "vs forecast"})
                     .style.format({"MAE": "£{:,.0f}", "vs forecast": "{:+.0%}"}), hide_index=True, width="stretch")
        ui.note("Early in the day too little has happened, so the forecast is still the better guess. "
                "By the afternoon the sales so far carry most of the information.")
else:
    st.caption("Run `python -m src.live.stream` to score the nowcast on every test-period day.")

with st.expander("How the live monitor works"):
    st.markdown(
        "1. **Replay.** The chosen day's real order lines are released in time order, a few business minutes "
        "per second.\n"
        "2. **Anomaly detector.** Every new sale line is scored by the saved detector; lines above its alert "
        "threshold appear under *Alerts*.\n"
        "3. **Customer segments.** Each order is tagged with the buyer's segment (snapshot of 10 Dec 2011) and "
        "its recommended action.\n"
        "4. **Sales forecaster.** The champion model's day-ahead forecast for this day, made without seeing it, "
        "sets the expected path: forecast × the usual share of sales done by each time of day (learned only "
        "from earlier days).\n"
        "5. **Nowcast.** `sales so far + (1 − share of the day done) × day-ahead forecast`: what is already in, "
        "plus the forecast for the part of the day still to come. It starts at the forecast and ends at the "
        "actual total.\n\n"
        "Every scoring call is written to the prediction log (source `stream`), see **Prediction Monitoring**."
    )
