"""Tests for the live transaction stream (Module 10C) on small synthetic days with known answers."""

import numpy as np
import pandas as pd
import pytest

from src.live import stream as S


def make_lines():
    """Three trading days. Each day: 09:00 order £100, 12:00 order £300 (+ a £-50 return), 15:00 order £100."""
    rows, rid = [], 0
    for day in ("2011-12-05", "2011-12-06", "2011-12-07"):
        for t, inv, amount, kind, cust in [("09:00", "A", 100, "sale", 1), ("12:00", "B", 300, "sale", 2),
                                           ("12:00", "C", -50, "cancellation", 2), ("15:00", "D", 100, "sale", np.nan)]:
            rid += 1
            qty = 10 if kind == "sale" else -5
            rows.append({"RowID": rid, "InvoiceNo": f"{day[-2:]}{inv}", "StockCode": "X1", "ProductName": "THING",
                         "Quantity": qty, "UnitPrice": abs(amount / qty), "TotalAmount": float(amount),
                         "InvoiceDate": pd.Timestamp(f"{day} {t}"), "TransactionType": kind,
                         "CustomerID": cust, "Country": "United Kingdom"})
    df = pd.DataFrame(rows)
    df["CustomerID"] = df["CustomerID"].astype("Int64")
    return df


def fake_score(lines):
    """Flags any line over £250."""
    value = lines["Quantity"] * lines["UnitPrice"]
    return lines.assign(anomaly_score=value, flagged=value > 250, reason=np.where(value > 250, "big", "looks normal"))


def fake_segment(customer_id):
    if customer_id == 2:
        raise KeyError("unknown")
    return {"segment": "Champions", "action": "Reward"}


def test_nowcast_formula():
    assert S.nowcast(0, 0.0, 1000) == 1000          # opening: the forecast
    assert S.nowcast(700, 1.0, 1000) == 700         # closing: the actual
    assert S.nowcast(300, 0.5, 1000) == 800         # half-way: sold so far + half the forecast


def test_intraday_profile_uses_only_earlier_days():
    lines = make_lines()
    profile = S.intraday_profile(lines, "2011-12-07")
    changed = lines.copy()
    changed.loc[changed["InvoiceDate"] >= "2011-12-07", "TotalAmount"] *= 100     # the replayed day itself
    pd.testing.assert_series_equal(profile, S.intraday_profile(changed, "2011-12-07"))
    # per day: 100 by 09:00, 350 by 12:00, 450 by 15:00
    assert S.share_done_at(profile, pd.Timestamp("2011-12-07 08:59")) == 0
    assert S.share_done_at(profile, pd.Timestamp("2011-12-07 09:00")) == pytest.approx(100 / 450)
    assert S.share_done_at(profile, pd.Timestamp("2011-12-07 12:10")) == pytest.approx(350 / 450)
    assert S.share_done_at(profile, pd.Timestamp("2011-12-07 23:59")) == pytest.approx(1)
    assert profile.is_monotonic_increasing


def test_profile_needs_history():
    with pytest.raises(ValueError):
        S.intraday_profile(make_lines(), "2011-12-05")


def test_replay_delivers_every_line_once_in_time_order():
    replay = S.TransactionReplay("2011-12-06", make_lines())
    got = []
    while not replay.done:
        batch = replay.advance(45)
        assert (batch["InvoiceDate"] <= replay.clock).all()
        got.append(batch)
    got = pd.concat(got)
    assert len(got) == 4 and got["InvoiceDate"].is_monotonic_increasing
    assert replay.opening == pd.Timestamp("2011-12-06 08:45")      # before the first line
    assert replay.clock == pd.Timestamp("2011-12-06 15:00") and replay.progress == 1
    assert replay.advance(30).empty


def test_replay_rejects_empty_days_and_bad_steps():
    with pytest.raises(ValueError):
        S.TransactionReplay("2011-12-25", make_lines())
    with pytest.raises(ValueError):
        S.TransactionReplay("2011-12-06", make_lines()).advance(0)


def test_monitor_totals_alerts_feed_and_nowcast():
    lines = make_lines()
    day = pd.Timestamp("2011-12-07")
    mon = S.LiveMonitor(day=day, forecast=1000.0, profile=S.intraday_profile(lines, day))
    replay = S.TransactionReplay(day, lines)
    assert mon.nowcast(replay.clock) == 1000                         # before anything arrives

    assert len(replay.advance(15)) == 1                              # 09:00 arrives
    replay.advance(60 * 3)                                           # 12:00 arrives
    mon.process(replay.lines.iloc[:3], replay.clock, score=fake_score, segment=fake_segment)
    assert mon.net_sales == 350 and mon.gross_sales == 400 and mon.returns == 50
    assert len(mon.alerts) == 1 and mon.alerts[0]["line_value"] == 300
    assert mon.nowcast(replay.clock) == pytest.approx(350 + (1 - 350 / 450) * 1000)

    mon.process(replay.lines.iloc[3:], replay.lines["InvoiceDate"].iloc[-1], score=fake_score, segment=fake_segment)
    final = mon.snapshot(replay.closing, finished=True)
    assert final["net_sales"] == final["nowcast"] == 450
    assert final["orders"] == 3 and final["customers"] == 2
    kinds = {e["invoice"]: (e["type"], e["segment"]) for e in mon.feed}
    assert kinds["07A"] == ("order", "Champions")
    assert kinds["07B"] == ("order", "Not yet segmented")           # customer missing from the snapshot
    assert kinds["07C"][0] == "return"
    assert kinds["07D"] == ("order", "Guest (no customer ID)")
    assert mon.feed[0]["invoice"] == "07D"                           # newest first
    assert len(mon.timeline) == 2


def test_empty_batch_only_moves_the_timeline():
    lines = make_lines()
    day = pd.Timestamp("2011-12-07")
    mon = S.LiveMonitor(day=day, forecast=500.0, profile=S.intraday_profile(lines, day))
    assert mon.process(lines.iloc[0:0], pd.Timestamp("2011-12-07 08:30"), score=fake_score) == []
    assert mon.net_sales == 0 and mon.timeline[-1]["nowcast"] == 500
