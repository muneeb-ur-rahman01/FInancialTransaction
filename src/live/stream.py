"""
Module 10C - Live transaction stream
====================================
Replays a real trading day from the test period as if it were happening now. Order lines arrive
in time order, and every batch goes through the trained models the moment it arrives:

  * anomaly detector  -> each new order line is scored; suspicious lines raise an alert
  * customer segments -> each order is tagged with the buyer's segment and recommended action
  * sales forecaster  -> the model's day-ahead forecast for the day is the starting expectation
  * intraday nowcast  -> a live end-of-day estimate that blends the forecast with the sales so far

The nowcast
-----------
From days BEFORE the replayed day only (no look-ahead), we learn which share of a day's net sales
is usually in by each time of day (e.g. 47% by 12:30). The end-of-day estimate is then what has
already been sold plus the model's forecast for the part of the day still to come:

    nowcast = sales_so_far + (1 - share_done) * day_ahead_forecast

At opening it equals the model's forecast; at closing it equals the actual total.

Only test-period days are offered for replay: their day-ahead forecasts were made by the champion
model without seeing that day, so the comparison is honest.

  replay_days()                          days that can be replayed
  TransactionReplay(day).advance(m)      the next m minutes of order lines
  LiveMonitor(day).process(lines, clock) score a batch, update totals, alerts and the feed
"""

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from src.analysis.eda import revenue_lines
from src.models import predict
from src.utils.paths import CLEAN_DATA_FILE, MODEL_REPORTS_DIR

TEST_PREDICTIONS_FILE = MODEL_REPORTS_DIR / "sales_forecasting_test_predictions.csv"
FEED_SIZE = 200


# --------------------------------------------------------------------------
# Data for the replay
# --------------------------------------------------------------------------
_TRANSACTIONS = None


def transactions():
    """Revenue lines (product sales + product returns): the lines that make up net sales."""
    global _TRANSACTIONS
    if _TRANSACTIONS is None:
        predict._require(CLEAN_DATA_FILE, "python -m src.data_processing.cleaning")
        _TRANSACTIONS = revenue_lines(pd.read_parquet(CLEAN_DATA_FILE)).sort_values(["InvoiceDate", "RowID"])
    return _TRANSACTIONS


def day_ahead_forecasts():
    """Champion's one-day-ahead forecast and the actual net sales for every test-period day."""
    predict._require(TEST_PREDICTIONS_FILE, "python -m src.models.sales_forecasting")
    preds = pd.read_csv(TEST_PREDICTIONS_FILE, index_col=0, parse_dates=True)
    bundle = predict.load_bundle("sales")
    col = f"{bundle['model_family']} ({bundle['model_name']})"
    return pd.DataFrame({"forecast": preds[col], "actual": preds["actual"]})


def replay_days():
    """Test-period trading days, newest first."""
    return day_ahead_forecasts().index.sort_values(ascending=False)


def intraday_profile(lines, before_day):
    """Cumulative share of a day's net sales by time of day, learned from days before `before_day`.

    Returns a Series indexed by minute-of-day (0 .. 1439) -> share of net sales time-stamped at or
    before that minute. Lines are time-stamped to the minute, so this matches what the replay has
    delivered when its clock shows that minute.
    """
    past = lines[lines["InvoiceDate"] < pd.Timestamp(before_day).normalize()]
    if past.empty:
        raise ValueError("no history before this day to learn the intraday profile from")
    minute = past["InvoiceDate"].dt.hour * 60 + past["InvoiceDate"].dt.minute
    by_minute = past.groupby(minute)["TotalAmount"].sum()
    by_minute = by_minute.reindex(range(24 * 60), fill_value=0.0).clip(lower=0)
    return (by_minute.cumsum() / by_minute.sum()).rename("share_done")


def nowcast(sales_so_far, share_done, forecast):
    """End-of-day estimate: sales already in + forecast for the share of the day still to come."""
    return sales_so_far + (1 - share_done) * forecast


def share_done_at(profile, clock):
    return float(profile.iloc[clock.hour * 60 + clock.minute])


# --------------------------------------------------------------------------
# Replay
# --------------------------------------------------------------------------
class TransactionReplay:
    """Delivers one day's order lines in time order, a few business minutes at a time."""

    def __init__(self, day, lines=None):
        lines = transactions() if lines is None else lines
        self.day = pd.Timestamp(day).normalize()
        today = lines["InvoiceDate"].dt.normalize() == self.day
        self.lines = lines[today].sort_values(["InvoiceDate", "RowID"]).reset_index(drop=True)
        if self.lines.empty:
            raise ValueError(f"no transactions on {self.day:%Y-%m-%d}")
        # a round time strictly before the first line, so nothing has arrived yet at opening
        self.opening = (self.lines["InvoiceDate"].iloc[0] - pd.Timedelta(minutes=1)).floor("15min")
        self.closing = self.lines["InvoiceDate"].iloc[-1]
        self.clock = self.opening
        self._next = 0

    @property
    def done(self):
        return self._next >= len(self.lines)

    @property
    def progress(self):
        return self._next / len(self.lines)

    def advance(self, minutes):
        """Move the clock forward and return the lines time-stamped up to (and including) the new time."""
        if minutes <= 0:
            raise ValueError("minutes must be positive")
        self.clock = min(self.clock + pd.Timedelta(minutes=minutes), self.closing)
        end = int(self.lines["InvoiceDate"].searchsorted(self.clock, side="right"))
        if self.done:
            return self.lines.iloc[0:0]
        batch = self.lines.iloc[self._next:end]
        self._next = end
        return batch


# --------------------------------------------------------------------------
# Live monitor: everything the models say about the stream so far
# --------------------------------------------------------------------------
@dataclass
class LiveMonitor:
    day: pd.Timestamp
    forecast: float
    profile: pd.Series
    actual_total: float = np.nan                    # known only after the day; shown at the end
    net_sales: float = 0.0
    gross_sales: float = 0.0
    returns: float = 0.0
    lines: int = 0
    orders: set = field(default_factory=set)
    customers: set = field(default_factory=set)
    alerts: list = field(default_factory=list)
    feed: list = field(default_factory=list)
    timeline: list = field(default_factory=list)
    segment_counts: dict = field(default_factory=dict)

    @classmethod
    def for_day(cls, day, lines=None):
        lines = transactions() if lines is None else lines
        day = pd.Timestamp(day).normalize()
        f = day_ahead_forecasts()
        if day not in f.index:
            raise ValueError(f"{day:%Y-%m-%d} is not a test-period day; choose one of replay_days()")
        return cls(day=day, forecast=float(f.loc[day, "forecast"]), profile=intraday_profile(lines, day),
                   actual_total=float(f.loc[day, "actual"]))

    # ---- live numbers ----------------------------------------------------
    def share_done(self, clock):
        return share_done_at(self.profile, clock)

    def nowcast(self, clock, finished=False):
        if finished:
            return self.net_sales
        return nowcast(self.net_sales, self.share_done(clock), self.forecast)

    def snapshot(self, clock, finished=False):
        return {
            "clock": clock, "net_sales": self.net_sales, "gross_sales": self.gross_sales, "returns": self.returns,
            "orders": len(self.orders), "customers": len(self.customers), "lines": self.lines,
            "alerts": len(self.alerts), "forecast": self.forecast,
            "expected_so_far": self.forecast * self.share_done(clock),
            "nowcast": self.nowcast(clock, finished), "share_done": 1.0 if finished else self.share_done(clock),
        }

    # ---- processing one batch --------------------------------------------
    def process(self, batch, clock, score=None, segment=None):
        """Score a batch of new lines, update every total and return the new alerts.

        score:   callable(lines DataFrame) -> scored DataFrame (default: prediction service, source "stream")
        segment: callable(customer_id) -> dict (default: saved customer segments)
        """
        new_alerts = []
        if len(batch):
            sales = batch[batch["TransactionType"] == "sale"]
            flags = pd.Series(False, index=batch.index)
            reasons = pd.Series("", index=batch.index)
            if len(sales):
                scored = (score or _default_score)(sales[["InvoiceNo", "StockCode", "Quantity", "UnitPrice",
                                                          "InvoiceDate", "Country", "CustomerID"]])
                scored.index = sales.index
                flags.loc[sales.index] = scored["flagged"].to_numpy()
                reasons.loc[sales.index] = scored["reason"].to_numpy()
                for idx in scored.index[scored["flagged"]]:
                    r, s = batch.loc[idx], scored.loc[idx]
                    alert = {"time": r["InvoiceDate"], "invoice": r["InvoiceNo"], "stock_code": r["StockCode"],
                             "product": r["ProductName"], "quantity": int(r["Quantity"]),
                             "unit_price": float(r["UnitPrice"]), "line_value": float(r["TotalAmount"]),
                             "score": float(s["anomaly_score"]), "reason": s["reason"]}
                    new_alerts.append(alert)
            self.alerts.extend(new_alerts)
            self._update_totals(batch)
            self._update_feed(batch, flags, segment or _default_segment)
        self.timeline.append({"clock": clock, "net_sales": self.net_sales,
                              "expected": self.forecast * self.share_done(clock), "nowcast": self.nowcast(clock)})
        return new_alerts

    def _update_totals(self, batch):
        amount = batch["TotalAmount"]
        self.net_sales += float(amount.sum())
        self.gross_sales += float(amount[amount > 0].sum())
        self.returns += float(-amount[amount < 0].sum())
        self.lines += len(batch)
        sales = batch[batch["TransactionType"] == "sale"]
        self.orders.update(sales["InvoiceNo"].astype(str))
        self.customers.update(int(c) for c in sales["CustomerID"].dropna())

    def _update_feed(self, batch, flags, segment):
        for invoice, part in batch.groupby("InvoiceNo", sort=False):
            cid = part["CustomerID"].iloc[0]
            seg = {"segment": "Guest (no customer ID)", "action": ""}
            if pd.notna(cid):
                try:
                    seg = segment(int(cid))
                except KeyError:
                    seg = {"segment": "Not yet segmented", "action": "First order: send the onboarding offer."}
            kind = "return" if (part["TransactionType"] == "cancellation").all() else "order"
            if kind == "order":
                name = seg["segment"].split(" (")[0]
                self.segment_counts[name] = self.segment_counts.get(name, 0) + 1
            self.feed.insert(0, {
                "time": part["InvoiceDate"].iloc[0], "invoice": str(invoice), "type": kind,
                "customer": "guest" if pd.isna(cid) else str(int(cid)), "country": str(part["Country"].iloc[0]),
                "lines": len(part), "value": float(part["TotalAmount"].sum()),
                "flagged_lines": int(flags.loc[part.index].sum()), "segment": seg["segment"], "action": seg["action"],
            })
        del self.feed[FEED_SIZE:]


# --------------------------------------------------------------------------
# How good is the nowcast? Scored on every test-period day
# --------------------------------------------------------------------------
NOWCAST_CHECKPOINTS = ("10:00", "12:00", "14:00", "16:00")
NOWCAST_REPORT = MODEL_REPORTS_DIR / "live_nowcast_evaluation.json"


def evaluate_nowcast(lines=None, checkpoints=NOWCAST_CHECKPOINTS):
    """Error of the end-of-day estimate at each checkpoint, over every test-period day.

    Compares the day-ahead forecast (known at opening) with the nowcast made at each checkpoint,
    both against the actual net sales. Returns (per_day DataFrame, summary DataFrame).
    """
    lines = transactions() if lines is None else lines
    f = day_ahead_forecasts()
    rows = []
    for day, (forecast, actual) in f[["forecast", "actual"]].iterrows():
        today = lines[lines["InvoiceDate"].dt.normalize() == day]
        if today.empty:
            continue
        profile = intraday_profile(lines, day)
        row = {"date": day, "actual": actual, "day_ahead_forecast": forecast}
        for cp in checkpoints:
            clock = day + pd.Timedelta(cp + ":00")
            so_far = float(today.loc[today["InvoiceDate"] <= clock, "TotalAmount"].sum())
            share = share_done_at(profile, clock)
            row[f"nowcast_{cp}"] = nowcast(so_far, share, forecast)
        rows.append(row)
    per_day = pd.DataFrame(rows).set_index("date")
    summary = [{"estimate": "Day-ahead forecast (at opening)", "MAE": (per_day["day_ahead_forecast"] - per_day["actual"]).abs().mean()}]
    for cp in checkpoints:
        summary.append({"estimate": f"Nowcast at {cp}", "MAE": (per_day[f"nowcast_{cp}"] - per_day["actual"]).abs().mean()})
    summary = pd.DataFrame(summary)
    base = summary["MAE"].iloc[0]
    summary["improvement_vs_forecast"] = 1 - summary["MAE"] / base
    return per_day, summary


def main():
    import json

    per_day, summary = evaluate_nowcast()
    print(f"Live nowcast vs day-ahead forecast over {len(per_day)} test-period days\n")
    for r in summary.itertuples():
        print(f"  {r.estimate:<34} MAE £{r.MAE:>8,.0f}   {r.improvement_vs_forecast:+.0%}")
    NOWCAST_REPORT.write_text(json.dumps({
        "days": len(per_day), "period": [f"{per_day.index.min():%Y-%m-%d}", f"{per_day.index.max():%Y-%m-%d}"],
        "checkpoints": list(NOWCAST_CHECKPOINTS), "summary": summary.to_dict(orient="records"),
        "per_day": per_day.reset_index().assign(date=lambda d: d["date"].dt.strftime("%Y-%m-%d")).to_dict(orient="records"),
    }, indent=2), encoding="utf-8")
    print(f"\nSaved -> {NOWCAST_REPORT.relative_to(MODEL_REPORTS_DIR.parents[1])}")


def _default_score(lines):
    from src.live import service

    return service.anomaly(lines, source="stream")


def _default_segment(customer_id):
    return predict.customer_segment(customer_id)


if __name__ == "__main__":
    main()
