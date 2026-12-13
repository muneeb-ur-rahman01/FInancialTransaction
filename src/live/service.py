"""
Module 10B - Prediction service
===============================
A thin layer over Module 9 (src/models/predict.py): each call runs the same prediction function,
measures how long it took and writes it to the prediction log (Module 10A) with the channel that
asked for it ("api", "dashboard", "cli" or "stream").

The API, the dashboard pages and the live stream all call these functions, so every prediction
made anywhere in the system shows up in one place.

A failure to write the log never blocks a prediction; it is reported as a warning instead.
"""

import time
import warnings

import pandas as pd

from src.live import prediction_log
from src.models import predict

MAX_LOGGED_ROWS = 20          # big outputs (2,000+ products) are logged as a short preview


def _preview(frame):
    rows = frame.head(MAX_LOGGED_ROWS).to_dict(orient="records")
    return {"rows": len(frame), "preview": rows}


def _run(model, source, inputs, func, summarise):
    t0 = time.perf_counter()
    result = func()
    latency_ms = (time.perf_counter() - t0) * 1000
    try:
        prediction_log.log_prediction(model, source, inputs, summarise(result), latency_ms)
    except Exception as e:  # noqa: BLE001 - logging must never break a prediction
        warnings.warn(f"prediction not logged: {e}", RuntimeWarning, stacklevel=3)
    return result


def sales(days=12, source="api"):
    """Next `days` trading days of net sales -> DataFrame(date, weekday, forecast, low_80, high_80)."""
    return _run("sales", source, {"days": days}, lambda: predict.forecast_sales(days),
                lambda f: {"days": len(f), "total": float(f["forecast"].sum()),
                           "first_day": f["date"].iloc[0], "last_day": f["date"].iloc[-1]})


def demand(top=None, codes=None, source="api"):
    """Next week's units per product -> DataFrame(StockCode, product, week, forecast, ...)."""
    return _run("demand", source, {"top": top, "codes": codes},
                lambda: predict.forecast_demand(top=top, codes=codes), _preview)


def customer_segment(customer_id, source="api"):
    """Segment, lapsing flag and recommended action for an existing customer -> dict."""
    return _run("segment", source, {"customer_id": int(customer_id)},
                lambda: predict.customer_segment(customer_id), dict)


def profile_segment(recency_days, frequency, monetary, source="api"):
    """Segment for any RFM profile ('what-if') -> dict."""
    inputs = {"recency_days": recency_days, "frequency": frequency, "monetary": monetary}
    return _run("segment", source, inputs, lambda: predict.segment_for(recency_days, frequency, monetary), dict)


def anomaly(lines, source="api"):
    """Score order lines -> input + anomaly_score, flagged, usual_qty, usual_price, reason."""
    lines = pd.DataFrame(lines)
    inputs = {"lines": len(lines),
              "preview": lines.head(MAX_LOGGED_ROWS)[["StockCode", "Quantity", "UnitPrice"]].to_dict(orient="records")}

    def summarise(out):
        flagged = out[out["flagged"]]
        return {"lines": len(out), "flagged": len(flagged),
                "flagged_lines": flagged.head(MAX_LOGGED_ROWS)[["StockCode", "Quantity", "UnitPrice", "reason"]]
                .to_dict(orient="records")}

    return _run("anomaly", source, inputs, lambda: predict.score_lines(lines), summarise)
