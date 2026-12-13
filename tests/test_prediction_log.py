"""Tests for the prediction log (Module 10A) and the logged prediction service (Module 10B)."""

import numpy as np
import pandas as pd
import pytest

from src.live import prediction_log as LOG
from src.live import service


def test_log_and_read_back():
    LOG.log_prediction("sales", "api", {"days": 3}, {"total": 1.5}, 12.0)
    LOG.log_prediction("anomaly", "stream", {"lines": 2}, {"flagged": 1}, 3.0)
    rec = LOG.recent(10)
    assert list(rec["model"]) == ["anomaly", "sales"]                  # newest first
    assert rec["created_at"].dtype.kind == "M"
    only_sales = LOG.recent(10, model="sales")
    assert len(only_sales) == 1 and only_sales["inputs"].iloc[0] == '{"days": 3}'


def test_summary_counts_per_model_and_source():
    for latency in (10, 20):
        LOG.log_prediction("segment", "dashboard", {}, {}, latency)
    LOG.log_prediction("segment", "api", {}, {}, 5)
    s = LOG.summary().set_index("source")
    assert s.loc["dashboard", "predictions"] == 2
    assert s.loc["dashboard", "avg_latency_ms"] == pytest.approx(15)
    assert s.loc["api", "predictions"] == 1


def test_numpy_and_pandas_values_are_stored():
    LOG.log_prediction("demand", "cli", {"n": np.int64(3), "x": np.float64(np.nan)},
                       {"when": pd.Timestamp("2011-12-09"), "ok": np.bool_(True)}, 1.0)
    assert '"2011-12-09T00:00:00"' in LOG.recent(1)["outputs"].iloc[0]


def test_rejects_unknown_model_or_source():
    with pytest.raises(ValueError):
        LOG.log_prediction("weather", "api", {}, {}, 1)
    with pytest.raises(ValueError):
        LOG.log_prediction("sales", "email", {}, {}, 1)


def test_clear_empties_the_log():
    LOG.log_prediction("sales", "api", {}, {}, 1)
    LOG.clear()
    assert LOG.recent(10).empty and LOG.summary().empty


def test_service_logs_every_call_with_its_source(monkeypatch):
    monkeypatch.setattr(service.predict, "segment_for",
                        lambda r, f, m: {"cluster": 0, "segment": "Champions", "action": "Reward"})
    out = service.profile_segment(5, 10, 3000, source="dashboard")
    assert out["segment"] == "Champions"
    rec = LOG.recent(1).iloc[0]
    assert (rec["model"], rec["source"]) == ("segment", "dashboard")
    assert rec["latency_ms"] >= 0


def test_service_still_answers_when_the_log_fails(monkeypatch):
    monkeypatch.setattr(service.predict, "segment_for", lambda r, f, m: {"segment": "Hibernating"})

    def broken(*args, **kwargs):
        raise OSError("disk full")

    monkeypatch.setattr(LOG, "log_prediction", broken)
    with pytest.warns(RuntimeWarning, match="not logged"):
        assert service.profile_segment(300, 1, 20)["segment"] == "Hibernating"


def test_service_does_not_log_failed_predictions(monkeypatch):
    def missing(customer_id):
        raise KeyError("Customer 1 not found")

    monkeypatch.setattr(service.predict, "customer_segment", missing)
    with pytest.raises(KeyError):
        service.customer_segment(1)
    assert LOG.recent(5).empty
