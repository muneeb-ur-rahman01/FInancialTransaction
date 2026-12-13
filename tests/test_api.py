"""Tests for the REST API (Module 11).

Validation and security tests run anywhere; the prediction tests need the trained models and are
skipped until `python main.py pipeline` has run.
"""

from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from src.api.app import app
from src.live import prediction_log

ROOT = Path(__file__).resolve().parents[1]
MODELS = [ROOT / "artifacts/models" / f for f in ("sales_forecaster.joblib", "demand_forecaster.joblib",
                                                  "customer_segmentation.joblib", "anomaly_detector.joblib")]
needs_models = pytest.mark.skipif(not all(p.exists() for p in MODELS), reason="run the pipeline first")

client = TestClient(app)


# ---- validation (no models needed: requests are rejected before any prediction) ----
@pytest.mark.parametrize("body", [{"days": 0}, {"days": 25}, {"days": "many"}])
def test_sales_rejects_bad_horizon(body):
    assert client.post("/predict/sales", json=body).status_code == 422


@pytest.mark.parametrize("line", [{"stock_code": "85123A", "quantity": 0, "unit_price": 2.55},
                                  {"stock_code": "85123A", "quantity": 5, "unit_price": -1},
                                  {"stock_code": "", "quantity": 5, "unit_price": 2.55}])
def test_anomaly_rejects_bad_lines(line):
    assert client.post("/predict/anomaly", json={"lines": [line]}).status_code == 422


def test_anomaly_rejects_empty_and_oversized_batches():
    assert client.post("/predict/anomaly", json={"lines": []}).status_code == 422
    line = {"stock_code": "X", "quantity": 1, "unit_price": 1.0}
    assert client.post("/predict/anomaly", json={"lines": [line] * 1001}).status_code == 422


def test_profile_rejects_impossible_values():
    assert client.post("/predict/segment", json={"recency_days": -1, "frequency": 1, "monetary": 10}).status_code == 422
    assert client.post("/predict/segment", json={"recency_days": 1, "frequency": 0, "monetary": 10}).status_code == 422


def test_api_key_is_enforced_when_configured(monkeypatch):
    monkeypatch.setenv("FT_API_KEY", "secret")
    assert client.get("/predictions/stats").status_code == 401
    assert client.get("/predictions/stats", headers={"X-API-Key": "wrong"}).status_code == 401
    assert client.get("/predictions/stats", headers={"X-API-Key": "secret"}).status_code == 200
    assert client.get("/health").status_code == 200                  # health stays open for monitoring


def test_openapi_documents_every_endpoint():
    paths = client.get("/openapi.json").json()["paths"]
    for p in ("/predict/sales", "/predict/demand", "/predict/segment", "/predict/segment/{customer_id}",
              "/predict/anomaly", "/predictions/recent", "/predictions/stats", "/health", "/models"):
        assert p in paths


# ---- predictions with the trained models ----
@needs_models
def test_health_reports_all_models_loaded():
    body = client.get("/health").json()
    assert body["status"] == "ok" and set(body["models"].values()) == {"loaded"}


@needs_models
def test_sales_forecast_and_it_is_logged():
    body = client.post("/predict/sales", json={"days": 4}).json()
    assert len(body["days"]) == 4
    assert body["total"] == pytest.approx(sum(d["forecast"] for d in body["days"]))
    assert all(d["low_80"] <= d["forecast"] <= d["high_80"] for d in body["days"])
    assert all(d["weekday"] != "Saturday" for d in body["days"])
    rec = prediction_log.recent(1).iloc[0]
    assert (rec["model"], rec["source"]) == ("sales", "api")


@needs_models
def test_demand_by_code_and_unknown_code():
    body = client.post("/predict/demand", json={"codes": ["85123A"]}).json()
    assert [p["stock_code"] for p in body["products"]] == ["85123A"]
    assert client.post("/predict/demand", json={"codes": ["NOT-A-CODE"]}).status_code == 404


@needs_models
def test_segments_for_customer_and_profile():
    body = client.get("/predict/segment/12347").json()
    assert body["customer_id"] == 12347 and body["segment"] and body["action"]
    assert client.get("/predict/segment/1").status_code == 404
    body = client.post("/predict/segment", json={"recency_days": 5, "frequency": 40, "monetary": 50000}).json()
    assert body["segment"].startswith("Champions")


@needs_models
def test_anomaly_flags_a_keying_error_but_not_a_normal_line():
    lines = [{"stock_code": "85123A", "quantity": 5000, "unit_price": 2.55},
             {"stock_code": "85123A", "quantity": 6, "unit_price": 2.55}]
    body = client.post("/predict/anomaly", json={"lines": lines}).json()
    assert [ln["flagged"] for ln in body["lines"]] == [True, False]
    assert body["flagged"] == 1 and "usual" in body["lines"][0]["reason"]
    stats = client.get("/predictions/stats").json()
    assert stats["total"] == 1 and stats["by_model_and_source"][0]["source"] == "api"
