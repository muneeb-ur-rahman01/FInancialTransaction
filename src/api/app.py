"""
Module 11 - Prediction REST API
===============================
Serves every trained model over HTTP so other systems (a web shop, an ERP, a mobile app) can ask
for predictions. Built with FastAPI: requests and responses are validated by Pydantic schemas and
interactive documentation is generated automatically.

Run:   python main.py api            ->  http://127.0.0.1:8000/docs   (Swagger UI)
                                         http://127.0.0.1:8000/redoc  (ReDoc)

Endpoints
  GET  /health                        is the service up, which models are loaded
  GET  /models                        model cards: algorithm, training period, test metrics
  POST /predict/sales                 next N trading days of net sales (+ 80% range)
  POST /predict/demand                next week's units per product
  GET  /predict/segment/{customer_id} segment of an existing customer
  POST /predict/segment               segment for any RFM profile (what-if)
  POST /predict/anomaly               score up to 1,000 order lines
  GET  /predictions/recent            latest logged predictions
  GET  /predictions/stats             predictions and latency per model and channel

Security: set the environment variable FT_API_KEY to require the header `X-API-Key` on every
/predict and /predictions call. Without it the API is open (fine on localhost).

Every prediction goes through the prediction service (Module 10B), so it is logged with source "api".
"""

import json
import os
from datetime import date, datetime
from typing import Annotated, Literal

from fastapi import Depends, FastAPI, HTTPException, Path, Query, Security
from fastapi.middleware.cors import CORSMiddleware
from fastapi.security import APIKeyHeader
from pydantic import BaseModel, ConfigDict, Field

from src.live import prediction_log, service
from src.models import predict
from src.utils.paths import MODEL_REPORTS_DIR

API_VERSION = "1.0.0"
MAX_ANOMALY_LINES = 1000

app = FastAPI(
    title="Financial Transaction Prediction API",
    version=API_VERSION,
    description="Sales forecasting, product demand forecasting, customer segmentation and anomaly "
                "detection for an online retailer, trained on 541,909 real transactions.",
    openapi_tags=[
        {"name": "System", "description": "Health and model information"},
        {"name": "Predictions", "description": "Live predictions from the trained models"},
        {"name": "Monitoring", "description": "Logged predictions"},
    ],
)
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["GET", "POST"], allow_headers=["*"])

api_key_header = APIKeyHeader(name="X-API-Key", auto_error=False)


def require_api_key(key: Annotated[str | None, Security(api_key_header)]):
    expected = os.environ.get("FT_API_KEY")
    if expected and key != expected:
        raise HTTPException(status_code=401, detail="Missing or invalid X-API-Key header")


Protected = [Depends(require_api_key)]


# --------------------------------------------------------------------------
# Errors from the prediction layer -> HTTP status codes
# --------------------------------------------------------------------------
def call(func, *args, **kwargs):
    try:
        return func(*args, **kwargs)
    except KeyError as e:
        raise HTTPException(status_code=404, detail=e.args[0] if e.args else str(e)) from e
    except ValueError as e:
        raise HTTPException(status_code=422, detail=str(e)) from e
    except FileNotFoundError as e:
        raise HTTPException(status_code=503, detail=f"Model not available: {e}") from e


# --------------------------------------------------------------------------
# Schemas
# --------------------------------------------------------------------------
class SalesRequest(BaseModel):
    days: int = Field(12, ge=1, le=predict.MAX_SALES_HORIZON, description="Trading days to forecast (1-24)")


class SalesDay(BaseModel):
    date: date
    weekday: str
    forecast: float = Field(description="Net product sales in £")
    low_80: float
    high_80: float


class SalesResponse(BaseModel):
    model: str
    days: list[SalesDay]
    total: float


class DemandRequest(BaseModel):
    top: int | None = Field(20, ge=1, le=5000, description="Largest N products (ignored when codes are given)")
    codes: list[str] | None = Field(None, description="Specific stock codes", examples=[["85123A", "22423"]])


class DemandRow(BaseModel):
    stock_code: str
    product: str
    forecast_units: int
    last_week: int
    mean_last_4_weeks: float


class DemandResponse(BaseModel):
    model: str
    week_starting: date
    products: list[DemandRow]


class ProfileRequest(BaseModel):
    recency_days: int = Field(ge=0, description="Days since the last order", examples=[10])
    frequency: int = Field(ge=1, description="Number of orders", examples=[8])
    monetary: float = Field(description="Net spend in £", examples=[2500.0])


class SegmentResponse(BaseModel):
    segment: str
    action: str
    customer_id: int | None = None
    lapsing: bool | None = None
    recency_days: int | None = None
    orders: int | None = None
    net_spend: float | None = None
    country: str | None = None


class OrderLine(BaseModel):
    model_config = ConfigDict(json_schema_extra={"examples": [{"stock_code": "85123A", "quantity": 5000,
                                                               "unit_price": 2.55}]})
    stock_code: str = Field(min_length=1, max_length=20)
    quantity: int = Field(gt=0)
    unit_price: float = Field(gt=0)
    country: str = "United Kingdom"
    customer_id: int | None = None
    invoice_no: str = "API"


class AnomalyRequest(BaseModel):
    lines: list[OrderLine] = Field(min_length=1, max_length=MAX_ANOMALY_LINES)


class ScoredLine(BaseModel):
    stock_code: str
    quantity: int
    unit_price: float
    line_value: float
    anomaly_score: float
    flagged: bool
    reason: str


class AnomalyResponse(BaseModel):
    detector: str
    threshold: float
    flagged: int
    lines: list[ScoredLine]


# --------------------------------------------------------------------------
# System
# --------------------------------------------------------------------------
@app.get("/", include_in_schema=False)
def root():
    return {"name": app.title, "version": API_VERSION, "docs": "/docs"}


@app.get("/health", tags=["System"])
def health():
    models = {}
    for name in ("sales", "demand", "segments", "anomaly"):
        try:
            predict.load_bundle(name)
            models[name] = "loaded"
        except FileNotFoundError:
            models[name] = "missing"
    ok = all(v == "loaded" for v in models.values())
    return {"status": "ok" if ok else "degraded", "models": models, "time": datetime.now().isoformat(timespec="seconds")}


@app.get("/models", tags=["System"])
def models():
    """Model cards from the evaluation report (Module 8)."""
    path = MODEL_REPORTS_DIR / "model_evaluation_summary.json"
    if not path.exists():
        raise HTTPException(status_code=503, detail="Evaluation report missing - run: python main.py evaluate")
    return json.loads(path.read_text(encoding="utf-8"))


# --------------------------------------------------------------------------
# Predictions
# --------------------------------------------------------------------------
@app.post("/predict/sales", response_model=SalesResponse, tags=["Predictions"], dependencies=Protected)
def predict_sales(req: SalesRequest):
    f = call(service.sales, req.days, source="api")
    b = predict.load_bundle("sales")
    return {"model": f"{b['model_family']} ({b['model_name']})", "total": float(f["forecast"].sum()),
            "days": [{"date": r.date.date(), "weekday": r.weekday, "forecast": r.forecast, "low_80": r.low_80,
                      "high_80": r.high_80} for r in f.itertuples()]}


@app.post("/predict/demand", response_model=DemandResponse, tags=["Predictions"], dependencies=Protected)
def predict_demand(req: DemandRequest):
    f = call(service.demand, top=None if req.codes else req.top, codes=req.codes, source="api")
    b = predict.load_bundle("demand")
    return {"model": b["model_name"], "week_starting": f["week"].iloc[0].date(),
            "products": [{"stock_code": r.StockCode, "product": r.product, "forecast_units": r.forecast,
                          "last_week": r.last_week, "mean_last_4_weeks": r.mean_last_4_weeks} for r in f.itertuples()]}


@app.get("/predict/segment/{customer_id}", response_model=SegmentResponse, tags=["Predictions"],
         dependencies=Protected)
def predict_customer_segment(customer_id: Annotated[int, Path(ge=1, examples=[12347])]):
    return call(service.customer_segment, customer_id, source="api")


@app.post("/predict/segment", response_model=SegmentResponse, tags=["Predictions"], dependencies=Protected)
def predict_profile_segment(req: ProfileRequest):
    return call(service.profile_segment, req.recency_days, req.frequency, req.monetary, source="api")


@app.post("/predict/anomaly", response_model=AnomalyResponse, tags=["Predictions"], dependencies=Protected)
def predict_anomaly(req: AnomalyRequest):
    lines = [{"StockCode": ln.stock_code, "Quantity": ln.quantity, "UnitPrice": ln.unit_price, "Country": ln.country,
              "CustomerID": ln.customer_id, "InvoiceNo": ln.invoice_no} for ln in req.lines]
    out = call(service.anomaly, lines, source="api")
    b = predict.load_bundle("anomaly")
    return {"detector": f"{b['family']}: {b['method']}", "threshold": float(b["threshold"]),
            "flagged": int(out["flagged"].sum()),
            "lines": [{"stock_code": r.StockCode, "quantity": r.Quantity, "unit_price": r.UnitPrice,
                       "line_value": r.Quantity * r.UnitPrice, "anomaly_score": r.anomaly_score,
                       "flagged": bool(r.flagged), "reason": r.reason} for r in out.itertuples()]}


# --------------------------------------------------------------------------
# Monitoring
# --------------------------------------------------------------------------
@app.get("/predictions/recent", tags=["Monitoring"], dependencies=Protected)
def recent_predictions(limit: Annotated[int, Query(ge=1, le=500)] = 20,
                       model: Literal["sales", "demand", "segment", "anomaly"] | None = None):
    out = prediction_log.recent(limit, model)
    out["created_at"] = out["created_at"].dt.strftime("%Y-%m-%dT%H:%M:%S.%f").str[:-3]
    out["inputs"] = out["inputs"].map(json.loads)
    out["outputs"] = out["outputs"].map(json.loads)
    return out.to_dict(orient="records")


@app.get("/predictions/stats", tags=["Monitoring"], dependencies=Protected)
def prediction_stats():
    out = prediction_log.summary()
    out["last_prediction"] = out["last_prediction"].dt.strftime("%Y-%m-%dT%H:%M:%S")
    return {"total": int(out["predictions"].sum()) if len(out) else 0, "by_model_and_source": out.to_dict(orient="records")}
