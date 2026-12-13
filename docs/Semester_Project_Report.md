# Financial Transaction Analysis & Live Prediction System

**Semester Project Report**

| | |
|---|---|
| Student | _[Your name]_ |
| Roll number | _[Roll no.]_ |
| Programme / Semester | _[e.g. BS Computer Science, Semester 6]_ |
| Course | _[Course code and title]_ |
| Supervisor | _[Supervisor name]_ |
| Institution | _[University / department]_ |
| Submission date | _[Date]_ |

---

## Abstract

Retailers record every order line, but most of that data is never used to make decisions while trading
is happening. This project builds an end-to-end system that turns 541,909 real transactions of a UK
online wholesale retailer (UCI Online Retail dataset, Dec 2010 – Dec 2011) into **live predictions**.
The data is cleaned without deleting any row, analysed with non-parametric statistics, and used to train
four models: a Random Forest sales forecaster, a product demand forecaster, a K-Means customer
segmentation and an order-line anomaly detector. Every model is chosen under one strict protocol
(time-based splits, baselines first, selection on cross-validation only, leakage tests).

On top of the models sits a live prediction layer. A stream engine replays real trading days order by
order. Each order is scored by the anomaly detector and tagged with the buyer's segment as it arrives,
and an **intraday nowcast** updates the end-of-day sales estimate in real time. The nowcast cuts the
error of the day-ahead forecast by **13% at noon, 24% at 14:00 and 47% at 16:00**. Predictions are
served through a FastAPI REST API (Swagger documentation, validation, optional API key), an
11-page Streamlit dashboard and a command line tool, and every prediction is logged to SQLite for
monitoring. The system is covered by **139 automated tests**.

---

## 1. Introduction

### 1.1 Background
An online wholesaler takes hundreds of orders a day from shops in 38 countries. Managers need to know how
much will be sold, which products to stock, which customers to look after and which orders were keyed
in wrongly. They need those answers **while the day is happening**, not in a report weeks later.

### 1.2 Problem statement
Given a year of raw transaction records with missing customer IDs, cancellations, duplicates and keying
errors, build a system that:
1. turns the raw records into trustworthy, analysable data;
2. predicts future sales and product demand;
3. finds meaningful customer groups and recommends an action for each;
4. detects suspicious order lines; and
5. delivers all of these predictions **live**, to people (dashboard) and to other software (API).

### 1.3 Objectives
| # | Objective | Delivered by |
|---|---|---|
| O1 | Clean the data without losing information | Module 3: non-destructive labelling |
| O2 | Understand the business statistically | Modules 4–5: EDA and hypothesis tests |
| O3 | Forecast daily net sales | Module 7A: Random Forest |
| O4 | Forecast weekly demand per product | Module 7B: 4-week moving average (won against ML) |
| O5 | Segment customers and recommend actions | Module 7C: K-Means on RFM |
| O6 | Detect order-entry errors | Module 7D: rule-based line scorer |
| O7 | Serve live predictions with monitoring | Modules 10–11: stream, nowcast, API, prediction log |
| O8 | Prove correctness | 139 automated tests |

### 1.4 Scope
In scope: one retailer's transactions, four prediction tasks, a replayed live stream, a local REST API
and dashboard. Out of scope: payment processing, user accounts, cloud deployment, and retraining
the models from the live stream.

---

## 2. Background and related work

- **RFM segmentation.** Recency, frequency and monetary value are a standard way to describe customers.
  Chen, Sain and Guo (2012), the authors of this dataset, used RFM with k-means clustering on it.
- **Forecasting.** Hyndman and Athanasopoulos stress that a forecasting model must beat simple
  benchmarks (naive, seasonal naive, moving averages) before it is trusted. This project applies that
  rule to every task.
- **Tree ensembles.** Random Forests (Breiman, 2001) and gradient boosting (XGBoost: Chen and Guestrin,
  2016) are strong default learners on tabular data.
- **Anomaly detection.** Isolation Forest (Liu, Ting and Zhou, 2008) is the common unsupervised baseline.
  For rare events, precision and recall are meaningful; accuracy is not.
- **Nowcasting.** Estimating the present (today's total) from partial data that is already available.
  It is common in economics and is used here at the scale of a single trading day.

---

## 3. Dataset

| Property | Value |
|---|---|
| Source | UCI Machine Learning Repository, "Online Retail" |
| Period | 1 Dec 2010 – 9 Dec 2011 |
| Rows | 541,909 order lines |
| Columns | InvoiceNo, StockCode, Description, Quantity, InvoiceDate, UnitPrice, CustomerID, Country |
| Countries | 38 (United Kingdom = 85% of sales) |
| Customers | 4,372 with an ID; 25% of rows have no customer ID |
| Net product sales | £9,792,310 |

Data quality issues found: missing customer IDs, 5,268 duplicate lines, cancellations (`C` invoices),
zero-price stock adjustments, accounting adjustments, non-product codes (postage, fees), and
**452 order-entry corrections worth £292K**. An entry correction is a sale cancelled with identical
quantity and price within one hour.

---

## 4. System architecture

![System architecture](system_architecture.png)

### 4.1 Modules

| Module | Responsibility | Code |
|---|---|---|
| 2 | Data quality audit | `notebooks/02_data_quality_check.py` |
| 3 | Non-destructive cleaning and labelling | `src/data_processing/cleaning.py` |
| 4–5 | Exploratory and statistical analysis | `src/analysis/` |
| 6 | Feature engineering (4 leakage-safe tables) | `src/data_processing/features.py` |
| 7A–D | Four models with baseline comparison | `src/models/*.py` |
| 8 | Consolidated evaluation report | `src/models/evaluation_report.py` |
| 9 | Prediction functions shared by every channel | `src/models/predict.py` |
| **10A** | **Prediction log (SQLite)** | `src/live/prediction_log.py` |
| **10B** | **Logged prediction service** | `src/live/service.py` |
| **10C** | **Live transaction stream and intraday nowcast** | `src/live/stream.py` |
| **11** | **REST API (FastAPI)** | `src/api/app.py` |
| UI | 11-page Streamlit dashboard | `dashboard/` |
| CLI | Single entry point | `main.py` |

### 4.2 Data flow
1. The raw Excel file is read once and never modified.
2. Cleaning writes labelled transactions to Parquet; feature engineering builds one table per model.
3. Each model is trained, compared with baselines, and saved with `joblib` together with its metadata.
4. The **prediction service** loads the saved models. Every channel calls it: the API, the dashboard, the
   CLI and the live stream. Each call is timed and written to the **prediction log**.
5. The **live stream** replays a test-period day through the same service, so live predictions use the
   same code path as every other prediction.

### 4.3 Technology stack
Python 3.14 · pandas · NumPy · scikit-learn · XGBoost · statsmodels · SciPy · Plotly · Streamlit ·
FastAPI · Pydantic · Uvicorn · SQLite · PyArrow/Parquet · joblib · pytest.

---

## 5. Methodology

### 5.1 Cleaning (no row deleted)
Every row keeps a `RowID` back to the raw file and receives labels instead of being dropped:
`TransactionType` (sale, cancellation, stock adjustment, accounting adjustment), `IsProduct`,
`IsDuplicate` and `IsEntryCorrection`. Each analysis selects the rows it needs, so every number can be
traced back to the original data. Revenue is defined as net product sales (sales minus returns).

### 5.2 Statistical analysis
Order values have skewness 17, so non-parametric tests are used: Mann-Whitney U, Kruskal-Wallis with Holm
correction, Spearman correlation, and χ² with Cramér's V. Every test reports an effect size. ADF and KPSS
agree that daily sales are non-stationary, and autocorrelation shows a weekly cycle at lag 6 trading
days (there is no Saturday trading).

Key findings: sales per trading day are 2.6× higher in November than February; the top 20% of
customers bring in 74% of revenue.

### 5.3 Feature engineering
Four tables: daily (sales lags 1–24, rolling means/std, calendar), product × week (unit lags and
rolling means), customer RFM, and order line. Every lag uses `shift(k ≥ 1)`, and rolling statistics are
computed on the shifted series. Automated tests prove that changing a future value never changes a past
feature.

### 5.4 Model development protocol
1. **Split by time.** Train on the past and test on the most recent weeks, scored once.
2. **Baselines first.** Naive, seasonal naive and moving averages are scored next to every model.
3. **Select on cross-validation only.** The test period never influences a choice.
4. **Fit preprocessing inside training data.** Product norms and RFM scaling are learned from training
   data only.
5. **Use metrics that fit the task.** MAE/WAPE for sales; WAPE + product bias for demand; silhouette +
   bootstrap stability for clusters; precision, recall and average precision for anomalies.

### 5.5 The four models
| Task | Candidates | Champion and why |
|---|---|---|
| 7A Daily sales | Naive rules, Ridge, Random Forest, XGBoost | **Random Forest**: lowest cross-validated MAE; forecasts recursively for multi-day horizons |
| 7B Product demand | Last week, 4-week mean, Ridge, RF, XGBoost (4 objectives) | **4-week moving average**: no ML model beat it by more than the fold-to-fold noise |
| 7C Segments | Rule-based RFM, K-Means, Gaussian Mixture, Ward (k = 2…8) | **K-Means, k = 4**: best stable separation (silhouette 0.335, ARI 0.92) |
| 7D Anomalies | 3 rules, Isolation Forest, Logistic Regression, XGBoost | **Largest line value rule**: highest validation average precision |

---

## 6. Live prediction system (Modules 10–11)

### 6.1 Live transaction stream
`TransactionReplay` releases one real trading day's order lines in time order, a configurable number of
business minutes at a time. `LiveMonitor` processes each batch as it arrives:
- **Anomaly detection.** Every new sale line is scored; lines above the alert threshold raise an alert
  with a plain-language reason (e.g. *"quantity 5,000 is 833× the usual 6"*).
- **Customer intelligence.** Each order is tagged with the buyer's segment and recommended action;
  guests and new customers are labelled as such.
- **Running totals.** Net sales, gross sales, returns, orders, customers and alerts.

Only test-period days (16 Oct – 9 Dec 2011) can be replayed. For those days the sales model made its
forecast without seeing the day, so live comparisons are honest.

### 6.2 Intraday nowcast
From the days **before** the replayed day only, the system learns the *intraday profile*: the share of
a day's net sales that is usually in by each minute (for example 47% by 12:30). The live end-of-day
estimate is:

```
nowcast = sales so far + (1 − share of the day done) × day-ahead forecast
```

At opening this equals the model's forecast, and at closing it equals the actual total. In between, it
combines what has already happened with the model's view of the rest of the day.

**Evaluation over all 48 test-period days:**

| End-of-day estimate | MAE | vs day-ahead forecast |
|---|---|---|
| Day-ahead forecast (at opening) | £12,230 | — |
| Nowcast at 10:00 | £12,115 | +1% |
| Nowcast at 12:00 | £10,680 | +13% |
| Nowcast at 14:00 | £9,354 | +24% |
| Nowcast at 16:00 | £6,433 | +47% |

### 6.3 Prediction service and log
`src/live/service.py` wraps each prediction function, measures latency and writes the request, a summary
of the response, the model, the channel (`api`, `dashboard`, `cli`, `stream`) and the latency to SQLite.
A logging failure never blocks a prediction; it produces a warning instead.

### 6.4 REST API
| Method | Endpoint | Purpose |
|---|---|---|
| GET | `/health` | Service status and which models are loaded |
| GET | `/models` | Model cards from the evaluation report |
| POST | `/predict/sales` | Next 1–24 trading days with an 80% range |
| POST | `/predict/demand` | Next week's units (top N or specific stock codes) |
| GET | `/predict/segment/{customer_id}` | Segment, lapsing flag and action for a customer |
| POST | `/predict/segment` | Segment for any RFM profile (what-if) |
| POST | `/predict/anomaly` | Score up to 1,000 order lines |
| GET | `/predictions/recent` | Latest logged predictions |
| GET | `/predictions/stats` | Count and latency per model and channel |

Requests and responses are validated with Pydantic, and invalid input returns HTTP 422 with an
explanation. Unknown products or customers return 404, and missing models return 503. Setting
`FT_API_KEY` makes the `X-API-Key` header mandatory. Interactive Swagger documentation is generated
at `/docs`.

### 6.5 Dashboard
| Page | Purpose |
|---|---|
| Overview, Transaction Analysis, Financial Trends | Descriptive analytics with date and country filters |
| Sales Forecasting, Product Demand, Customer Segmentation, Anomaly Detection, Model Performance | Each model's output and evaluation |
| **Live Transaction Monitor** | Start / pause / step a live replay: live KPIs, sales vs expected path, nowcast, order feed, alerts, segment mix |
| **Prediction Center** | Interactive predictions from all four models, editable batches and CSV upload/download |
| **Prediction Monitoring** | API status, predictions per model and channel, latency, latest requests |

---

## 7. Results

| Task | Metric | Champion | Best alternative |
|---|---|---|---|
| Daily sales | MAE (£/day) | **£12,230** (Random Forest) | £12,701 (best baseline) |
| Product demand | WAPE + product bias | **81.3** (4-week mean) | 89.4 (best ML: XGBoost) |
| Customer segments | Silhouette | **0.335** (K-Means) | 0.141 (rule-based RFM) |
| Anomaly detection | Recall at top 1% | **24.6%** (rule) | 11.1% (Isolation Forest) |
| Live nowcast at 14:00 | MAE (£) | **£9,354** | £12,230 (day-ahead forecast) |

Business outcomes:
- **Segments:** Champions are 16% of customers but 64% of revenue. 269 valuable customers with no order
  for 90+ days form a win-back list worth £489K in lifetime spend.
- **Anomalies:** the alert queue is 24× more concentrated than random checks. In the live replay of
  9 Dec 2011 it flags the dataset's largest keying error (80,995 units, £168,470) at 09:30, minutes
  after it was entered.
- **Performance:** segment and anomaly predictions take about 25–35 ms; a 12-day sales forecast takes
  about 0.4 s. Replaying a full trading day (4,925 lines) through all models takes under 2 s.

---

## 8. Testing

139 automated test cases (pytest), run with `python main.py test`:

| Area | Tests | What is proven |
|---|---|---|
| Cleaning, features, EDA, statistics | 41 | Rules and aggregations on data with known answers; **no feature uses future data** |
| Models (7A–7D) | 43 | Selection logic and end-to-end runs on synthetic data |
| Prediction system (Module 9) and CLI | 11 | Prediction-time features are identical to training features |
| Live stream and nowcast | 7 | Every line delivered once and in order; intraday profile ignores the replayed day; totals, alerts and nowcast correct |
| Prediction log and service | 8 | Storage, summaries, failure isolation, no logging of failed predictions |
| REST API | 15 | Validation (422), not found (404), API key (401), predictions and logging |
| Dashboard | 14 | Every page renders headlessly; filters work; live monitor steps through a day; Prediction Center answers and logs |

Tests that need the trained models are skipped automatically until the pipeline has been run. Each
test writes to its own temporary prediction log.

---

## 9. How to run

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
# place the dataset at data/raw/Online_Retail.xlsx

python main.py pipeline                    # build data, analysis, models, reports (~10 min)
python main.py dashboard                   # http://localhost:8501
python main.py api                         # http://127.0.0.1:8000/docs
python main.py stream --day 2011-12-08     # live replay in the terminal
python main.py test                        # 139 tests
```

**Suggested demo (5 minutes):**
1. Dashboard → *Live Transaction Monitor* → 08 Dec 2011 → Start. Watch the nowcast move from the
   £47K forecast towards the real £76.6K while alerts appear.
2. Switch to 09 Dec 2011 and show the 80,995-unit keying error being flagged at 09:30.
3. *Prediction Center*: score an order line of 5,000 units, then look up customer 12347.
4. Open `http://127.0.0.1:8000/docs` and call `/predict/anomaly` from Swagger.
5. *Prediction Monitoring*: every request just made appears, with its channel and latency.

---

## 10. Limitations and future work

**Limitations**
- **One year of data.** No model has seen a previous autumn, so every model under-forecasts the Q4
  ramp-up (by £7.6K per day on average).
- **Holidays.** Public holidays are unknown to the forecaster.
- **Demand cold start.** Demand depends on sales history alone, so promotions and launches can't be
  anticipated, and products with under 4 weeks of history are not forecast.
- **Partial anomaly labels.** The answer key mixes keying errors with quick customer cancellations, so
  measured precision is a lower bound.
- **Replayed stream.** The live stream replays historical data; segments are a snapshot from
  10 Dec 2011.

**Future work**
- Connect the stream to a real message queue (Kafka / RabbitMQ) and an operational database.
- Retrain the models on a schedule and detect drift from the prediction log.
- Add a holiday calendar and promotion data to the forecasters.
- Containerise the API and dashboard (Docker) and deploy them to the cloud with authentication.
- Add analyst feedback on alerts ("real error / not an error") to build a better-labelled dataset for a
  supervised detector.

---

## 11. Conclusion
The project delivers a complete, tested system: from a messy Excel export to four validated models
served live through an API, a dashboard and a stream monitor. Its main lesson is methodological: a model
had to **earn its place against a simple baseline**. That is why a 4-week moving average was shipped for
product demand and a transparent rule for anomaly detection, while machine learning was used where it
genuinely helped (sales forecasting, customer segmentation). The live layer shows how much value comes
from combining a model's forecast with the data that arrives during the day: by mid-afternoon the
nowcast is almost twice as accurate as the forecast alone.

---

## References
1. Chen, D., Sain, S. L., & Guo, K. (2012). Data mining for the online retail industry: A case study of
   RFM model-based customer segmentation using data mining. *Journal of Database Marketing & Customer
   Strategy Management*, 19(3), 197–208.
2. Dua, D., & Graff, C. UCI Machine Learning Repository: Online Retail Data Set. University of
   California, Irvine.
3. Breiman, L. (2001). Random Forests. *Machine Learning*, 45(1), 5–32.
4. Chen, T., & Guestrin, C. (2016). XGBoost: A scalable tree boosting system. *Proceedings of KDD 2016*.
5. Liu, F. T., Ting, K. M., & Zhou, Z.-H. (2008). Isolation Forest. *Proceedings of ICDM 2008*.
6. Hyndman, R. J., & Athanasopoulos, G. *Forecasting: Principles and Practice* (3rd ed.). OTexts.
7. Rousseeuw, P. J. (1987). Silhouettes: a graphical aid to the interpretation and validation of
   cluster analysis. *Journal of Computational and Applied Mathematics*, 20, 53–65.
8. Pedregosa, F., et al. (2011). Scikit-learn: Machine learning in Python. *JMLR*, 12, 2825–2830.
