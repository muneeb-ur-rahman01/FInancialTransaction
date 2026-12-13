"""
Financial Transaction Analysis & Prediction System - single entry point
=======================================================================
Run from the project root (with the virtual environment active):

  python main.py pipeline                     rebuild everything: clean -> features -> analysis -> models -> report
  python main.py pipeline --from models       start at a later step (steps: quality, clean, features, eda,
                                              stats, models, report)

  python main.py forecast-sales --days 12     next 12 trading days of net sales (with an 80% range)
  python main.py forecast-demand --top 20     next week's units for the 20 biggest products
  python main.py forecast-demand --code 85123A 22423
  python main.py segment --customer 12347     segment + recommended action for a customer
  python main.py segment --recency 10 --frequency 8 --monetary 2500     what-if profile
  python main.py check-line --code 85123A --quantity 5000 --price 2.55  is this order line suspicious?

  python main.py stream --day 2011-12-08      replay a trading day as a live stream, scored as it arrives
  python main.py api                          start the REST API (Swagger docs at http://127.0.0.1:8000/docs)

  python main.py evaluate                     regenerate the consolidated evaluation report (Module 8)
  python main.py dashboard                    open the Streamlit dashboard
  python main.py test                         run the test suite

Every prediction is written to the prediction log (data/predictions.db), see the dashboard's
Prediction Monitoring page.

Add --save to any forecast command to write a CSV to reports/predictions/.
"""

import argparse
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
PREDICTIONS_DIR = ROOT / "reports" / "predictions"

# (name, command, what it produces) - run in this order
PIPELINE = [
    ("quality", ["notebooks/02_data_quality_check.py"], "data quality report"),
    ("clean", ["-m", "src.data_processing.cleaning"], "clean transactions"),
    ("features", ["-m", "src.data_processing.features"], "feature tables"),
    ("eda", ["notebooks/04_eda.py"], "EDA findings + figures"),
    ("stats", ["notebooks/05_statistical_analysis.py"], "statistical findings + figures"),
    ("models", ["-m", "src.models.sales_forecasting"], "7A sales forecaster"),
    ("models", ["-m", "src.models.demand_forecasting"], "7B demand forecaster"),
    ("models", ["-m", "src.models.customer_segmentation"], "7C customer segments"),
    ("models", ["-m", "src.models.anomaly_detection"], "7D anomaly detector"),
    ("report", ["-m", "src.models.evaluation_report"], "Module 8 evaluation summary"),
    ("live", ["-m", "src.live.stream"], "Module 10 live nowcast evaluation"),
]
STEP_ORDER = list(dict.fromkeys(step for step, _, _ in PIPELINE))


def run_pipeline(start):
    steps = [s for s in PIPELINE if STEP_ORDER.index(s[0]) >= STEP_ORDER.index(start)]
    total = time.time()
    for i, (step, args, what) in enumerate(steps, 1):
        print(f"\n[{i}/{len(steps)}] {step:<8} -> {what}", flush=True)
        t0 = time.time()
        result = subprocess.run([sys.executable, *args], cwd=ROOT, capture_output=True, text=True,
                                encoding="utf-8", errors="replace", env={**__import__("os").environ,
                                                                         "PYTHONIOENCODING": "utf-8"})
        if result.returncode != 0:
            print(result.stdout[-3000:])
            print(result.stderr[-3000:])
            sys.exit(f"Step '{step}' ({what}) failed - see the error above. Fix it, then rerun with "
                     f"`python main.py pipeline --from {step}`.")
        print(f"         done in {time.time() - t0:,.0f}s")
    print(f"\nPipeline finished in {(time.time() - total) / 60:,.1f} min. Open the dashboard: python main.py dashboard")


def save(frame, name):
    PREDICTIONS_DIR.mkdir(parents=True, exist_ok=True)
    path = PREDICTIONS_DIR / name
    frame.to_csv(path, index=False)
    print(f"\nSaved -> {path.relative_to(ROOT)}")


def cmd_forecast_sales(a):
    from src.live import service
    from src.models.predict import load_bundle

    f = service.sales(a.days, source="cli")
    b = load_bundle("sales")
    print(f"Net product sales forecast - {b['model_family']} ({b['model_name']}), trained to {b['trained_on'][1]}")
    print(f"{'Date':<12}{'Day':<11}{'Forecast':>11}{'80% range':>24}")
    for r in f.itertuples():
        print(f"{r.date:%Y-%m-%d}  {r.weekday:<10}£{r.forecast:>9,.0f}   £{r.low_80:>8,.0f} - £{r.high_80:>8,.0f}")
    print(f"{'Total':<23}£{f['forecast'].sum():>9,.0f}")
    print("\nNote: holidays are unknown to the model (last year the business closed 24 Dec - 3 Jan).")
    if a.save:
        save(f, "sales_forecast.csv")


def cmd_forecast_demand(a):
    import pandas as pd

    from src.live import service

    f = service.demand(top=None if a.code else a.top, codes=a.code, source="cli")
    print(f"Units forecast for the week of {pd.Timestamp(f['week'].iloc[0]):%d %b %Y} (mean of the last 4 weeks)\n")
    print(f[["StockCode", "product", "forecast", "last_week", "mean_last_4_weeks"]].to_string(index=False))
    if a.save:
        save(f, "demand_forecast.csv")


def cmd_segment(a):
    from src.live import service

    if a.customer is not None:
        s = service.customer_segment(a.customer, source="cli")
        print(f"Customer {s['customer_id']} ({s['country']}): {s['segment']}"
              f"{'  - LAPSING: on the win-back list' if s['lapsing'] else ''}")
        print(f"  last order {s['recency_days']} days ago, {s['orders']} orders, net spend £{s['net_spend']:,.0f}")
    else:
        if None in (a.recency, a.frequency, a.monetary):
            sys.exit("Give --customer ID, or all of --recency --frequency --monetary")
        s = service.profile_segment(a.recency, a.frequency, a.monetary, source="cli")
        print(f"Profile (recency {a.recency} days, {a.frequency} orders, £{a.monetary:,.0f}): {s['segment']}")
    print(f"  action: {s['action']}")


def cmd_check_line(a):
    import pandas as pd

    from src.live import service

    r = service.anomaly(pd.DataFrame({"StockCode": [a.code], "Quantity": [a.quantity], "UnitPrice": [a.price],
                                      "Country": [a.country]}), source="cli").iloc[0]
    print(f"{r['StockCode']}: {a.quantity:,} x £{a.price:,.2f} = £{a.quantity * a.price:,.2f}")
    print(f"  {'SUSPICIOUS - please check before confirming' if r['flagged'] else 'OK - no alert'}")
    print(f"  reason: {r['reason']}")


def cmd_stream(a):
    import time as clock

    import pandas as pd

    from src.live.stream import LiveMonitor, TransactionReplay, replay_days

    days = replay_days()
    day = pd.Timestamp(a.day) if a.day else days[0]
    if day not in days:
        sys.exit(f"Choose a test-period day between {days.min():%Y-%m-%d} and {days.max():%Y-%m-%d}")
    replay, monitor = TransactionReplay(day), LiveMonitor.for_day(day)
    print(f"Replaying {day:%A %d %b %Y}: {len(replay.lines):,} order lines, "
          f"{a.minutes} business minutes per step. Day-ahead forecast: £{monitor.forecast:,.0f}\n")
    while not replay.done:
        batch = replay.advance(a.minutes)
        alerts = monitor.process(batch, replay.clock)
        s = monitor.snapshot(replay.clock)
        print(f"{replay.clock:%H:%M}  +{len(batch):>4} lines   net £{s['net_sales']:>9,.0f}   "
              f"orders {s['orders']:>4}   nowcast £{s['nowcast']:>9,.0f}   alerts {s['alerts']:>3}", flush=True)
        for al in alerts:
            print(f"        ALERT  invoice {al['invoice']}  {al['product'][:30]:<30} "
                  f"{al['quantity']:,} x £{al['unit_price']:,.2f}  ->  {al['reason']}")
        clock.sleep(a.delay)
    print(f"\nDay complete. Actual net sales £{monitor.net_sales:,.0f} vs day-ahead forecast £{monitor.forecast:,.0f}; "
          f"{len(monitor.alerts)} lines flagged.")


def cmd_api(a):
    import uvicorn

    print(f"Prediction API on http://{a.host}:{a.port}  -  interactive docs: http://{a.host}:{a.port}/docs")
    uvicorn.run("src.api.app:app", host=a.host, port=a.port, reload=a.reload)


def main():
    parser = argparse.ArgumentParser(description="Financial Transaction Analysis & Prediction System",
                                     formatter_class=argparse.RawDescriptionHelpFormatter, epilog=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("pipeline", help="rebuild data, analysis, models and reports")
    p.add_argument("--from", dest="start", choices=STEP_ORDER, default="quality", help="first step to run")

    p = sub.add_parser("forecast-sales", help="forecast the next trading days of net sales")
    p.add_argument("--days", type=int, default=12, help="number of trading days (1-24)")
    p.add_argument("--save", action="store_true")

    p = sub.add_parser("forecast-demand", help="forecast next week's units per product")
    p.add_argument("--top", type=int, default=20, help="show the N largest products")
    p.add_argument("--code", nargs="+", help="one or more stock codes")
    p.add_argument("--save", action="store_true")

    p = sub.add_parser("segment", help="customer segment and recommended action")
    p.add_argument("--customer", type=int)
    p.add_argument("--recency", type=int, help="days since last order")
    p.add_argument("--frequency", type=int, help="number of orders")
    p.add_argument("--monetary", type=float, help="net spend in £")

    p = sub.add_parser("check-line", help="anomaly check for one order line")
    p.add_argument("--code", required=True)
    p.add_argument("--quantity", type=int, required=True)
    p.add_argument("--price", type=float, required=True)
    p.add_argument("--country", default="United Kingdom")

    p = sub.add_parser("stream", help="replay a test-period day as a live, scored transaction stream")
    p.add_argument("--day", help="YYYY-MM-DD, a test-period trading day (default: the latest)")
    p.add_argument("--minutes", type=int, default=30, help="business minutes per step")
    p.add_argument("--delay", type=float, default=0.5, help="seconds to wait between steps")

    p = sub.add_parser("api", help="start the REST API")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8000)
    p.add_argument("--reload", action="store_true", help="restart on code changes (development)")

    sub.add_parser("evaluate", help="regenerate the consolidated evaluation report")
    sub.add_parser("dashboard", help="open the Streamlit dashboard")
    sub.add_parser("test", help="run the test suite")

    a = parser.parse_args()
    try:
        if a.command == "pipeline":
            run_pipeline(a.start)
        elif a.command == "forecast-sales":
            cmd_forecast_sales(a)
        elif a.command == "forecast-demand":
            cmd_forecast_demand(a)
        elif a.command == "segment":
            cmd_segment(a)
        elif a.command == "check-line":
            cmd_check_line(a)
        elif a.command == "stream":
            cmd_stream(a)
        elif a.command == "api":
            cmd_api(a)
        elif a.command == "evaluate":
            from src.models.evaluation_report import main as report_main

            report_main()
        elif a.command == "dashboard":
            subprocess.run([sys.executable, "-m", "streamlit", "run", "dashboard/app.py"], cwd=ROOT)
        elif a.command == "test":
            sys.exit(subprocess.run([sys.executable, "-m", "pytest", "-q"], cwd=ROOT).returncode)
    except (FileNotFoundError, KeyError, ValueError) as e:
        sys.exit(f"Error: {e.args[0] if e.args else e}")


if __name__ == "__main__":
    main()
