"""
Draws docs/system_architecture.png (draw.io style) from code, so the diagram stays in sync with the system.

    python docs/make_architecture_diagram.py

Writes docs/system_architecture.html, then renders it to PNG with headless Chrome or Edge
(2x scale). If no browser is found, open the HTML file and take a screenshot instead.
"""

import shutil
import subprocess
from pathlib import Path

DOCS = Path(__file__).resolve().parent
W, H = 1900, 830
out = []
A = out.append

# draw.io default palette: (fill, stroke)
BLUE = ("#dae8fc", "#6c8ebf"); GREEN = ("#d5e8d4", "#82b366"); YEL = ("#fff2cc", "#d6b656")
ORG = ("#ffe6cc", "#d79b00"); PUR = ("#e1d5e7", "#9673a6"); RED = ("#f8cecc", "#b85450")
GRY = ("#f5f5f5", "#666666")
SUB = (12.5, "#555", "normal")


def text(x, y, lines, size=15, weight="normal", color="#000", anchor="middle"):
    lines = lines if isinstance(lines, list) else [lines]
    lh = size * 1.3
    y0 = y - (len(lines) - 1) * lh / 2
    for i, ln in enumerate(lines):
        s, c, w = size, color, weight
        if isinstance(ln, tuple):
            ln, s, c, w = ln
        A(f'<text x="{x}" y="{y0 + i * lh}" font-size="{s}" font-weight="{w}" fill="{c}" '
          f'text-anchor="{anchor}" dominant-baseline="middle">{ln}</text>')


def sub(t):
    return (t, *SUB)


def box(x, y, w, h, lines, col, r=8, **kw):
    A(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{r}" fill="{col[0]}" stroke="{col[1]}" stroke-width="1.5"/>')
    text(x + w / 2, y + h / 2, lines, **kw)


def group(x, y, w, h, label):
    A(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="4" fill="#fbfbfb" stroke="#999" '
      f'stroke-width="1.2" stroke-dasharray="6 4"/>')
    text(x + 12, y + 20, label, size=15, weight="bold", color="#333", anchor="start")


def cyl(cx, y, w, h, lines, col):
    rx, ry = w / 2, 12
    A(f'<path d="M{cx - rx},{y + ry} v{h} a{rx},{ry} 0 0 0 {w},0 v{-h}" fill="{col[0]}" stroke="{col[1]}" stroke-width="1.5"/>')
    A(f'<ellipse cx="{cx}" cy="{y + ry}" rx="{rx}" ry="{ry}" fill="{col[0]}" stroke="{col[1]}" stroke-width="1.5"/>')
    text(cx, y + ry + h / 2 + 6, lines)


def line(pts, dashed=False, arrow=True, label=None, lpos=None):
    d = "M" + " L".join(f"{x},{y}" for x, y in pts)
    dash = ' stroke-dasharray="5 4"' if dashed else ""
    head = ' marker-end="url(#a)"' if arrow else ""
    A(f'<path d="{d}" fill="none" stroke="#333" stroke-width="1.5"{dash}{head}/>')
    if label:
        lx, ly = lpos
        A(f'<rect x="{lx - len(label) * 3.6}" y="{ly - 10}" width="{len(label) * 7.2}" height="20" fill="#fff"/>')
        text(lx, ly, label, size=12.5, color="#555")


A(f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}" '
  f'font-family="Arial, Helvetica, sans-serif">')
A('<defs><marker id="a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="9" markerHeight="9" orient="auto">'
  '<path d="M0,0 L10,5 L0,10 z" fill="#333"/></marker></defs>')
A(f'<rect width="{W}" height="{H}" fill="#ffffff"/>')

text(40, 42, "Financial Transaction Analysis &amp; Live Prediction System – Architecture", size=24, weight="bold",
     anchor="start")
text(40, 72, "Raw transactions → cleaning &amp; features → 4 ML models → logged prediction service → "
             "live stream, REST API, CLI &amp; dashboard", size=15, color="#555", anchor="start")

# ---- 1. Data source
group(40, 120, 200, 440, "Data Source")
cyl(140, 250, 150, 110, ["Online_Retail.xlsx", sub("541,909 rows"), sub("Dec 2010 – Dec 2011")], GRY)

# ---- 2. Data processing
group(280, 120, 240, 440, "Data Processing")
box(310, 165, 180, 75, ["Data Quality Check", sub("missing IDs, duplicates")], BLUE)
box(310, 290, 180, 75, ["Data Cleaning", sub("label rows, no deletion")], BLUE)
box(310, 415, 180, 75, ["Feature Engineering", sub("4 feature tables")], BLUE)
line([(400, 240), (400, 288)])
line([(400, 365), (400, 413)])
line([(215, 310), (260, 310), (260, 202), (308, 202)])

# ---- storage
cyl(640, 280, 150, 95, ["Processed Data", sub("Parquet files")], YEL)
line([(490, 452), (540, 452), (540, 340), (563, 340)])

# ---- 3. ML models
group(760, 120, 290, 440, "Machine Learning Models")
models = [("Sales Forecasting", "Random Forest", "MAE £12.2K / day"),
          ("Demand Forecasting", "4-Week Moving Average", "WAPE 61.8%"),
          ("Customer Segmentation", "K-Means on RFM (k = 4)", "Silhouette 0.335"),
          ("Anomaly Detection", "Rule-based line scoring", "24× random hit rate")]
ys = [155, 255, 355, 455]
for (t, a, m), y in zip(models, ys):
    box(790, y, 230, 85, [(t, 15, "#000", "bold"), (a, 13.5, "#000", "normal"), sub(m)], GREEN)
line([(715, 330), (745, 330)], arrow=False)
A('<path d="M745,197 L745,497" stroke="#333" stroke-width="1.5"/>')
for y in ys:
    line([(745, y + 42), (788, y + 42)])

# ---- evaluation + model store
for y in ys:
    line([(1020, y + 42), (1055, y + 42)], arrow=False)
A('<path d="M1055,197 L1055,497" stroke="#333" stroke-width="1.5"/>')
line([(1055, 300), (1088, 300)])
box(1090, 262, 170, 76, ["Model Evaluation", sub("time split, CV, baselines")], PUR)
line([(1175, 338), (1175, 398)])
cyl(1175, 400, 140, 80, ["Saved Models", sub("joblib")], YEL)

# ---- 4. live prediction layer
group(1290, 120, 230, 440, "Live Prediction Layer")
box(1315, 155, 180, 70, ["Live Stream", sub("replay + nowcast")], RED)
box(1315, 285, 180, 76, ["Prediction Service", sub("service.py + logging")], ORG)
cyl(1405, 420, 140, 80, ["Prediction Log", sub("SQLite")], YEL)
line([(1405, 225), (1405, 283)], label="score", lpos=(1405, 254))
line([(1405, 361), (1405, 418)], label="log", lpos=(1405, 390))
line([(1245, 455), (1275, 455), (1275, 323), (1313, 323)], label="load", lpos=(1275, 390))
# processed transactions feed the stream
line([(640, 280), (640, 104), (1278, 104), (1278, 190), (1313, 190)], label="replay transactions", lpos=(960, 104))

# ---- 5. user interface
group(1560, 120, 300, 440, "User Interface")
box(1580, 150, 170, 70, ["CLI", sub("main.py")], BLUE)
box(1580, 270, 170, 70, ["REST API", sub("FastAPI + Swagger")], BLUE)
box(1580, 390, 170, 70, ["Streamlit Dashboard", sub("11 pages, live monitor")], BLUE)
A('<path d="M1540,185 L1540,425" stroke="#333" stroke-width="1.5"/>')
line([(1495, 323), (1540, 323)], arrow=False)
for y in (185, 305, 425):
    line([(1540, y), (1578, y)])
ux, uy = 1815, 300
A(f'<g stroke="#333" stroke-width="1.8" fill="none"><circle cx="{ux}" cy="{uy - 28}" r="11" fill="#fff"/>'
  f'<path d="M{ux},{uy - 17} v32 M{ux - 18},{uy - 4} h36 M{ux},{uy + 15} l-14,22 M{ux},{uy + 15} l14,22"/></g>')
text(ux, uy + 52, "User", size=13)
A('<path d="M1785,185 L1785,425" stroke="#333" stroke-width="1.5"/>')
for y in (185, 305, 425):
    line([(1750, y), (1785, y)], arrow=False)
line([(1785, 290), (1797, 290)], arrow=False)

# ---- analysis (bottom)
group(280, 610, 520, 150, "Exploratory &amp; Statistical Analysis")
box(305, 655, 220, 80, ["EDA", sub("trends, seasonality, Pareto")], RED)
box(555, 655, 220, 80, ["Statistical Tests", sub("Mann-Whitney, Kruskal-Wallis,"), sub("Spearman, χ², ADF / KPSS")], RED)
line([(640, 397), (640, 608)])
line([(800, 695), (858, 695)])
box(860, 660, 180, 70, ["Reports &amp; Figures", sub("reports/")], GRY, r=2)
line([(640, 580), (1665, 580), (1665, 462)], dashed=True, label="analysis pages read processed data",
     lpos=(1150, 580))

# ---- testing
group(1290, 610, 570, 150, "Testing – pytest (139 tests)")
for i, t in enumerate([["Unit", "tests"], ["Leakage", "tests"], ["Model", "E2E tests"], ["API", "tests"],
                       ["Dashboard", "smoke"]]):
    box(1310 + i * 108, 660, 96, 60, t, GRY, size=13)

text(40, 805, "Tech stack: Python · pandas · scikit-learn · XGBoost · statsmodels · SciPy · Streamlit · Plotly · "
              "FastAPI · Pydantic · SQLite · Parquet · pytest", size=14, color="#555", anchor="start")
A("</svg>")

html = DOCS / "system_architecture.html"
html.write_text('<!doctype html><html><head><meta charset="utf-8"><style>html,body{margin:0;background:#fff}'
                "</style></head><body>" + "\n".join(out) + "</body></html>", encoding="utf-8")

browsers = [r"C:\Program Files\Google\Chrome\Application\chrome.exe",
            r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
            shutil.which("google-chrome") or "", shutil.which("chromium") or ""]
browser = next((b for b in browsers if b and Path(b).exists()), None)
png = DOCS / "system_architecture.png"
if browser:
    subprocess.run([browser, "--headless=new", "--disable-gpu", "--hide-scrollbars", "--force-device-scale-factor=2",
                    f"--window-size={W},{H}", f"--screenshot={png}", html.as_uri()], check=True, capture_output=True)
    print(f"Saved -> {png}")
else:
    print(f"No Chrome/Edge found. Open {html} and take a screenshot.")
