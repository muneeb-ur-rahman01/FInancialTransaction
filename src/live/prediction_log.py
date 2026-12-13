"""
Module 10A - Prediction log
===========================
Every prediction served by the API, the dashboard, the CLI or the live stream is written to a
small SQLite database, so the system can be monitored: how many predictions per model, from
which channel, how fast, and what was asked.

  log_prediction(model, source, inputs, outputs, latency_ms)
  recent(limit, model=None)       newest predictions first (DataFrame)
  summary()                       counts and latency per model and source (DataFrame)
  clear()                         delete every logged prediction

The database file is data/predictions.db (set FT_PREDICTION_DB to use another file, e.g. in tests).
SQLite needs no server, and every write is its own short transaction, so the dashboard and the
API can log at the same time.
"""

import json
import os
import sqlite3
from contextlib import closing
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

from src.utils.paths import DATA_DIR

DEFAULT_DB = DATA_DIR / "predictions.db"
MODELS = ("sales", "demand", "segment", "anomaly")
SOURCES = ("api", "dashboard", "cli", "stream")

SCHEMA = """
CREATE TABLE IF NOT EXISTS predictions (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    created_at  TEXT    NOT NULL,
    model       TEXT    NOT NULL,
    source      TEXT    NOT NULL,
    inputs      TEXT    NOT NULL,
    outputs     TEXT    NOT NULL,
    latency_ms  REAL    NOT NULL
);
CREATE INDEX IF NOT EXISTS ix_predictions_model ON predictions (model, created_at);
"""


def db_path():
    return Path(os.environ.get("FT_PREDICTION_DB", DEFAULT_DB))


def _connect():
    path = db_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(path, timeout=10)
    con.executescript(SCHEMA)
    return con


def _jsonable(value):
    """json.dumps fallback for numpy / pandas values."""
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return None if np.isnan(value) else float(value)
    if isinstance(value, (np.bool_,)):
        return bool(value)
    if isinstance(value, (pd.Timestamp, datetime)):
        return value.isoformat()
    if value is pd.NA or value is pd.NaT:
        return None
    return str(value)


def log_prediction(model, source, inputs, outputs, latency_ms):
    if model not in MODELS:
        raise ValueError(f"model must be one of {MODELS}")
    if source not in SOURCES:
        raise ValueError(f"source must be one of {SOURCES}")
    with closing(_connect()) as con, con:
        cur = con.execute(
            "INSERT INTO predictions (created_at, model, source, inputs, outputs, latency_ms) VALUES (?, ?, ?, ?, ?, ?)",
            (datetime.now().isoformat(timespec="milliseconds"), model, source,
             json.dumps(inputs, default=_jsonable), json.dumps(outputs, default=_jsonable), float(latency_ms)))
        return cur.lastrowid


def recent(limit=50, model=None):
    query = "SELECT id, created_at, model, source, inputs, outputs, latency_ms FROM predictions"
    params = []
    if model:
        query += " WHERE model = ?"
        params.append(model)
    query += " ORDER BY id DESC LIMIT ?"
    params.append(int(limit))
    with closing(_connect()) as con:
        out = pd.read_sql_query(query, con, params=params)
    out["created_at"] = pd.to_datetime(out["created_at"])
    return out


def summary():
    query = """
        SELECT model, source, COUNT(*) AS predictions, AVG(latency_ms) AS avg_latency_ms,
               MAX(created_at) AS last_prediction
        FROM predictions GROUP BY model, source ORDER BY model, source
    """
    with closing(_connect()) as con:
        out = pd.read_sql_query(query, con)
    out["last_prediction"] = pd.to_datetime(out["last_prediction"])
    return out


def clear():
    with closing(_connect()) as con, con:
        con.execute("DELETE FROM predictions")
