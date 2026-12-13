"""Make `import src...` work when pytest is launched from any folder, and keep tests off the real
prediction log: every test writes to its own temporary SQLite file."""

import sys
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


@pytest.fixture(autouse=True)
def isolated_prediction_log(tmp_path, monkeypatch):
    monkeypatch.setenv("FT_PREDICTION_DB", str(tmp_path / "predictions.db"))
    monkeypatch.delenv("FT_API_KEY", raising=False)
