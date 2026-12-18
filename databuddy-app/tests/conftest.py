import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src import config  # noqa: E402
from src.tools import data_tools  # noqa: E402


@pytest.fixture(autouse=True)
def isolated(tmp_path, monkeypatch):
    """Every test gets its own CSV, outputs folder and ticket store."""
    monkeypatch.setattr(config, "DATA_PATH", tmp_path / "data" / "sales.csv")
    monkeypatch.setattr(config, "OUTPUT_DIR", tmp_path / "outputs")
    monkeypatch.setattr(config, "TICKETS_PATH", tmp_path / "tickets" / "tickets.json")
    monkeypatch.setattr(config, "ROOT", tmp_path)
    data_tools.reload_data()
    yield
    data_tools.reload_data()
