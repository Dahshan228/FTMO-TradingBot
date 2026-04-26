"""backfill --primary GSPC stores under symbol='^GSPC' for retraining."""
from __future__ import annotations

import pandas as pd
import pytest

from src.data.database import Database


def test_backfill_with_primary_GSPC_stores_under_correct_symbol(tmp_path, monkeypatch):
    db_path = str(tmp_path / "test.db")
    db = Database(db_path)
    db.create_tables()

    monkeypatch.setattr("src.data.backfill.load_config", lambda: {
        "data": {
            "tickers": ["SPY", "^VIX", "TLT"],
            "history_start": "2020-01-01",
            "db_path": db_path,
            "auto_adjust": False,
        },
    })

    fetched_for = []
    def fake_fetch(ticker, *args, **kwargs):
        fetched_for.append(ticker)
        return pd.DataFrame({
            "timestamp": pd.date_range("2020-01-02", periods=5, freq="D", tz="UTC"),
            "open": [3000.0] * 5, "high": [3010.0] * 5, "low": [2990.0] * 5,
            "close": [3005.0] * 5, "volume": [1000] * 5,
        })
    monkeypatch.setattr("src.data.backfill.fetch_historical", fake_fetch)

    from src.data.backfill import main
    main(["--primary", "GSPC"])

    # ^GSPC should be first in the fetch order
    assert fetched_for[0] == "^GSPC"
    # ^GSPC rows are stored
    with db.get_connection() as conn:
        cursor = conn.cursor()
        cursor.execute("SELECT COUNT(*) FROM bars WHERE ticker = '^GSPC'")
        count = cursor.fetchone()[0]
        assert count == 5


def test_backfill_without_primary_uses_config_order(tmp_path, monkeypatch):
    db_path = str(tmp_path / "test.db")
    db = Database(db_path)
    db.create_tables()

    monkeypatch.setattr("src.data.backfill.load_config", lambda: {
        "data": {
            "tickers": ["SPY", "^VIX"],
            "history_start": "2020-01-01",
            "db_path": db_path,
            "auto_adjust": False,
        },
    })

    fetched_for = []
    def fake_fetch(ticker, *args, **kwargs):
        fetched_for.append(ticker)
        return pd.DataFrame({
            "timestamp": pd.date_range("2020-01-02", periods=2, freq="D", tz="UTC"),
            "open": [400.0] * 2, "high": [401.0] * 2, "low": [399.0] * 2,
            "close": [400.5] * 2, "volume": [1000] * 2,
        })
    monkeypatch.setattr("src.data.backfill.fetch_historical", fake_fetch)

    from src.data.backfill import main
    main([])  # no --primary

    # SPY first (config order preserved)
    assert fetched_for[0] == "SPY"


def test_backfill_with_primary_already_in_list_promotes_to_first(tmp_path, monkeypatch):
    db_path = str(tmp_path / "test.db")
    db = Database(db_path)
    db.create_tables()

    monkeypatch.setattr("src.data.backfill.load_config", lambda: {
        "data": {
            "tickers": ["SPY", "^GSPC", "^VIX"],
            "history_start": "2020-01-01",
            "db_path": db_path,
            "auto_adjust": False,
        },
    })

    fetched_for = []
    def fake_fetch(ticker, *args, **kwargs):
        fetched_for.append(ticker)
        return pd.DataFrame({
            "timestamp": pd.date_range("2020-01-02", periods=2, freq="D", tz="UTC"),
            "open": [3000.0] * 2, "high": [3010.0] * 2, "low": [2990.0] * 2,
            "close": [3005.0] * 2, "volume": [1000] * 2,
        })
    monkeypatch.setattr("src.data.backfill.fetch_historical", fake_fetch)

    from src.data.backfill import main
    main(["--primary", "GSPC"])

    # ^GSPC promoted to first; SPY and ^VIX still in list (no duplicates)
    assert fetched_for[0] == "^GSPC"
    assert fetched_for.count("^GSPC") == 1
    assert "SPY" in fetched_for
    assert "^VIX" in fetched_for
