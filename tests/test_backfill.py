from unittest.mock import patch, MagicMock

import pandas as pd
import numpy as np
import pytest


@pytest.fixture
def mock_bars():
    """Minimal mock bars for a single ticker."""
    dates = pd.bdate_range("2024-01-02", periods=5)
    return pd.DataFrame({
        "timestamp": dates,
        "ticker": "SPY",
        "open": [470.0] * 5,
        "high": [472.0] * 5,
        "low": [469.0] * 5,
        "close": [471.0] * 5,
        "volume": [80_000_000] * 5,
        "vwap": [470.5] * 5,
    })


def test_backfill_fetches_and_stores(tmp_db, mock_bars):
    from src.data.backfill import run_backfill
    from src.data.database import Database

    mock_results = {
        "SPY": mock_bars,
        "^VIX": mock_bars.assign(ticker="^VIX"),
        "^VIX9D": mock_bars.assign(ticker="^VIX9D"),
        "^VIX3M": mock_bars.assign(ticker="^VIX3M"),
        "TLT": mock_bars.assign(ticker="TLT"),
        "HYG": mock_bars.assign(ticker="HYG"),
        "LQD": mock_bars.assign(ticker="LQD"),
        "DXY=F": mock_bars.assign(ticker="DXY=F"),
    }

    with patch("src.data.backfill.fetch_all_historical", return_value=mock_results):
        run_backfill(
            db_path=tmp_db,
            tickers=list(mock_results.keys()),
            start="2024-01-01",
        )

    db = Database(tmp_db)
    spy_bars = db.get_bars("SPY")
    assert len(spy_bars) == 5

    vix_bars = db.get_bars("^VIX")
    assert len(vix_bars) == 5
    db.close()


def test_backfill_is_idempotent(tmp_db, mock_bars):
    from src.data.backfill import run_backfill

    mock_results = {
        "SPY": mock_bars,
        "^VIX": mock_bars.assign(ticker="^VIX"),
        "^VIX9D": mock_bars.assign(ticker="^VIX9D"),
        "^VIX3M": mock_bars.assign(ticker="^VIX3M"),
        "TLT": mock_bars.assign(ticker="TLT"),
        "HYG": mock_bars.assign(ticker="HYG"),
        "LQD": mock_bars.assign(ticker="LQD"),
        "DXY=F": mock_bars.assign(ticker="DXY=F"),
    }

    with patch("src.data.backfill.fetch_all_historical", return_value=mock_results):
        run_backfill(db_path=tmp_db, tickers=list(mock_results.keys()), start="2024-01-01")
        run_backfill(db_path=tmp_db, tickers=list(mock_results.keys()), start="2024-01-01")

    from src.data.database import Database
    db = Database(tmp_db)
    assert len(db.get_bars("SPY")) == 5  # Not 10
    db.close()
