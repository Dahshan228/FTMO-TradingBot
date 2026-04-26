"""mt5_fetcher — historical OHLC fetcher via mt5.copy_rates_*."""
from __future__ import annotations

from datetime import date, datetime, timezone

import numpy as np
import pandas as pd
import pytest


def test_fetch_historical_returns_dataframe(mock_mt5):
    mock_mt5.copy_rates_range.return_value = np.array([
        (1714062600, 5500.0, 5505.0, 5498.0, 5503.0, 1000, 0, 0),
        (1714063500, 5503.0, 5510.0, 5502.0, 5508.0, 1100, 0, 0),
    ], dtype=[("time", "i8"), ("open", "f8"), ("high", "f8"), ("low", "f8"),
              ("close", "f8"), ("tick_volume", "i8"), ("spread", "i4"),
              ("real_volume", "i8")])

    from src.data.mt5_fetcher import fetch_historical_mt5
    df = fetch_historical_mt5(
        symbol="US500", timeframe="M15",
        start=date(2026, 4, 25), end=date(2026, 4, 26),
    )
    assert len(df) == 2
    assert list(df.columns) == ["timestamp", "open", "high", "low", "close", "volume"]
    assert df.iloc[0]["close"] == 5503.0


def test_fetch_historical_returns_empty_on_no_data(mock_mt5):
    mock_mt5.copy_rates_range.return_value = None
    from src.data.mt5_fetcher import fetch_historical_mt5
    df = fetch_historical_mt5(
        symbol="US500", timeframe="M15",
        start=date(2026, 4, 25), end=date(2026, 4, 26),
    )
    assert len(df) == 0
    assert list(df.columns) == ["timestamp", "open", "high", "low", "close", "volume"]


def test_multi_ticker_fetcher_routes_primary_to_mt5(mock_mt5, tmp_path, monkeypatch):
    """When primary_source='mt5', the primary ticker is fetched via MT5; macros via yfinance."""
    mock_mt5.copy_rates_range.return_value = np.array([
        (1714062600, 5500.0, 5505.0, 5498.0, 5503.0, 1000, 0, 0),
    ], dtype=[("time", "i8"), ("open", "f8"), ("high", "f8"), ("low", "f8"),
              ("close", "f8"), ("tick_volume", "i8"), ("spread", "i4"),
              ("real_volume", "i8")])

    yfinance_called_for = []

    def fake_yfinance_fetch(ticker, *args, **kwargs):
        yfinance_called_for.append(ticker)
        return pd.DataFrame({
            "timestamp": [datetime(2026, 4, 25, tzinfo=timezone.utc)],
            "open": [100.0], "high": [101.0], "low": [99.0],
            "close": [100.5], "volume": [1000],
        })

    # Patch the fetch_historical reference inside src.broker.live_data
    monkeypatch.setattr("src.broker.live_data.fetch_historical", fake_yfinance_fetch)

    from src.broker.live_data import MultiTickerFetcher
    fetcher = MultiTickerFetcher(
        tickers=["US500", "^VIX", "TLT"],
        primary_source="mt5",
        cache_dir=str(tmp_path),
    )
    result = fetcher.fetch()
    # Primary (US500) should NOT have hit yfinance
    assert "US500" not in yfinance_called_for
    # Macros should have hit yfinance
    assert "^VIX" in yfinance_called_for
    assert "TLT" in yfinance_called_for
