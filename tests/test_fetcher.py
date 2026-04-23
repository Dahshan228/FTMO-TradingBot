from unittest.mock import patch, MagicMock
from datetime import date

import pandas as pd
import numpy as np
import pytest


@pytest.fixture
def mock_yf_data():
    """Fake yfinance download result for SPY."""
    dates = pd.bdate_range("2024-01-02", periods=5)
    return pd.DataFrame({
        "Open": [470.0, 471.0, 472.0, 471.5, 473.0],
        "High": [472.0, 473.0, 474.0, 473.5, 475.0],
        "Low": [469.0, 470.0, 471.0, 470.5, 472.0],
        "Close": [471.0, 472.0, 471.5, 473.0, 474.0],
        "Volume": [80_000_000, 75_000_000, 82_000_000, 78_000_000, 85_000_000],
    }, index=dates)


def test_fetch_historical_returns_dataframe(mock_yf_data):
    from src.data.fetcher import fetch_historical

    with patch("src.data.fetcher.yf.download", return_value=mock_yf_data):
        result = fetch_historical("SPY", start="2024-01-01", end="2024-01-10")

    assert isinstance(result, pd.DataFrame)
    assert len(result) == 5
    assert "ticker" in result.columns
    assert result["ticker"].iloc[0] == "SPY"


def test_fetch_historical_has_correct_columns(mock_yf_data):
    from src.data.fetcher import fetch_historical

    with patch("src.data.fetcher.yf.download", return_value=mock_yf_data):
        result = fetch_historical("SPY", start="2024-01-01", end="2024-01-10")

    expected_cols = ["timestamp", "ticker", "open", "high", "low", "close", "volume", "vwap"]
    assert list(result.columns) == expected_cols


def test_fetch_historical_empty_returns_empty(mock_yf_data):
    from src.data.fetcher import fetch_historical

    empty_df = pd.DataFrame()
    with patch("src.data.fetcher.yf.download", return_value=empty_df):
        result = fetch_historical("SPY", start="2024-01-01", end="2024-01-10")

    assert isinstance(result, pd.DataFrame)
    assert len(result) == 0


def test_fetch_historical_default_auto_adjust_is_false(mock_yf_data):
    """Training fetch must not dividend-adjust by default — Alpaca live bars are raw,
    and mismatched adjustment skews ATR / features / labels vs live fills."""
    from src.data.fetcher import fetch_historical

    with patch("src.data.fetcher.yf.download", return_value=mock_yf_data) as mock_dl:
        fetch_historical("SPY", start="2024-01-01", end="2024-01-10")

    assert mock_dl.call_args.kwargs["auto_adjust"] is False


def test_fetch_historical_honors_auto_adjust_override(mock_yf_data):
    """Callers can opt into split+dividend adjustment if their history spans splits."""
    from src.data.fetcher import fetch_historical

    with patch("src.data.fetcher.yf.download", return_value=mock_yf_data) as mock_dl:
        fetch_historical("SPY", start="1990-01-01", end="2024-01-10", auto_adjust=True)

    assert mock_dl.call_args.kwargs["auto_adjust"] is True


def test_fetch_all_tickers(mock_yf_data):
    from src.data.fetcher import fetch_all_historical

    with patch("src.data.fetcher.fetch_historical", return_value=mock_yf_data.assign(ticker="SPY")) as mock_fetch:
        tickers = ["SPY", "^VIX"]
        results = fetch_all_historical(tickers, start="2024-01-01", end="2024-01-10")

    assert mock_fetch.call_count == 2
    assert isinstance(results, dict)
    assert "SPY" in results
    assert "^VIX" in results
