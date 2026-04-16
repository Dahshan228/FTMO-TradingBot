from __future__ import annotations

"""Tests for src/broker/live_data.py — multi-ticker fetching for live features."""

from datetime import date, datetime, timedelta
from unittest.mock import MagicMock, patch

import numpy as np
import pandas as pd
import pytest

from src.broker.live_data import MultiTickerFetcher


def _fake_bars(ticker: str, start=None, end=None, n: int = 80) -> pd.DataFrame:
    rng = np.random.default_rng(hash(ticker) & 0xFFFFFFFF)
    dates = pd.bdate_range(end=pd.Timestamp.today().normalize(), periods=n)
    close = 100 + np.cumsum(rng.standard_normal(n))
    return pd.DataFrame({
        "timestamp": dates,
        "ticker": ticker,
        "open": close - rng.random(n),
        "high": close + rng.random(n),
        "low": close - rng.random(n),
        "close": close,
        "volume": rng.integers(1_000_000, 5_000_000, n),
        "vwap": close,
    })


class TestMultiTickerFetcher:
    def test_fetch_returns_dict_for_all_tickers(self):
        tickers = ["SPY", "^VIX", "^VIX9D", "^VIX3M", "TLT", "HYG", "LQD", "DXY=F"]
        with patch("src.broker.live_data.fetch_historical", side_effect=_fake_bars):
            fetcher = MultiTickerFetcher(tickers=tickers, lookback_days=90)
            bars = fetcher.fetch()
        assert set(bars.keys()) == set(tickers)
        for t in tickers:
            assert isinstance(bars[t], pd.DataFrame)
            assert not bars[t].empty
            assert {"timestamp", "open", "high", "low", "close", "volume"}.issubset(bars[t].columns)

    def test_caches_within_same_day(self):
        tickers = ["SPY", "TLT"]
        call_count = {"n": 0}

        def _counting(ticker, start, end=None):
            call_count["n"] += 1
            return _fake_bars(ticker)

        with patch("src.broker.live_data.fetch_historical", side_effect=_counting):
            fetcher = MultiTickerFetcher(tickers=tickers, lookback_days=60)
            fetcher.fetch()
            first = call_count["n"]
            fetcher.fetch()
            second = call_count["n"]

        assert first == len(tickers)
        assert second == first, "fetcher should cache intra-day and not refetch"

    def test_cache_expires_when_date_changes(self):
        tickers = ["SPY"]
        calls = {"n": 0}

        def _counting(ticker, start, end=None):
            calls["n"] += 1
            return _fake_bars(ticker)

        with patch("src.broker.live_data.fetch_historical", side_effect=_counting):
            fetcher = MultiTickerFetcher(tickers=tickers, lookback_days=30)
            fetcher.fetch()
            assert calls["n"] == 1
            # Force cache expiry by setting the stamp to yesterday
            fetcher._cached_on = date.today() - timedelta(days=1)
            fetcher.fetch()
            assert calls["n"] == 2

    def test_returns_empty_dict_on_partial_failure(self):
        tickers = ["SPY", "^VIX"]

        def _one_fails(ticker, start, end=None):
            if ticker == "^VIX":
                raise RuntimeError("network down")
            return _fake_bars(ticker)

        with patch("src.broker.live_data.fetch_historical", side_effect=_one_fails):
            fetcher = MultiTickerFetcher(tickers=tickers, lookback_days=30)
            bars = fetcher.fetch()

        assert bars == {}, "partial failure should return empty dict so caller falls back"

    def test_lookback_start_date_applied(self):
        """Fetcher should request roughly lookback_days of history."""
        tickers = ["SPY"]
        captured = {}

        def _capture(ticker, start, end=None):
            captured["start"] = start
            return _fake_bars(ticker)

        with patch("src.broker.live_data.fetch_historical", side_effect=_capture):
            fetcher = MultiTickerFetcher(tickers=tickers, lookback_days=90)
            fetcher.fetch()

        start_dt = pd.Timestamp(captured["start"])
        expected_min = pd.Timestamp.today() - pd.Timedelta(days=200)
        expected_max = pd.Timestamp.today() - pd.Timedelta(days=60)
        assert expected_min <= start_dt <= expected_max, f"start={start_dt} outside plausible window"
