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

        assert bars == {}, "partial failure on first fetch (no cache) should fail closed"

    def test_uses_cached_copy_on_non_primary_failure(self):
        """Once cached, a non-primary ticker failure falls back to the last good copy."""
        tickers = ["SPY", "^VIX"]
        fail_vix = {"flag": False}

        def _flaky(ticker, start, end=None):
            if ticker == "^VIX" and fail_vix["flag"]:
                raise RuntimeError("VIX feed blip")
            return _fake_bars(ticker)

        with patch("src.broker.live_data.fetch_historical", side_effect=_flaky):
            fetcher = MultiTickerFetcher(tickers=tickers, lookback_days=30)
            first = fetcher.fetch()
            assert set(first.keys()) == set(tickers)
            # Force cache expiry so the next call re-fetches — simulate a new trading day.
            fetcher._cached_on = date.today() - timedelta(days=1)
            fail_vix["flag"] = True
            second = fetcher.fetch()

        assert set(second.keys()) == set(tickers), (
            "Non-primary failure should fall back to cached copy, not zero out signal"
        )
        assert not second["^VIX"].empty

    def test_primary_failure_with_stale_cache_fails_closed(self):
        """SPY cache older than max_staleness must not be reused on fetch failure."""
        tickers = ["SPY", "^VIX"]
        fail_spy = {"flag": False}

        def _flaky(ticker, start, end=None):
            if ticker == "SPY" and fail_spy["flag"]:
                raise RuntimeError("SPY feed down")
            return _fake_bars(ticker)

        with patch("src.broker.live_data.fetch_historical", side_effect=_flaky):
            fetcher = MultiTickerFetcher(tickers=tickers, lookback_days=30, max_staleness_days=1)
            fetcher.fetch()
            # Both SPY and the fetcher stamp aged past the staleness window.
            fetcher._cache_dates["SPY"] = date.today() - timedelta(days=5)
            fetcher._cached_on = date.today() - timedelta(days=1)
            fail_spy["flag"] = True
            result = fetcher.fetch()

        assert result == {}, "Stale primary cache must fail closed"

    def test_primary_failure_never_reuses_cache(self):
        """Primary fails closed even with a 1-day-old cache — no stale SPY ever."""
        tickers = ["SPY", "^VIX"]
        fail_spy = {"flag": False}

        def _flaky(ticker, start, end=None):
            if ticker == "SPY" and fail_spy["flag"]:
                raise RuntimeError("transient SPY hiccup")
            return _fake_bars(ticker)

        with patch("src.broker.live_data.fetch_historical", side_effect=_flaky):
            fetcher = MultiTickerFetcher(tickers=tickers, lookback_days=30)
            fetcher.fetch()
            fetcher._cached_on = date.today() - timedelta(days=1)
            fail_spy["flag"] = True
            result = fetcher.fetch()

        assert result == {}, "Primary ticker must fail closed on any fetch failure"

    def test_cache_expires_after_max_staleness(self):
        """A cached copy too old to reuse triggers fail-closed on the next outage."""
        tickers = ["SPY", "^VIX"]
        fail_vix = {"flag": False}

        def _flaky(ticker, start, end=None):
            if ticker == "^VIX" and fail_vix["flag"]:
                raise RuntimeError("still down")
            return _fake_bars(ticker)

        with patch("src.broker.live_data.fetch_historical", side_effect=_flaky):
            fetcher = MultiTickerFetcher(tickers=tickers, lookback_days=30, max_staleness_days=2)
            fetcher.fetch()
            # Age the VIX cache beyond the configured limit.
            fetcher._cache_dates["^VIX"] = date.today() - timedelta(days=10)
            fetcher._cached_on = date.today() - timedelta(days=1)
            fail_vix["flag"] = True
            result = fetcher.fetch()

        assert result == {}, "Cache older than max_staleness_days must not be reused"

    def test_primary_retries_on_transient_failure(self):
        """A transient SPY miss on the first attempt retries and recovers — an
        upstream blip should not fail the whole pull and trip the circuit."""
        tickers = ["SPY", "^VIX"]
        attempts = {"SPY": 0}

        def _flaky(ticker, start, end=None):
            if ticker == "SPY":
                attempts["SPY"] += 1
                if attempts["SPY"] < 2:
                    raise RuntimeError("transient SPY hiccup")
            return _fake_bars(ticker)

        with patch("src.broker.live_data.fetch_historical", side_effect=_flaky):
            fetcher = MultiTickerFetcher(
                tickers=tickers, lookback_days=30, primary_retry_backoff_s=0.0
            )
            result = fetcher.fetch()

        assert set(result.keys()) == set(tickers), "retry should have recovered SPY"
        assert attempts["SPY"] == 2, "expected exactly one retry"

    def test_primary_retry_exhausted_fails_closed(self):
        """After primary_max_attempts failures, the whole pull fails closed."""
        tickers = ["SPY", "^VIX"]
        attempts = {"SPY": 0}

        def _always_fail_spy(ticker, start, end=None):
            if ticker == "SPY":
                attempts["SPY"] += 1
                raise RuntimeError("SPY persistently down")
            return _fake_bars(ticker)

        with patch("src.broker.live_data.fetch_historical", side_effect=_always_fail_spy):
            fetcher = MultiTickerFetcher(
                tickers=tickers,
                lookback_days=30,
                primary_max_attempts=3,
                primary_retry_backoff_s=0.0,
            )
            result = fetcher.fetch()

        assert result == {}, "persistent primary failure must fail closed"
        assert attempts["SPY"] == 3, "should have attempted primary_max_attempts times"

    def test_secondary_ticker_not_retried(self):
        """Non-primary tickers fail on first empty so cache fallback kicks in fast."""
        tickers = ["SPY", "^VIX"]
        attempts = {"^VIX": 0}

        def _count_vix(ticker, start, end=None):
            if ticker == "^VIX":
                attempts["^VIX"] += 1
                raise RuntimeError("VIX down")
            return _fake_bars(ticker)

        with patch("src.broker.live_data.fetch_historical", side_effect=_count_vix):
            fetcher = MultiTickerFetcher(
                tickers=tickers,
                lookback_days=30,
                primary_max_attempts=3,
                primary_retry_backoff_s=0.0,
            )
            fetcher.fetch()

        assert attempts["^VIX"] == 1, "secondary must not use primary retry budget"

    def test_stale_tickers_tracked_after_fallback(self):
        """Operator needs to see which tickers came from cache + how stale."""
        tickers = ["SPY", "^VIX", "TLT"]
        fail_secondary = {"flag": False}

        def _flaky(ticker, start, end=None):
            if ticker in ("^VIX", "TLT") and fail_secondary["flag"]:
                raise RuntimeError("blip")
            return _fake_bars(ticker)

        with patch("src.broker.live_data.fetch_historical", side_effect=_flaky):
            fetcher = MultiTickerFetcher(tickers=tickers, lookback_days=30)
            first = fetcher.fetch()
            assert fetcher.last_stale_tickers == {}
            # Simulate a new day, then make the secondaries fail
            fetcher._cached_on = date.today() - timedelta(days=2)
            for t in ("^VIX", "TLT"):
                fetcher._cache_dates[t] = date.today() - timedelta(days=2)
            fail_secondary["flag"] = True
            second = fetcher.fetch()

        assert set(second.keys()) == set(tickers)
        # Both VIX and TLT served from cache with age >= 2 days
        assert set(fetcher.last_stale_tickers.keys()) == {"^VIX", "TLT"}
        assert all(age >= 1 for age in fetcher.last_stale_tickers.values())

    def test_stale_tickers_resets_on_clean_fetch(self):
        tickers = ["SPY", "^VIX"]
        with patch("src.broker.live_data.fetch_historical", side_effect=_fake_bars):
            fetcher = MultiTickerFetcher(tickers=tickers, lookback_days=30)
            fetcher.last_stale_tickers = {"^VIX": 2}  # leftover from prior call
            fetcher.fetch()
        assert fetcher.last_stale_tickers == {}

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
