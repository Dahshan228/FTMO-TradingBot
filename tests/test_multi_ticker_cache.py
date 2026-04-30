from __future__ import annotations

"""Tests for MultiTickerFetcher persistent cache.

Cold start after restart must serve cached bars — otherwise the first tick
re-fetches from scratch and any simultaneous yfinance outage trips the
fetch circuit immediately."""

import json
from datetime import date, timedelta
from pathlib import Path
from unittest.mock import patch

import pandas as pd
import pytest

from src.broker.live_data import MultiTickerFetcher, _safe_ticker_filename


def _sample_df(symbol: str, n: int = 5) -> pd.DataFrame:
    dates = pd.date_range("2026-04-01", periods=n, freq="B")
    return pd.DataFrame({
        "timestamp": dates,
        "open": [100.0] * n,
        "high": [101.0] * n,
        "low": [99.0] * n,
        "close": [100.5] * n,
        "volume": [1_000_000] * n,
    })


def test_safe_filename_maps_yfinance_symbols():
    assert _safe_ticker_filename("^VIX") == "_VIX"
    assert _safe_ticker_filename("DXY=F") == "DXY_F"
    assert _safe_ticker_filename("SPY") == "SPY"
    assert _safe_ticker_filename("^VIX9D") == "_VIX9D"


def test_persist_writes_parquet_and_index(tmp_path):
    f = MultiTickerFetcher(
        tickers=["SPY", "^VIX"],
        cache_dir=str(tmp_path),
    )
    f._cache = {"SPY": _sample_df("SPY"), "^VIX": _sample_df("^VIX")}
    f._cache_dates = {"SPY": date(2026, 4, 20), "^VIX": date(2026, 4, 20)}
    f._persist_cache()

    assert (tmp_path / "SPY.parquet").exists()
    assert (tmp_path / "_VIX.parquet").exists()
    index = json.loads((tmp_path / "index.json").read_text())
    assert index["SPY"] == "2026-04-20"
    assert index["^VIX"] == "2026-04-20"


def test_load_round_trip(tmp_path):
    # Write a cache. _cache_dates must reflect the parquet's actual latest
    # bar — DT12 cache validation rejects mismatches as evidence of a stale
    # write. _sample_df produces 5 business days starting 2026-04-01, so the
    # last bar is 2026-04-07.
    sample = _sample_df("SPY")
    latest = pd.Timestamp(sample["timestamp"].max()).date()
    f1 = MultiTickerFetcher(tickers=["SPY"], cache_dir=str(tmp_path))
    f1._cache = {"SPY": sample}
    f1._cache_dates = {"SPY": latest}
    f1._persist_cache()

    # New instance (simulating restart) reads it
    f2 = MultiTickerFetcher(tickers=["SPY"], cache_dir=str(tmp_path))
    assert "SPY" in f2._cache
    assert f2._cache_dates["SPY"] == latest
    # Frame round-trips
    assert len(f2._cache["SPY"]) == 5


def test_load_skips_corrupt_index(tmp_path):
    (tmp_path / "index.json").write_text("{not json")
    f = MultiTickerFetcher(tickers=["SPY"], cache_dir=str(tmp_path))
    assert f._cache == {}


def test_load_skips_missing_parquet(tmp_path):
    """Index references SPY but SPY.parquet is missing → skip that ticker."""
    (tmp_path / "index.json").write_text(json.dumps({"SPY": "2026-04-20"}))
    f = MultiTickerFetcher(tickers=["SPY"], cache_dir=str(tmp_path))
    assert "SPY" not in f._cache


def test_load_skips_tickers_not_in_current_config(tmp_path):
    """Switching providers (alpaca→mt5) leaves stale SPY.parquet in the
    cache dir alongside index.json's SPY entry. The new fetcher is
    configured with US500.sim, not SPY. Loading must skip SPY rather
    than rehydrate it (which would pollute self._cache and confuse
    downstream code that iterates over all cached tickers).
    """
    # Persist a SPY entry as if from a prior alpaca-mode run.
    spy_df = _sample_df("SPY")
    sample_date = pd.Timestamp(spy_df["timestamp"].max()).date()
    f_old = MultiTickerFetcher(tickers=["SPY"], cache_dir=str(tmp_path))
    f_old._cache = {"SPY": spy_df}
    f_old._cache_dates = {"SPY": sample_date}
    f_old._persist_cache()

    # Now create a fetcher in MT5-style config: SPY is NOT in tickers.
    f_new = MultiTickerFetcher(
        tickers=["US500.sim", "^VIX"], cache_dir=str(tmp_path),
    )
    assert "SPY" not in f_new._cache, (
        "stale SPY parquet from prior provider must NOT rehydrate when "
        "current fetcher's tickers list doesn't include SPY"
    )


def test_cache_dir_none_disables_persistence(tmp_path):
    f = MultiTickerFetcher(tickers=["SPY"], cache_dir=None)
    f._cache = {"SPY": _sample_df("SPY")}
    f._cache_dates = {"SPY": date(2026, 4, 20)}
    # Must not raise; must not write anything.
    f._persist_cache()
    # No files created in tmp_path
    assert list(tmp_path.iterdir()) == []


def test_successful_fetch_persists(tmp_path):
    """After fetch() lands, the cache should be on disk for the next restart."""
    f = MultiTickerFetcher(
        tickers=["SPY", "^VIX"],
        cache_dir=str(tmp_path),
        primary_max_attempts=1,
    )
    spy_df = _sample_df("SPY")
    vix_df = _sample_df("^VIX")

    def fake_fetch_historical(ticker, start=None):
        return spy_df if ticker == "SPY" else vix_df

    with patch("src.broker.live_data.fetch_historical", side_effect=fake_fetch_historical):
        result = f.fetch()
    assert "SPY" in result
    assert (tmp_path / "SPY.parquet").exists()
    assert (tmp_path / "_VIX.parquet").exists()
