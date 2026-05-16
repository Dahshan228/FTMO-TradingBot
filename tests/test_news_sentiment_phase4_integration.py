"""Phase 4 integration test — news sentiment attaches into CPCV pipeline.

Verifies that `scripts/cpcv_validation._load_inputs` correctly accepts the
optional `sentiment_cache_path` and produces an enhanced feature DataFrame
with 4 additional columns. The full CPCV run is slow (10-20min) so we test
only the wiring, not the cross-validation execution.

Operator runs the full thing once the real GDELT cache is populated:
   python -m scripts.cpcv_validation --sentiment-cache data/gdelt_sentiment_daily.csv
"""
from __future__ import annotations

from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest


def _seed_test_bars(db_path: str) -> None:
    """Populate a test DB with synthetic OHLC bars for the tickers required
    by compute_features. 500 days is enough for the SMA200/feature warmup
    plus a usable test window."""
    import sqlite3
    rng = np.random.default_rng(7)
    n = 500
    dates = pd.bdate_range("2022-01-03", periods=n)
    conn = sqlite3.connect(db_path)
    conn.executescript(
        """
        CREATE TABLE IF NOT EXISTS bars (
            timestamp TEXT NOT NULL,
            ticker TEXT NOT NULL,
            open REAL, high REAL, low REAL, close REAL, volume REAL, vwap REAL,
            PRIMARY KEY (timestamp, ticker)
        );
        """
    )
    tickers = ["^GSPC", "^VIX", "^VIX9D", "^VIX3M", "TLT", "HYG", "LQD",
               "DXY=F", "^VVIX", "^SKEW"]
    rows = []
    for ticker in tickers:
        base = 100 if ticker == "^GSPC" else (15 if ticker == "^VIX" else 50)
        prices = base + np.cumsum(rng.normal(0.05, 0.5, n))
        for d, p in zip(dates, prices):
            rows.append((d.isoformat(), ticker, p, p + 0.5, p - 0.5, p,
                         100000.0, p))
    conn.executemany(
        "INSERT INTO bars (timestamp, ticker, open, high, low, close, volume, vwap) "
        "VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
        rows,
    )
    conn.commit()
    conn.close()


def _write_sentiment_cache(path: str, n_days: int = 600,
                           with_synthetic_marker: bool = True) -> None:
    rng = np.random.default_rng(11)
    dates = pd.date_range("2022-01-01", periods=n_days, freq="D")
    df = pd.DataFrame({
        "date": dates.strftime("%Y-%m-%d"),
        "n_buckets": rng.integers(70, 100, size=n_days),
        "avg_tone": rng.normal(0, 1.0, size=n_days).round(4),
        "std_tone": rng.uniform(0.5, 1.5, size=n_days).round(4),
    })
    if with_synthetic_marker:
        df["synthetic"] = True
    df.to_csv(path, index=False)


def test_cpcv_load_inputs_without_sentiment_unchanged(tmp_path):
    """Baseline: _load_inputs without sentiment_cache_path returns 22-feature
    DataFrame as before (back-compat check)."""
    db_path = tmp_path / "test.db"
    _seed_test_bars(str(db_path))

    config = {
        "data": {
            "db_path": str(db_path),
            "tickers": ["^VIX", "^VIX9D", "^VIX3M", "TLT", "HYG", "LQD",
                        "DXY=F", "^VVIX", "^SKEW"],
        },
        "model": {"lookahead_bars": 4, "flat_zone_bps": 50.0},
    }

    from scripts.cpcv_validation import _load_inputs
    features_df, labels, ohlc_df, atr = _load_inputs(config)
    feature_cols = [c for c in features_df.columns if c != "timestamp"]
    assert len(feature_cols) == 22, (
        f"Expected 22 baseline features, got {len(feature_cols)}: {feature_cols}"
    )
    # No sentiment columns when no cache path provided
    for col in ["news_tone", "news_tone_5d", "news_tone_zscore_60d",
                "news_volume_zscore"]:
        assert col not in feature_cols, f"Sentiment col {col} appeared without cache"


def test_cpcv_load_inputs_with_sentiment_adds_four_features(tmp_path):
    """When sentiment_cache_path is provided, _load_inputs returns
    22+4 = 26 features."""
    db_path = tmp_path / "test.db"
    sent_path = tmp_path / "sent.csv"
    _seed_test_bars(str(db_path))
    _write_sentiment_cache(str(sent_path), n_days=600, with_synthetic_marker=False)

    config = {
        "data": {
            "db_path": str(db_path),
            "tickers": ["^VIX", "^VIX9D", "^VIX3M", "TLT", "HYG", "LQD",
                        "DXY=F", "^VVIX", "^SKEW"],
        },
        "model": {"lookahead_bars": 4, "flat_zone_bps": 50.0},
    }

    from scripts.cpcv_validation import _load_inputs
    features_df, labels, ohlc_df, atr = _load_inputs(
        config, sentiment_cache_path=str(sent_path),
    )
    feature_cols = [c for c in features_df.columns if c != "timestamp"]
    assert len(feature_cols) == 26, (
        f"Expected 26 features (22 + 4 sentiment), got {len(feature_cols)}"
    )
    for col in ["news_tone", "news_tone_5d", "news_tone_zscore_60d",
                "news_volume_zscore"]:
        assert col in feature_cols, f"Missing sentiment column {col}"


def test_cpcv_load_inputs_synthetic_marker_logged(tmp_path, caplog):
    """Synthetic cache must trigger a WARNING log so the CPCV report
    consumer knows to flag the result as research-only."""
    import logging
    db_path = tmp_path / "test.db"
    sent_path = tmp_path / "sent_syn.csv"
    _seed_test_bars(str(db_path))
    _write_sentiment_cache(str(sent_path), n_days=600, with_synthetic_marker=True)

    config = {
        "data": {
            "db_path": str(db_path),
            "tickers": ["^VIX", "^VIX9D", "^VIX3M", "TLT", "HYG", "LQD",
                        "DXY=F", "^VVIX", "^SKEW"],
        },
        "model": {"lookahead_bars": 4, "flat_zone_bps": 50.0},
    }

    from scripts.cpcv_validation import _load_inputs
    caplog.clear()
    with caplog.at_level(logging.WARNING, logger="cpcv"):
        _load_inputs(config, sentiment_cache_path=str(sent_path))

    log_text = " ".join(r.getMessage() for r in caplog.records)
    assert "SYNTHETIC" in log_text, (
        f"Synthetic marker must log a warning. Caught logs: {log_text}"
    )
