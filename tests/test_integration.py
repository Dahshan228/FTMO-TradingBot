"""Integration test: config → fetch → store → features → labels.

Uses mock data (no network calls). Validates the full Phase 1 pipeline
produces valid features and labels from raw bars.
"""
from unittest.mock import patch

import pandas as pd
import numpy as np
import pytest


@pytest.fixture
def realistic_bars():
    """260 trading days of realistic multi-ticker data.

    Bumped from 60 → 260 because regime_score needs SMA-200 warmup (200 days)
    and vol_zscore_60d / skew_zscore_60d need 60-day rolling stats. With only
    60 rows the dropna filter would empty the dataset.
    """
    np.random.seed(123)
    n = 260
    dates = pd.bdate_range("2024-01-02", periods=n)

    spy_close = 470 + np.cumsum(np.random.randn(n) * 2)
    vix_close = np.clip(15 + np.cumsum(np.random.randn(n) * 0.5), 10, 40)
    vix9d_close = vix_close - np.abs(np.random.randn(n)) * 1
    vix3m_close = vix_close + np.abs(np.random.randn(n)) * 2

    tickers_data = {
        "SPY": spy_close,
        "^VIX": vix_close,
        "^VIX9D": vix9d_close,
        "^VIX3M": vix3m_close,
        "TLT": 95 + np.cumsum(np.random.randn(n) * 0.5),
        "HYG": 75 + np.cumsum(np.random.randn(n) * 0.3),
        "LQD": 110 + np.cumsum(np.random.randn(n) * 0.2),
        "DXY=F": 103 + np.cumsum(np.random.randn(n) * 0.3),
        # Options-implied series — production feature set requires both,
        # without them dropna() removes every row (vvix/skew columns are NaN).
        "^VVIX": np.clip(80 + np.cumsum(np.random.randn(n) * 1.5), 60, 130),
        "^SKEW": np.clip(130 + np.cumsum(np.random.randn(n) * 0.8), 110, 160),
    }

    bars = {}
    for ticker, close_arr in tickers_data.items():
        bars[ticker] = pd.DataFrame({
            "timestamp": dates,
            "ticker": ticker,
            "open": close_arr - np.random.rand(n) * 0.5,
            "high": close_arr + np.random.rand(n) * 1.5,
            "low": close_arr - np.random.rand(n) * 1.5,
            "close": close_arr,
            "volume": np.random.randint(1_000_000, 100_000_000, n),
            "vwap": close_arr + np.random.randn(n) * 0.1,
        })

    return bars


def test_full_pipeline_config_to_labels(tmp_db, realistic_bars):
    """End-to-end: config → backfill → features → labels."""
    from src.config import load_config
    from src.data.database import Database
    from src.data.backfill import run_backfill
    from src.features.engine import compute_features
    from src.features.labels import generate_labels

    # 1. Load config
    config = load_config()
    # model.type was removed as dead config; LightGBM hardcoded.
    assert "model" in config and "path" in config["model"]

    # 2. Store bars in DB (simulating backfill)
    db = Database(tmp_db)
    db.create_tables()
    for ticker, df in realistic_bars.items():
        db.insert_bars(df)

    # 3. Read bars back from DB
    bars_from_db = {}
    for ticker in realistic_bars.keys():
        bars_from_db[ticker] = db.get_bars(ticker)
    db.close()

    # Verify data round-trips correctly
    assert len(bars_from_db["SPY"]) == 260

    # 4. Compute features
    features = compute_features(bars_from_db)
    assert len(features) == 260

    # All 12 features present
    expected_features = config["model"]["features"]
    for feat in expected_features:
        assert feat in features.columns, f"Missing: {feat}"

    # No infinities
    numeric = features.select_dtypes(include=[np.number])
    assert not np.isinf(numeric.values).any()

    # 5. Generate labels
    labels = generate_labels(
        bars_from_db["SPY"],
        lookahead=config["model"]["lookahead_bars"],
        flat_zone_bps=config["model"]["flat_zone_bps"],
    )
    assert len(labels) == 260

    valid_labels = labels.dropna()
    # With adaptive labels (default atr_window=20), first 19 bars are NaN
    # warm-up, plus last lookahead bars are NaN. Check we got a reasonable
    # number of labels rather than exact count.
    assert len(valid_labels) > 0
    assert len(valid_labels) <= 260 - config["model"]["lookahead_bars"]
    assert set(valid_labels.unique()).issubset({"UP", "FLAT", "DOWN"})

    # 6. Features + labels can be joined
    features["label"] = labels.values
    training_data = features.dropna(subset=["label"] + expected_features)
    assert len(training_data) > 0
    assert len(training_data.columns) > 12  # 12 features + timestamp + label
