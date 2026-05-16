"""Phase 2 of news-sentiment NLP track — feature pipeline tests.

Tests the pure functions in src/features/news_sentiment.py without requiring
the live GDELT cache. Uses tmp_path fixtures with synthetic shape that
matches what `scripts/generate_synthetic_gdelt.py` and the real fetcher both
emit.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.features.news_sentiment import (
    compute_sentiment_features,
    is_synthetic_cache,
    load_sentiment_cache,
)


def _write_test_cache(path, n_days=100, with_synthetic_marker=False):
    rng = np.random.default_rng(42)
    dates = pd.date_range("2024-01-01", periods=n_days, freq="D")
    df = pd.DataFrame({
        "date": dates.strftime("%Y-%m-%d"),
        "n_buckets": rng.integers(50, 100, size=n_days),
        "avg_tone": rng.normal(0, 1.0, size=n_days).round(4),
        "std_tone": rng.uniform(0.5, 2.0, size=n_days).round(4),
    })
    if with_synthetic_marker:
        df["synthetic"] = True
    df.to_csv(path, index=False)


def test_load_sentiment_cache_basic(tmp_path):
    path = tmp_path / "sentiment.csv"
    _write_test_cache(path, n_days=10)
    df = load_sentiment_cache(path)
    assert len(df) == 10
    assert "timestamp" in df.columns
    assert "avg_tone" in df.columns
    assert "n_buckets" in df.columns
    # Sorted ascending
    assert df["timestamp"].is_monotonic_increasing


def test_load_sentiment_cache_missing_file(tmp_path):
    with pytest.raises(FileNotFoundError, match="cache not found"):
        load_sentiment_cache(tmp_path / "nonexistent.csv")


def test_load_sentiment_cache_handles_duplicates(tmp_path):
    """Duplicate rows for the same date must collapse to one."""
    path = tmp_path / "dupes.csv"
    pd.DataFrame({
        "date": ["2024-01-01", "2024-01-01", "2024-01-02"],
        "n_buckets": [50, 60, 70],
        "avg_tone": [0.5, 0.6, 0.7],
        "std_tone": [1.0, 1.0, 1.0],
    }).to_csv(path, index=False)
    df = load_sentiment_cache(path)
    assert len(df) == 2


def test_is_synthetic_cache_detects_marker(tmp_path):
    real_path = tmp_path / "real.csv"
    syn_path = tmp_path / "synthetic.csv"
    _write_test_cache(real_path, n_days=5, with_synthetic_marker=False)
    _write_test_cache(syn_path, n_days=5, with_synthetic_marker=True)
    assert is_synthetic_cache(load_sentiment_cache(real_path)) is False
    assert is_synthetic_cache(load_sentiment_cache(syn_path)) is True


def test_compute_sentiment_features_shape(tmp_path):
    """Feature DataFrame must have exactly 4 columns and the right index."""
    path = tmp_path / "sent.csv"
    _write_test_cache(path, n_days=120)
    sent = load_sentiment_cache(path)
    target = pd.date_range("2024-01-15", periods=60, freq="B")  # 60 business days
    feats = compute_sentiment_features(sent, target)
    assert list(feats.columns) == [
        "news_tone", "news_tone_5d", "news_tone_zscore_60d", "news_volume_zscore",
    ]
    assert len(feats) == 60
    assert (feats.index == target).all()


def test_compute_sentiment_features_zscore_centers_zero(tmp_path):
    """For a stationary input, the z-score column should average ~0 over the
    long run after the warmup window. Verifies the rolling stats are working."""
    path = tmp_path / "stationary.csv"
    rng = np.random.default_rng(7)
    n = 200
    dates = pd.date_range("2024-01-01", periods=n)
    pd.DataFrame({
        "date": dates.strftime("%Y-%m-%d"),
        "n_buckets": rng.integers(80, 100, size=n),
        "avg_tone": rng.normal(0, 1, size=n).round(4),
        "std_tone": [1.0] * n,
    }).to_csv(path, index=False)
    sent = load_sentiment_cache(path)
    target = pd.DatetimeIndex(dates)
    feats = compute_sentiment_features(sent, target)
    # After 60d warmup the z-score average should be near 0 for a stationary
    # series. Use a wide tolerance — 200 samples is small.
    z_mean = feats["news_tone_zscore_60d"].dropna().mean()
    assert abs(z_mean) < 0.5, f"z-score not centered: mean={z_mean}"


def test_compute_sentiment_features_ffill_within_window(tmp_path):
    """Trading-calendar gaps (weekends, holidays) should ffill within
    max_gap_days. Beyond that window, NaN should propagate so downstream
    dropna drops the bar."""
    path = tmp_path / "sparse.csv"
    # Sentiment only on Mondays of 4 consecutive weeks
    sparse_dates = ["2024-01-01", "2024-01-08", "2024-01-15", "2024-01-22"]
    pd.DataFrame({
        "date": sparse_dates,
        "n_buckets": [80, 80, 80, 80],
        "avg_tone": [1.0, 2.0, 3.0, 4.0],
        "std_tone": [1.0, 1.0, 1.0, 1.0],
    }).to_csv(path, index=False)
    sent = load_sentiment_cache(path)
    # Target the Tuesday and Wednesday of each week — within 3-day ffill window
    target = pd.to_datetime([
        "2024-01-02", "2024-01-03",  # 1-2 days after the Jan 1 sentiment
        "2024-01-09", "2024-01-10",  # within window
    ])
    feats = compute_sentiment_features(sent, target, max_gap_days=3)
    # All should have valid ffilled tone
    assert feats["news_tone"].notna().all(), feats["news_tone"]
    # Jan 2 should reflect Jan 1's tone (1.0)
    assert feats.loc["2024-01-02", "news_tone"] == 1.0
    # Jan 10 should reflect Jan 8's tone (2.0)
    assert feats.loc["2024-01-10", "news_tone"] == 2.0


def test_compute_sentiment_features_stale_gap_produces_nan(tmp_path):
    """Past the ffill window, NaN must propagate so we don't train on stale news."""
    path = tmp_path / "very_sparse.csv"
    pd.DataFrame({
        "date": ["2024-01-01"],
        "n_buckets": [80], "avg_tone": [5.0], "std_tone": [1.0],
    }).to_csv(path, index=False)
    sent = load_sentiment_cache(path)
    # Target 10 days after — well past 3-day window
    target = pd.to_datetime(["2024-01-12"])
    feats = compute_sentiment_features(sent, target, max_gap_days=3)
    assert pd.isna(feats.iloc[0]["news_tone"]), (
        "Stale sentiment (>3d gap) should produce NaN, not stale ffilled value"
    )
