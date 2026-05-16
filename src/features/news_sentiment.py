"""News-sentiment features for the equity bot.

Phase 2 of the news-sentiment NLP research track. Consumes the daily GDELT
cache produced by `scripts/fetch_gdelt_sentiment.py` (or the synthetic
stand-in `scripts/generate_synthetic_gdelt.py` while the real fetch is
rate-limited).

Four features computed from the cache:

  news_tone           : today's avg_tone (raw level, range typically [-7, +3])
  news_tone_5d        : 5-day rolling mean of avg_tone (smooths daily noise)
  news_tone_zscore_60d: 60-day rolling z-score of avg_tone (captures regime
                        shifts; extreme values mark crisis or euphoria)
  news_volume_zscore  : 60-day rolling z-score of n_buckets (article volume
                        spikes correlate with major news events / volatility)

Design: kept as a separate module rather than added to features/engine.py
because (a) the data source is orthogonal to the existing market-data
features, (b) the cache might not be present in all environments (research,
test fixtures), (c) the operator can disable the news track by skipping
this join without touching engine.py.

Join semantics: news cache is indexed by calendar date; we reindex to the
SPY trading calendar using forward-fill within a 3-day window. News from a
weekend is propagated to Monday; gaps longer than 3 days produce NaN so
downstream dropna filters bars with stale-sentiment.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

# Match the satellite-feed gap limit used in engine.py — stale sentiment past
# this window should drop the bar rather than train on last-week's news.
_MAX_SENTIMENT_GAP_DAYS = 3

# Z-score windows. 60d matches the existing vol_zscore_60d / skew_zscore_60d
# windows in engine.py for consistency.
_ZSCORE_WINDOW = 60
_SMOOTH_WINDOW = 5


def load_sentiment_cache(path: str | Path) -> pd.DataFrame:
    """Load the daily GDELT sentiment cache.

    Returns a DataFrame indexed by timestamp (datetime64) with columns
    avg_tone, std_tone, n_buckets. If the cache contains a `synthetic`
    column, it's preserved so callers can refuse to promote a model
    trained on synthetic data.

    Raises FileNotFoundError if the cache doesn't exist — phase 1 must
    have produced it before phase 2 can run.
    """
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(
            f"News-sentiment cache not found at {p}. Run "
            f"`python -m scripts.fetch_gdelt_sentiment` (live) or "
            f"`python -m scripts.generate_synthetic_gdelt` (synthetic) first."
        )
    df = pd.read_csv(p, parse_dates=["date"])
    df = df.rename(columns={"date": "timestamp"})
    df["timestamp"] = pd.to_datetime(df["timestamp"]).dt.tz_localize(None)
    df = df.sort_values("timestamp").drop_duplicates("timestamp").reset_index(drop=True)
    return df


def is_synthetic_cache(df: pd.DataFrame) -> bool:
    """Return True if the cache was generated synthetically (Phase 1 fallback).

    Used by training pipelines to gate model promotion: synthetic-trained
    models must NOT be promoted to production. The marker column is set by
    `scripts/generate_synthetic_gdelt.py` and absent from the real fetcher's
    output.
    """
    if "synthetic" not in df.columns:
        return False
    return bool(df["synthetic"].any())


def compute_sentiment_features(
    sentiment: pd.DataFrame,
    target_index: pd.DatetimeIndex,
    max_gap_days: int = _MAX_SENTIMENT_GAP_DAYS,
) -> pd.DataFrame:
    """Compute 4 daily sentiment features aligned to target_index.

    Args:
        sentiment: DataFrame from load_sentiment_cache. Must have timestamp,
                   avg_tone, n_buckets columns.
        target_index: Trading-calendar DatetimeIndex (e.g., SPY bar timestamps).
        max_gap_days: Max forward-fill window (default 3, matching satellite
                      features in engine.py).

    Returns:
        DataFrame indexed by target_index with columns:
            news_tone, news_tone_5d, news_tone_zscore_60d, news_volume_zscore
        Rows past the ffill window remain NaN so downstream dropna catches
        truly-stale-sentiment bars.
    """
    sent = sentiment.set_index("timestamp").sort_index()
    # Build a continuous daily index spanning source.min → target.max, ffill on
    # THAT (using calendar-day gap counting), then reindex to the target.
    # We can't use reindex(method='ffill', limit=...) directly against the
    # target because its `limit` counts consecutive output rows — for a sparse
    # target with multi-day gaps that becomes "ffill forever" rather than
    # "ffill within N calendar days". The two-step build measures the gap
    # in days, which is what max_gap_days is documented to mean.
    if sent.empty:
        empty_index = pd.DatetimeIndex([])
        tone = pd.Series(dtype=float, index=target_index)
        volume = pd.Series(dtype=float, index=target_index)
    else:
        spanning_start = min(sent.index.min(), target_index.min())
        spanning_end = max(sent.index.max(), target_index.max())
        daily_index = pd.date_range(spanning_start, spanning_end, freq="D")
        tone_daily = sent["avg_tone"].reindex(daily_index).ffill(limit=max_gap_days)
        volume_daily = sent["n_buckets"].reindex(daily_index).ffill(limit=max_gap_days).astype(float)
        tone = tone_daily.reindex(target_index)
        volume = volume_daily.reindex(target_index)

    out = pd.DataFrame(index=target_index)
    # Feature 1: raw daily tone.
    out["news_tone"] = tone

    # Feature 2: 5-day smoothed tone. Daily news is noisy; the 5d window
    # captures the prevailing narrative without losing reactivity to shocks.
    # min_periods=2 so we get a usable signal after just 2 days of cache.
    out["news_tone_5d"] = tone.rolling(_SMOOTH_WINDOW, min_periods=2).mean()

    # Feature 3: 60d z-score of raw tone. Extreme values (>|2|) mark crisis or
    # euphoria — strongest signal value. Same min_periods + epsilon-floor
    # pattern as vol_zscore_60d in engine.py.
    tone_mean = tone.rolling(_ZSCORE_WINDOW, min_periods=20).mean()
    tone_std = tone.rolling(_ZSCORE_WINDOW, min_periods=20).std().clip(lower=1e-8)
    out["news_tone_zscore_60d"] = (tone - tone_mean) / tone_std

    # Feature 4: 60d z-score of article volume. Volume spikes (n_buckets way
    # above trailing mean) correlate with major events even when tone itself
    # hasn't yet moved decisively in either direction. Captures news ATTENTION
    # separate from news SENTIMENT.
    vol_mean = volume.rolling(_ZSCORE_WINDOW, min_periods=20).mean()
    vol_std = volume.rolling(_ZSCORE_WINDOW, min_periods=20).std().clip(lower=1e-8)
    out["news_volume_zscore"] = (volume - vol_mean) / vol_std

    # Clamp infinities (from a degenerate zero-std stretch slipping past the
    # epsilon clip) to NaN so downstream dropna catches them.
    out = out.replace([np.inf, -np.inf], np.nan)
    return out
