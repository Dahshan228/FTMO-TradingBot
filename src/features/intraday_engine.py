from __future__ import annotations

"""Intraday feature engine for 15-min bar trading.

Designed for US500 CFD on 23/5 sessions. Features cover:
  - Multi-horizon returns (15m, 30m, 1h, 4h, 1d)
  - Volatility / range (ATR%, realized vol, ATR percentile)
  - Mean-reversion (Bollinger %B, RSI, close position in 20-bar window)
  - Momentum (rate of change at multiple lookbacks)
  - Volume (z-score, change ratio)
  - Time of day (cyclical sin/cos for hour, day-of-week)
  - Session structure (distance from rolling 96-bar VWAP, % through current 24h)

Deliberately price-action only for v1 — cross-asset macros (VIX, TLT)
require intraday data we don't have or daily-ffill which dilutes the
intraday signal. Add macros in v2 if v1 shows promise.

Output: a DataFrame with one row per input bar, plus columns for each
feature. NaN rows (insufficient lookback) are returned and the caller
filters them out before training.
"""

import numpy as np
import pandas as pd


def _atr_pct(bars: pd.DataFrame, window: int = 14) -> pd.Series:
    """N-bar ATR expressed as % of close."""
    high = bars["high"]
    low = bars["low"]
    close = bars["close"]
    prev_close = close.shift(1)
    tr = pd.concat(
        [high - low, (high - prev_close).abs(), (low - prev_close).abs()],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(window=window, min_periods=window).mean()
    return atr / close


def _rsi(close: pd.Series, window: int = 14) -> pd.Series:
    delta = close.diff()
    gain = delta.where(delta > 0, 0.0).rolling(window).mean()
    loss = (-delta.where(delta < 0, 0.0)).rolling(window).mean()
    rs = gain / loss.replace(0, np.nan)
    return 100 - (100 / (1 + rs))


def _bb_pct(close: pd.Series, window: int = 20, num_std: float = 2.0) -> pd.Series:
    """Bollinger %B: position of close within bands. 0 = lower band, 1 = upper band."""
    mid = close.rolling(window).mean()
    std = close.rolling(window).std()
    upper = mid + num_std * std
    lower = mid - num_std * std
    return (close - lower) / (upper - lower)


def _zscore(s: pd.Series, window: int) -> pd.Series:
    mean = s.rolling(window).mean()
    std = s.rolling(window).std()
    return (s - mean) / std


def _rolling_vwap(bars: pd.DataFrame, window: int = 96) -> pd.Series:
    """Rolling VWAP over the last `window` bars (default 96 = 1 trading day at M15)."""
    typical = (bars["high"] + bars["low"] + bars["close"]) / 3.0
    pv = typical * bars["volume"]
    return pv.rolling(window, min_periods=window // 2).sum() / bars["volume"].rolling(
        window, min_periods=window // 2
    ).sum()


def compute_intraday_features(bars: pd.DataFrame) -> pd.DataFrame:
    """Compute all intraday features.

    Args:
        bars: DataFrame with columns timestamp, open, high, low, close, volume.
              Must be sorted ascending by timestamp. timestamp must be tz-aware UTC.

    Returns:
        DataFrame with timestamp + all feature columns. Same row count as input.
        Early rows have NaN where lookback insufficient — caller filters.
    """
    if not isinstance(bars.index, pd.RangeIndex):
        bars = bars.reset_index(drop=True)

    close = bars["close"]
    out = pd.DataFrame({"timestamp": bars["timestamp"]})

    # --- Multi-horizon returns (log) ---
    log_close = np.log(close)
    out["ret_15m"] = log_close.diff(1)
    out["ret_30m"] = log_close.diff(2)
    out["ret_1h"] = log_close.diff(4)
    out["ret_4h"] = log_close.diff(16)
    out["ret_1d"] = log_close.diff(96)

    # --- Volatility / range ---
    atr_pct = _atr_pct(bars, window=14)
    out["atr_pct"] = atr_pct
    # 60-day rolling rank of ATR (0=lowest, 1=highest in last 60 sessions = ~5760 bars)
    out["atr_pct_rank_60d"] = atr_pct.rolling(5760, min_periods=192).rank(pct=True)
    out["realized_vol_4h"] = log_close.diff().rolling(16).std()

    # --- Mean reversion ---
    out["bb_pct_20"] = _bb_pct(close, window=20)
    out["rsi_14"] = _rsi(close, window=14)
    high_20 = bars["high"].rolling(20).max()
    low_20 = bars["low"].rolling(20).min()
    out["close_pos_20"] = (close - low_20) / (high_20 - low_20).replace(0, np.nan)

    # --- Momentum ---
    out["mom_3"] = close.pct_change(3)
    out["mom_10"] = close.pct_change(10)

    # --- Volume (skipped: most CFD broker feeds report 0 volume on 90%+ of
    # bars, making volume features pure NaN. Re-enable when running against
    # a feed with real volume — most likely an FTMO Funded server, not Free
    # Trial demo). ---

    # --- Time-of-day cyclical encoding ---
    ts = pd.to_datetime(bars["timestamp"], utc=True)
    hours = ts.dt.hour + ts.dt.minute / 60.0
    out["hour_sin"] = np.sin(2 * np.pi * hours / 24.0)
    out["hour_cos"] = np.cos(2 * np.pi * hours / 24.0)
    dow = ts.dt.dayofweek.astype(float)
    out["dow_sin"] = np.sin(2 * np.pi * dow / 7.0)
    out["dow_cos"] = np.cos(2 * np.pi * dow / 7.0)

    # --- Session structure ---
    # VWAP deviation skipped — requires non-zero volume; broker CFD feeds
    # often report 0 volume on most bars. Re-enable on a real-volume feed.
    # Distance from rolling 24h high/low (open-range-breakout proxy)
    high_96 = bars["high"].rolling(96).max()
    low_96 = bars["low"].rolling(96).min()
    out["pct_from_24h_high"] = (close - high_96) / high_96
    out["pct_from_24h_low"] = (close - low_96) / low_96

    return out


FEATURE_COLUMNS = [
    "ret_15m", "ret_30m", "ret_1h", "ret_4h", "ret_1d",
    "atr_pct", "atr_pct_rank_60d", "realized_vol_4h",
    "bb_pct_20", "rsi_14", "close_pos_20",
    "mom_3", "mom_10",
    "hour_sin", "hour_cos", "dow_sin", "dow_cos",
    "pct_from_24h_high", "pct_from_24h_low",
]
