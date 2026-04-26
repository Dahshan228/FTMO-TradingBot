from __future__ import annotations

"""Intraday label generation — predict forward return at horizon X bars,
classify into UP / FLAT / DOWN with an ATR-adaptive flat zone.

Same approach as the daily labels, but applied at intraday cadence with a
shorter forward window. Default 16 bars = 4 hours on M15 — long enough
to capture a directional move but short enough to fit many opportunities
per day.
"""

import numpy as np
import pandas as pd


def generate_intraday_labels(
    bars: pd.DataFrame,
    lookahead_bars: int = 16,
    flat_zone_atr_mult: float = 0.5,
    atr_window: int = 14,
) -> pd.Series:
    """Generate UP=1, FLAT=0, DOWN=-1 labels for each bar.

    The flat zone width is `flat_zone_atr_mult * atr_pct` — wider in volatile
    regimes (raises the bar for a directional call), narrower in calm.

    Args:
        bars: DataFrame with timestamp, open, high, low, close, volume.
        lookahead_bars: Forward horizon for return computation. Default 16
            (= 4 hours on M15).
        flat_zone_atr_mult: Multiplier on ATR% to size the flat zone.
            Default 0.5 means a forward return must exceed ~half-ATR to
            count as directional.
        atr_window: ATR computation window. Default 14.

    Returns:
        pd.Series of int labels (-1, 0, +1), aligned to input. Last
        `lookahead_bars` rows are NaN (no forward data).
    """
    close = bars["close"].astype(float)
    high = bars["high"].astype(float)
    low = bars["low"].astype(float)
    prev_close = close.shift(1)
    tr = pd.concat(
        [high - low, (high - prev_close).abs(), (low - prev_close).abs()],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(window=atr_window, min_periods=atr_window).mean()
    atr_pct = atr / close

    forward_return = close.shift(-lookahead_bars) / close - 1.0
    flat_threshold = flat_zone_atr_mult * atr_pct

    labels = pd.Series(0, index=close.index, dtype="float64")
    labels[forward_return > flat_threshold] = 1
    labels[forward_return < -flat_threshold] = -1
    # Last lookahead_bars rows have NaN forward_return -- mark NaN
    labels[forward_return.isna()] = np.nan
    # Rows where ATR is NaN (early bars) -- mark NaN too
    labels[atr_pct.isna()] = np.nan
    return labels
