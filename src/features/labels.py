import numpy as np
import pandas as pd


def generate_labels(
    bars: pd.DataFrame,
    lookahead: int = 4,
    flat_zone_bps: float = 10,
    atr_window: int | None = 20,
) -> pd.Series:
    """Generate UP/FLAT/DOWN labels based on forward-looking returns.

    The flat zone threshold can be static or volatility-adaptive.  When
    ``atr_window`` is set (default 20), the threshold scales with the
    rolling ATR so that the dead zone widens in high-vol regimes and
    tightens in low-vol regimes:

        threshold_i = base_bps * (ATR_i / median_ATR)

    Pass ``atr_window=None`` to use the original fixed-threshold mode.

    Args:
        bars: DataFrame with 'close', 'high', 'low' columns.
        lookahead: Number of bars to look ahead for return calculation.
        flat_zone_bps: Base flat-zone threshold in basis points.
        atr_window: Rolling ATR window for adaptive threshold.
                    ``None`` disables adaptive mode (fixed threshold).

    Returns:
        Series of labels ("UP", "FLAT", "DOWN") with NaN for last
        ``lookahead`` rows (and ATR warm-up rows when adaptive).
    """
    close = bars["close"].values
    n = len(close)
    labels = pd.Series([np.nan] * n, dtype=object, name="label")

    base_threshold = flat_zone_bps / 10_000  # Convert bps to decimal

    if atr_window is not None:
        thresholds = _adaptive_thresholds(bars, base_threshold, atr_window)
    else:
        thresholds = np.full(n, base_threshold)

    for i in range(n - lookahead):
        t = thresholds[i]
        if np.isnan(t):
            continue  # ATR warm-up period

        future_return = (close[i + lookahead] - close[i]) / close[i]

        if future_return > t:
            labels.iloc[i] = "UP"
        elif future_return < -t:
            labels.iloc[i] = "DOWN"
        else:
            labels.iloc[i] = "FLAT"

    return labels


def _adaptive_thresholds(
    bars: pd.DataFrame, base_threshold: float, atr_window: int
) -> np.ndarray:
    """Compute per-bar adaptive thresholds scaled by ATR / median(ATR).

    Returns an array of length ``len(bars)``.  The first ``atr_window``
    entries are NaN (warm-up period).
    """
    high = bars["high"].values
    low = bars["low"].values
    close = bars["close"].values

    # True Range
    tr = np.empty(len(close))
    tr[0] = high[0] - low[0]
    for i in range(1, len(close)):
        tr[i] = max(
            high[i] - low[i],
            abs(high[i] - close[i - 1]),
            abs(low[i] - close[i - 1]),
        )

    # Rolling ATR
    atr = pd.Series(tr).rolling(atr_window).mean().values

    # Median of non-NaN ATR values for normalization
    median_atr = np.nanmedian(atr)
    if median_atr == 0 or np.isnan(median_atr):
        return np.full(len(close), base_threshold)

    # Scale: threshold_i = base * (ATR_i / median_ATR)
    return base_threshold * (atr / median_atr)
