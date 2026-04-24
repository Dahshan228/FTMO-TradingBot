from __future__ import annotations

from collections.abc import Iterable
from datetime import date as _date

import numpy as np
import pandas as pd


def generate_labels(
    bars: pd.DataFrame,
    lookahead: int = 4,
    flat_zone_bps: float = 10,
    atr_window: int | None = 20,
    ex_dividend_dates: Iterable[_date] | None = None,
) -> pd.Series:
    """Generate UP/FLAT/DOWN labels based on forward-looking returns.

    The flat zone threshold can be static or volatility-adaptive.  When
    ``atr_window`` is set (default 20), the threshold scales with the
    rolling ATR so that the dead zone widens in high-vol regimes and
    tightens in low-vol regimes:

        threshold_i = base_bps * (ATR_i / expanding_median_ATR_up_to_i)

    The normalizer is an expanding median over ATR values up to and
    including bar i, so labels for any past bar never see future-regime
    info — a global median over the full dataset would leak later-year
    volatility back into earlier labels.

    Pass ``atr_window=None`` to use the original fixed-threshold mode.

    Args:
        bars: DataFrame with 'close', 'high', 'low' columns.
        lookahead: Number of bars to look ahead for return calculation.
        flat_zone_bps: Base flat-zone threshold in basis points.
        atr_window: Rolling ATR window for adaptive threshold.
                    ``None`` disables adaptive mode (fixed threshold).
        ex_dividend_dates: Optional iterable of SPY ex-dividend dates.
            Raw (unadjusted) SPY prices drop ~0.3-0.5% on the ex-date —
            large enough to breach ``flat_zone_bps`` and produce a fake
            DOWN label the model would then learn as a bearish signal.
            Labels at the ex-date itself AND at any bar whose lookahead
            window crosses the ex-date are nulled so the dividend
            signature is never in the training set.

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

    # Map each ex-div date to bar indices whose label must be nulled. Labels at
    # bar i use close[i+1..i+lookahead]; any i where that window crosses an
    # ex-date has its forward return contaminated by the dividend drop. We
    # also null the ex-date itself — its close is the post-drop price.
    ex_div_indices: set[int] = set()
    if ex_dividend_dates:
        ex_set = {d for d in ex_dividend_dates}
        if "timestamp" in bars.columns:
            bar_dates = pd.to_datetime(bars["timestamp"]).dt.date.values
            for idx, d in enumerate(bar_dates):
                if d in ex_set:
                    # The ex-date and the `lookahead` days immediately before.
                    ex_div_indices.add(idx)
                    for offset in range(1, lookahead + 1):
                        if idx - offset >= 0:
                            ex_div_indices.add(idx - offset)

    for i in range(n - lookahead):
        if i in ex_div_indices:
            continue  # leave as NaN — dividend-tainted lookahead window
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
    atr = pd.Series(tr).rolling(atr_window).mean()

    # Expanding (causal) median — at each bar i, use only ATR values from
    # [0, i]. A global nanmedian would leak future-regime vol back into
    # earlier labels, making the training signal slightly peek forward.
    # min_periods=1: as soon as rolling ATR yields a non-NaN value (bar
    # atr_window-1), the expanding median is defined. Earlier bars remain
    # NaN via the ATR warm-up, which is the existing contract.
    expanding_median = atr.expanding(min_periods=1).median().values
    atr_vals = atr.values

    thresholds = np.full(len(close), np.nan)
    for i in range(len(close)):
        m = expanding_median[i]
        a = atr_vals[i]
        if np.isnan(m) or np.isnan(a) or m == 0:
            continue
        thresholds[i] = base_threshold * (a / m)
    return thresholds
