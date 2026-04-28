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


def triple_barrier_labels(
    bars: pd.DataFrame,
    tp_atr_mult: float = 3.0,
    sl_atr_mult: float = 1.5,
    max_holding_bars: int = 4,
    atr_window: int = 14,
    ex_dividend_dates: Iterable[_date] | None = None,
) -> pd.Series:
    """Generate UP/FLAT/DOWN labels using the triple-barrier method.

    Labels match what the live execution engine actually does: for each entry
    bar i, walk forward up to ``max_holding_bars`` bars and check whether an
    ATR-scaled upper barrier (TP), lower barrier (SL), or the time horizon
    is hit first. The model then learns to predict trade outcomes directly,
    not arbitrary forward returns. This is López de Prado's standard ML4T
    labeling approach (Advances in Financial Machine Learning, ch. 3).

    Direction interpretation: UP/DOWN remain symmetric because the barriers
    are symmetric in ATR units around entry price. UP = "a long here would
    hit TP before SL or time" — equivalently, "a short here would hit SL
    before TP." So the live signal-to-direction mapping (signal>0 → long,
    signal<0 → short) still works.

    Same-bar tie handling: when both barriers are touched within a single
    bar's range, the path direction is unknowable from daily OHLC alone. We
    use an open-based heuristic — whichever barrier the bar's open is
    closer to is assumed to have been touched second (the other was passed
    through earlier in the day's path). This is unbiased on average vs the
    naive "always SL" rule which systematically tilts labels DOWN and
    crushes UP-class statistical power below 15%, making the model
    structurally pessimistic. The heuristic is approximate but symmetric.

    Args:
        bars: DataFrame with 'high', 'low', 'close' columns. 'timestamp' if
            ex_dividend_dates is supplied.
        tp_atr_mult: Take-profit barrier as multiple of ATR%.
        sl_atr_mult: Stop-loss barrier as multiple of ATR%.
        max_holding_bars: Maximum bars to hold before time stop fires (FLAT
            label). On daily bars this is trading days; on intraday this is
            bars of that interval.
        atr_window: ATR computation window (default 14, matches engine).
        ex_dividend_dates: SPY ex-div dates whose neighborhood gets nulled
            so the artificial price drop doesn't trigger spurious DOWN labels.

    Returns:
        Series of "UP"/"FLAT"/"DOWN" labels. NaN for: ATR warmup, last
        max_holding_bars rows (no forward room), ex-dividend windows.
    """
    high = bars["high"].values
    low = bars["low"].values
    close = bars["close"].values
    open_ = bars["open"].values
    n = len(close)

    # ATR (Wilder-style simple rolling mean of TR — matches _simple_atr
    # in run_training.py and the existing _adaptive_thresholds helper).
    tr = np.empty(n)
    tr[0] = high[0] - low[0]
    for i in range(1, n):
        tr[i] = max(
            high[i] - low[i],
            abs(high[i] - close[i - 1]),
            abs(low[i] - close[i - 1]),
        )
    atr = pd.Series(tr).rolling(atr_window).mean().values

    labels = pd.Series([np.nan] * n, dtype=object, name="label")

    # Ex-dividend masking: a dividend drop inside the holding window can flip
    # the lower-barrier hit decision. Null any bar i whose lookahead window
    # [i+1, i+max_holding_bars] crosses an ex-date.
    ex_div_indices: set[int] = set()
    if ex_dividend_dates and "timestamp" in bars.columns:
        ex_set = {d for d in ex_dividend_dates}
        bar_dates = pd.to_datetime(bars["timestamp"]).dt.date.values
        for idx, d in enumerate(bar_dates):
            if d in ex_set:
                ex_div_indices.add(idx)
                for offset in range(1, max_holding_bars + 1):
                    if idx - offset >= 0:
                        ex_div_indices.add(idx - offset)

    for i in range(n - 1):
        if i in ex_div_indices:
            continue
        if np.isnan(atr[i]) or atr[i] <= 0:
            continue

        entry = close[i]
        atr_pct = atr[i] / entry
        if atr_pct <= 0 or np.isnan(atr_pct):
            continue
        upper = entry * (1.0 + tp_atr_mult * atr_pct)
        lower = entry * (1.0 - sl_atr_mult * atr_pct)

        end_j = min(i + max_holding_bars, n - 1)
        # Reject rows whose forward window is shorter than max_holding_bars.
        # Without this, the last `max_holding_bars - 1` rows (which can only
        # see 1..max_holding-1 forward bars) default to FLAT when no barrier
        # is hit — biasing recent training labels toward FLAT exactly where
        # the live model is about to operate. Mirror generate_labels which
        # leaves the last `lookahead` rows as NaN.
        forward_bars = end_j - i
        if forward_bars < max_holding_bars:
            continue
        label = None
        for j in range(i + 1, end_j + 1):
            hit_upper = high[j] >= upper
            hit_lower = low[j] <= lower
            if hit_upper and hit_lower:
                # Both barriers touched same bar — path order is unknowable
                # from daily OHLC. Open-position heuristic: whichever barrier
                # is FARTHER from the bar's open was the second touch (price
                # had to pass nearer barrier first to reach the further one).
                # If open is closer to upper, the bar likely went UP first
                # then reversed to LOWER → label DOWN (price went up to TP
                # first, exit triggered). If open is closer to lower, the
                # bar went DOWN to SL first → label DOWN as well. Wait —
                # we want which barrier hit FIRST. If open ≈ upper, then
                # price was already near upper at open and likely hit it
                # first → UP. If open ≈ lower, price hit lower first → DOWN.
                dist_to_upper = abs(upper - open_[j])
                dist_to_lower = abs(open_[j] - lower)
                label = "UP" if dist_to_upper < dist_to_lower else "DOWN"
                break
            if hit_upper:
                label = "UP"
                break
            if hit_lower:
                label = "DOWN"
                break
        if label is None:
            label = "FLAT"
        labels.iloc[i] = label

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
        # Use PRIOR-bar ATR (i-1) for the threshold scaling. Bar i's ATR
        # already incorporates today's high-low which is part of the same
        # forward window the label looks at. Shifting by 1 keeps the
        # threshold strictly causal — same direction-of-causality the live
        # bot sees (it sets a threshold from yesterday's vol, then waits
        # to see whether forward returns clear it). Without this shift,
        # the label uses information slightly correlated with its own
        # target window.
        if i == 0:
            continue
        m = expanding_median[i - 1]
        a = atr_vals[i - 1]
        if np.isnan(m) or np.isnan(a) or m == 0:
            continue
        thresholds[i] = base_threshold * (a / m)
    return thresholds
