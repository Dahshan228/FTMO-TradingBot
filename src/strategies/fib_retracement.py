from __future__ import annotations

"""Mechanical Fibonacci-retracement entry primitives (R&D, BTC daily).

Long-only. The thesis under test: in an established uptrend, buying a pullback
to a Fibonacci retracement of the most recent up-leg beats (or diversifies) the
golden-cross entry the BTC bot already uses.

Everything here is deterministic and look-ahead safe. The only subtle part is
swing detection: a pivot at bar ``j`` is the extremum over ``[j-k, j+k]``, so it
cannot be *known* until bar ``j+k``. The entry state machine therefore only
admits a pivot once bar ``i`` has reached ``j+k`` — never on the bar it forms.
This is the difference between a real backtest and a fairy tale, so it is
covered by an explicit prefix-stability test.

These are pure functions over OHLC frames; no I/O, no broker, no config. The
backtest/validation scripts (scripts/fib_*.py) consume them.
"""

import numpy as np
import pandas as pd

from src.strategies.btc_trend import golden_cross_signals


def atr_pct(close: pd.Series, high: pd.Series, low: pd.Series,
            window: int = 14) -> pd.Series:
    """N-bar ATR as a fraction of close (matches src.strategies.btc_trend)."""
    prev_close = close.shift(1)
    tr = pd.concat(
        [high - low, (high - prev_close).abs(), (low - prev_close).abs()],
        axis=1,
    ).max(axis=1)
    return tr.rolling(window=window, min_periods=window).mean() / close


def atr_price(close: pd.Series, high: pd.Series, low: pd.Series,
              window: int = 14) -> pd.Series:
    """N-bar ATR in price units."""
    prev_close = close.shift(1)
    tr = pd.concat(
        [high - low, (high - prev_close).abs(), (low - prev_close).abs()],
        axis=1,
    ).max(axis=1)
    return tr.rolling(window=window, min_periods=window).mean()


def swing_pivots(high: pd.Series, low: pd.Series,
                 k: int) -> tuple[pd.Series, pd.Series]:
    """Mark swing highs/lows using a symmetric ``k``-bar fractal.

    A bar ``j`` is a swing high if its high is the *unique* maximum over the
    window ``[j-k, j+k]``; a swing low if its low is the unique minimum. Bars
    within ``k`` of either end are never pivots (the window is incomplete, and
    on the right side that incompleteness is exactly the look-ahead trap).

    Returns ``(is_swing_high, is_swing_low)`` boolean Series, indexed 0..n-1.
    Requiring a *unique* extremum keeps detection deterministic on flat ties.
    """
    h = np.asarray(high, dtype=float)
    l = np.asarray(low, dtype=float)
    n = len(h)
    is_high = np.zeros(n, dtype=bool)
    is_low = np.zeros(n, dtype=bool)
    for j in range(k, n - k):
        wh = h[j - k: j + k + 1]
        wl = l[j - k: j + k + 1]
        center_h = h[j]
        center_l = l[j]
        if center_h == wh.max() and np.count_nonzero(wh == center_h) == 1:
            is_high[j] = True
        if center_l == wl.min() and np.count_nonzero(wl == center_l) == 1:
            is_low[j] = True
    return pd.Series(is_high, index=range(n)), pd.Series(is_low, index=range(n))


def fib_entry_signals(bars: pd.DataFrame, *, k: int = 5, ratio: float = 0.618,
                      tol: float = 0.01, fast_window: int = 3,
                      slow_window: int = 50) -> pd.Series:
    """Return a {0, 1} long-entry trigger per bar (look-ahead safe).

    A 1 at bar ``i`` requires ALL of:
      - uptrend: SMA(fast)[i] > SMA(slow)[i]
      - a confirmed up-leg as of ``i``: the most-recent confirmed swing low
        ``L`` precedes the most-recent confirmed swing high ``H``, with H > L
        and the pullback bar after H (``i > idx_H``)
      - pullback tags the level: ``low[i] <= level * (1 + tol)`` where
        ``level = H_px - ratio * (H_px - L_px)``
      - not invalidated: ``close[i] > L_px`` (the swing low still holds)

    A pivot at center ``c`` is admitted only once ``i`` reaches ``c + k``, so a
    signal at ``i`` never depends on a bar after ``i``.
    """
    bars = bars.reset_index(drop=True)
    cv = bars["close"].to_numpy(dtype=float)
    hv = bars["high"].to_numpy(dtype=float)
    lv = bars["low"].to_numpy(dtype=float)
    n = len(bars)

    fastv = bars["close"].rolling(fast_window).mean().to_numpy()
    slowv = bars["close"].rolling(slow_window).mean().to_numpy()
    is_high, is_low = swing_pivots(bars["high"], bars["low"], k)
    ih = is_high.to_numpy()
    il = is_low.to_numpy()

    sig = np.zeros(n, dtype=int)
    last_low_idx, last_low_px = -1, np.nan
    last_high_idx, last_high_px = -1, np.nan

    for i in range(n):
        # Admit the pivot centered at i-k now that its full +/-k window is known.
        c = i - k
        if c >= 0:
            if il[c]:
                last_low_idx, last_low_px = c, lv[c]
            if ih[c]:
                last_high_idx, last_high_px = c, hv[c]

        if np.isnan(fastv[i]) or np.isnan(slowv[i]):
            continue
        if fastv[i] <= slowv[i]:
            continue
        if last_high_idx <= last_low_idx or not (last_high_px > last_low_px):
            continue
        if i <= last_high_idx:
            continue
        level = last_high_px - ratio * (last_high_px - last_low_px)
        if lv[i] <= level * (1 + tol) and cv[i] > last_low_px:
            sig[i] = 1
    return pd.Series(sig, index=range(n))


def backtest_fib(
    bars: pd.DataFrame,
    *,
    position_size_pct: float = 0.15,
    k: int = 5,
    ratio: float = 0.618,
    tol: float = 0.01,
    fast_window: int = 3,
    slow_window: int = 50,
    atr_stop_mult: float = 2.0,
    atr_window: int = 14,
    cost_round_trip_bps: float = 10.0,
    slippage_bps_per_side: float = 5.0,
    swap_pct_per_day: float = 0.0,
) -> dict:
    """Backtest the Fib-pullback entry on daily bars.

    Deliberately identical to ``src.strategies.btc_trend.backtest_btc_trend`` in
    accounting, costs, swap, and *exit* logic (death cross + ATR stop). The ONE
    difference is the ENTRY: instead of going long whenever fast MA > slow MA,
    it goes long only on a confirmed Fib-retracement pullback. Holding exits and
    cost model constant isolates whether the Fib entry beats the golden-cross
    entry. ``swap_pct_per_day``: positive = cost (drag), per the sibling engine.
    """
    bars = bars.reset_index(drop=True)
    close = bars["close"].to_numpy(dtype=float)
    low = bars["low"].to_numpy(dtype=float)
    n = len(close)

    atr = atr_pct(bars["close"], bars["high"], bars["low"], atr_window).to_numpy()
    fib_sig = fib_entry_signals(
        bars, k=k, ratio=ratio, tol=tol,
        fast_window=fast_window, slow_window=slow_window,
    ).to_numpy()
    gc = golden_cross_signals(bars, fast_window, slow_window).to_numpy()

    pos = 0
    entry_price = 0.0
    entry_idx = 0
    equity = [1.0]
    trades: list[dict] = []
    cost_one_way = (cost_round_trip_bps / 2 + slippage_bps_per_side) / 1e4

    start = max(slow_window, atr_window + 1)
    for i in range(start, n):
        prev_close = close[i - 1]
        cur_close = close[i]

        if pos == 0:
            equity.append(equity[-1])
            if fib_sig[i] == 1 and not np.isnan(atr[i]):
                pos = 1
                entry_price = cur_close
                entry_idx = i
                equity[-1] *= (1 - cost_one_way * position_size_pct)
        else:  # long
            stop_price = entry_price * (1 - atr_stop_mult * atr[entry_idx])
            swap_drag = swap_pct_per_day * position_size_pct
            death_cross = (not np.isnan(gc[i])) and gc[i] == 0
            if low[i] < stop_price:
                marginal_ret = (stop_price - prev_close) / prev_close
                equity.append(equity[-1] * (
                    1 + marginal_ret * position_size_pct
                    - cost_one_way * position_size_pct - swap_drag))
                trades.append({
                    "entry_idx": entry_idx, "exit_idx": i,
                    "entry_price": entry_price, "exit_price": stop_price,
                    "pnl_pct": (stop_price - entry_price) / entry_price,
                    "exit_reason": "stop",
                })
                pos = 0
            elif death_cross:
                marginal_ret = (cur_close - prev_close) / prev_close
                equity.append(equity[-1] * (
                    1 + marginal_ret * position_size_pct
                    - cost_one_way * position_size_pct - swap_drag))
                trades.append({
                    "entry_idx": entry_idx, "exit_idx": i,
                    "entry_price": entry_price, "exit_price": cur_close,
                    "pnl_pct": (cur_close - entry_price) / entry_price,
                    "exit_reason": "death_cross",
                })
                pos = 0
            else:
                daily_ret = (cur_close - prev_close) / prev_close
                equity.append(equity[-1] * (
                    1 + daily_ret * position_size_pct - swap_drag))

    equity_arr = np.array(equity)
    n_days = len(equity_arr)
    n_years = n_days / 365.25
    if equity_arr[-1] <= 0 or n_years == 0:
        return {"trades": trades, "equity_curve": equity_arr, "cagr": 0.0,
                "sharpe": 0.0, "max_dd": 0.0, "worst_day": 0.0,
                "n_trades": len(trades), "wins": 0, "losses": 0,
                "total_return": 0.0}

    cagr = equity_arr[-1] ** (1 / n_years) - 1
    daily_returns = np.diff(equity_arr) / equity_arr[:-1]
    sharpe = (daily_returns.mean() / daily_returns.std() * np.sqrt(365.25)
              if daily_returns.std() > 0 else 0.0)
    peak = np.maximum.accumulate(equity_arr)
    max_dd = float(((peak - equity_arr) / peak).max())

    return {
        "trades": trades,
        "equity_curve": equity_arr,
        "cagr": float(cagr),
        "sharpe": float(sharpe),
        "max_dd": max_dd,
        "worst_day": float(daily_returns.min()) if len(daily_returns) else 0.0,
        "n_trades": len(trades),
        "wins": sum(1 for t in trades if t["pnl_pct"] > 0),
        "losses": sum(1 for t in trades if t["pnl_pct"] < 0),
        "total_return": float(equity_arr[-1] - 1),
    }


def backtest_fib_exit(
    bars: pd.DataFrame,
    *,
    mode: str = "trail_giveback",
    position_size_pct: float = 0.15,
    fast_window: int = 3,
    slow_window: int = 50,
    atr_stop_mult: float = 2.0,
    atr_window: int = 14,
    cost_round_trip_bps: float = 10.0,
    slippage_bps_per_side: float = 5.0,
    swap_pct_per_day: float = 0.0,
    tp_ext: float = 1.618,
    tp_lookback: int = 50,
    giveback: float = 0.5,
    trail_on_close: bool = False,
) -> dict:
    """Golden-cross entry (the production incumbent) + a Fibonacci EXIT overlay.

    Entries are identical to ``backtest_btc_trend``; only the exit changes, so
    this isolates whether a Fib exit adds value. ``mode``:
      - ``"none"``         : no overlay -> reproduces ``backtest_btc_trend``
      - ``"tp_ext"``       : take profit at ``entry + tp_ext*(entry - leg_low)``
                             where ``leg_low`` is the min low over the prior
                             ``tp_lookback`` bars (a Fib *extension* target)
      - ``"trail_giveback"``: exit once price gives back ``giveback`` of the run
                             from entry to the max-favorable excursion (a Fib
                             *retracement* trailing exit)

    Exit precedence: protective ATR stop, then the Fib overlay, then the
    structural death cross. Look-ahead safe (overlay uses only bars <= i).
    """
    bars = bars.reset_index(drop=True)
    close = bars["close"].to_numpy(dtype=float)
    high = bars["high"].to_numpy(dtype=float)
    low = bars["low"].to_numpy(dtype=float)
    n = len(close)
    atr = atr_pct(bars["close"], bars["high"], bars["low"], atr_window).to_numpy()
    sigs = golden_cross_signals(bars, fast_window, slow_window).to_numpy()

    pos = 0
    entry_price = 0.0
    entry_idx = 0
    mfe_price = 0.0
    tp_price = np.inf
    equity = [1.0]
    trades: list[dict] = []
    cost_one_way = (cost_round_trip_bps / 2 + slippage_bps_per_side) / 1e4

    for i in range(slow_window, n):
        new_sig = sigs[i] if not np.isnan(sigs[i]) else 0
        prev_close = close[i - 1]
        cur_close = close[i]

        if pos == 0:
            equity.append(equity[-1])
            if new_sig == 1:
                pos = 1
                entry_price = cur_close
                entry_idx = i
                mfe_price = cur_close
                equity[-1] *= (1 - cost_one_way * position_size_pct)
                if mode == "tp_ext":
                    lo_start = max(0, i - tp_lookback + 1)
                    leg_low = low[lo_start: i + 1].min()
                    tp_price = entry_price + tp_ext * (entry_price - leg_low)
                else:
                    tp_price = np.inf
        else:
            stop_price = entry_price * (1 - atr_stop_mult * atr[entry_idx])
            swap_drag = swap_pct_per_day * position_size_pct

            exit_reason = None
            fill_price = cur_close
            marginal_ret = (cur_close - prev_close) / prev_close

            if low[i] < stop_price:
                exit_reason = "stop"
                fill_price = stop_price
                marginal_ret = (stop_price - prev_close) / prev_close
            elif mode == "tp_ext" and high[i] >= tp_price:
                exit_reason = "fib_tp"
                fill_price = tp_price
                marginal_ret = (tp_price - prev_close) / prev_close
            elif mode == "trail_giveback" and mfe_price > entry_price:
                level = mfe_price - giveback * (mfe_price - entry_price)
                if trail_on_close and cur_close <= level:
                    # Conservative daily model: confirm the giveback on the
                    # close and fill at the close (no intrabar fill assumption).
                    exit_reason = "fib_trail"
                    fill_price = cur_close
                    marginal_ret = (cur_close - prev_close) / prev_close
                elif not trail_on_close and low[i] <= level:
                    # Resting-stop model: fills at the level when touched.
                    exit_reason = "fib_trail"
                    fill_price = level
                    marginal_ret = (level - prev_close) / prev_close

            if exit_reason is None and new_sig == 0:
                exit_reason = "death_cross"
                fill_price = cur_close
                marginal_ret = (cur_close - prev_close) / prev_close

            if exit_reason is not None:
                equity.append(equity[-1] * (
                    1 + marginal_ret * position_size_pct
                    - cost_one_way * position_size_pct - swap_drag))
                trades.append({
                    "entry_idx": entry_idx, "exit_idx": i,
                    "entry_price": entry_price, "exit_price": fill_price,
                    "pnl_pct": (fill_price - entry_price) / entry_price,
                    "exit_reason": exit_reason,
                })
                pos = 0
            else:
                daily_ret = (cur_close - prev_close) / prev_close
                equity.append(equity[-1] * (
                    1 + daily_ret * position_size_pct - swap_drag))
                # Trailing reference for the NEXT bar uses highs through bar i.
                # Updating here (after the exit decision, not before) stops the
                # trailing level from peeking at the current bar's own high —
                # the intrabar path-ordering bias that fabricated the Sharpe.
                if high[i] > mfe_price:
                    mfe_price = high[i]

    equity_arr = np.array(equity)
    n_years = len(equity_arr) / 365.25
    if equity_arr[-1] <= 0 or n_years == 0:
        return {"trades": trades, "equity_curve": equity_arr, "cagr": 0.0,
                "sharpe": 0.0, "max_dd": 0.0, "worst_day": 0.0,
                "n_trades": len(trades), "wins": 0, "losses": 0,
                "total_return": 0.0}
    cagr = equity_arr[-1] ** (1 / n_years) - 1
    daily_returns = np.diff(equity_arr) / equity_arr[:-1]
    sharpe = (daily_returns.mean() / daily_returns.std() * np.sqrt(365.25)
              if daily_returns.std() > 0 else 0.0)
    peak = np.maximum.accumulate(equity_arr)
    max_dd = float(((peak - equity_arr) / peak).max())
    return {
        "trades": trades,
        "equity_curve": equity_arr,
        "cagr": float(cagr),
        "sharpe": float(sharpe),
        "max_dd": max_dd,
        "worst_day": float(daily_returns.min()) if len(daily_returns) else 0.0,
        "n_trades": len(trades),
        "wins": sum(1 for t in trades if t["pnl_pct"] > 0),
        "losses": sum(1 for t in trades if t["pnl_pct"] < 0),
        "total_return": float(equity_arr[-1] - 1),
    }
