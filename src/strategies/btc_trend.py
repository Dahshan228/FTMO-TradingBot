from __future__ import annotations

"""BTC trend-following strategy.

Rule-based, not ML. Long-only Golden Cross (50d MA over 200d MA) with
ATR-based stop loss. Designed to ride BTC's persistent multi-year bull
runs (2017, 2020, 2023) while staying flat during bear markets.

Signals:
  - Enter LONG when 50d MA crosses above 200d MA (golden cross)
  - Exit LONG when 50d MA crosses below 200d MA (death cross)
  - Stop loss: position closes if price drops more than ATR_STOP_MULT *
    ATR-percent below entry. Catches sudden crashes that don't trigger
    a cross signal in time.
  - Long-only: no shorts. BTC squeezes are vicious; shorts get crushed.

Sized for FTMO compliance: position cap configurable, default 5% of
equity (gives ~7% worst-fold DD over 11-year history).
"""

import numpy as np
import pandas as pd


def _atr_pct(close: pd.Series, high: pd.Series, low: pd.Series,
             window: int = 14) -> pd.Series:
    """N-bar ATR as % of close."""
    prev_close = close.shift(1)
    tr = pd.concat(
        [high - low, (high - prev_close).abs(), (low - prev_close).abs()],
        axis=1,
    ).max(axis=1)
    return tr.rolling(window=window, min_periods=window).mean() / close


def drop_forming_daily_bar(bars: pd.DataFrame, today) -> pd.DataFrame:
    """Drop trailing rows whose bar-open date is ``today`` or later.

    MT5's ``copy_rates_range`` includes the current, still-FORMING daily
    bar (and yfinance serves a partial current-day row for 24/7 assets).
    Golden-cross MAs computed on that partial bar flip intraday, producing
    entries/exits the completed-close backtests never make — measured at
    2.6x the round-trips and ~-$2,191/yr live at $200K on BTC (audit
    2026-06-09). Signals must be computed on SETTLED bars only, matching
    the equity bot's ``ts_dates < today`` discipline in
    ``live_loop._compute_signal``.

    Args:
        bars: Daily bars with a ``timestamp`` column holding the bar OPEN
            time. For MT5 frames the epoch is server wall-clock (labeled
            UTC), so pass the server-tz current date; for yfinance frames
            pass the UTC current date.
        today: ``datetime.date`` of "now" in the same clock basis as the
            timestamps.

    Only trailing rows are inspected — historical rows are never touched.
    Frames without a ``timestamp`` column (or empty) pass through
    unchanged. Rows with unparseable timestamps are kept (treated as the
    settled boundary) rather than silently discarded.
    """
    if bars is None or len(bars) == 0:
        return bars
    if "timestamp" not in getattr(bars, "columns", ()):
        return bars
    end = len(bars)
    while end > 0:
        last_ts = pd.to_datetime(bars["timestamp"].iloc[end - 1], errors="coerce")
        if pd.isna(last_ts) or last_ts.date() < today:
            break
        end -= 1
    if end == len(bars):
        return bars
    return bars.iloc[:end].reset_index(drop=True)


def golden_cross_signals(
    bars: pd.DataFrame,
    fast_window: int = 50,
    slow_window: int = 200,
) -> pd.Series:
    """Return +1 when fast MA > slow MA, else 0 (long-only flat-or-long).

    Args:
        bars: DataFrame with 'close' column.
        fast_window: Fast MA period (default 50).
        slow_window: Slow MA period (default 200).

    Returns:
        pd.Series of {0, 1} aligned to input. NaN for first slow_window-1 rows.
    """
    close = bars["close"]
    fast = close.rolling(fast_window).mean()
    slow = close.rolling(slow_window).mean()
    sig = (fast > slow).astype(int)
    sig.iloc[: slow_window - 1] = np.nan
    return sig


def daily_returns_from_equity_curve(equity_curve, dates) -> pd.Series:
    """Daily returns from ``backtest_btc_trend``'s curve, on their true dates.

    The curve is the 1.0 baseline plus one point per bar AFTER the slow-MA
    warm-up, so it is shorter than ``dates`` and lines up with the END of it.
    Aligning from the start booked every return ``slow_window`` bars early.
    """
    eq = np.asarray(equity_curve, dtype=float)
    if len(eq) < 2:
        return pd.Series(dtype=float)
    rets = np.diff(eq) / eq[:-1]
    dates = pd.DatetimeIndex(dates)
    if len(rets) > len(dates):
        raise ValueError(f"{len(rets)} returns but only {len(dates)} dates")
    return pd.Series(rets, index=dates[-len(rets):])


def backtest_btc_trend(
    bars: pd.DataFrame,
    position_size_pct: float = 0.05,
    fast_window: int = 50,
    slow_window: int = 200,
    atr_stop_mult: float = 3.0,
    cost_round_trip_bps: float = 10.0,
    slippage_bps_per_side: float = 5.0,
    swap_pct_per_day: float = 0.0,
    inner_kill_pct: float | None = None,
) -> dict:
    """Backtest the BTC trend strategy on daily bars.

    Used by both BTC and forex bots — golden-cross primitive shared via
    ``scripts.combined_backtest``.

    Args:
        inner_kill_pct: When set, caps the modeled stop distance at this
            fraction below entry: ``stop = min(atr_stop_mult * ATR%,
            inner_kill_pct)``. Mirrors the live runners' per-position
            inner kill (``broker.{btc,forex}.inner_kill_pct``, 4%),
            which the 5-minute monitor fires BEFORE the broker-side ATR
            SL whenever the ATR stop is wider. On BTC the cap binds on
            ~77% of days (14d ATR% median 3.2-3.8% vs 4%/1.5 = 2.67%
            threshold — audit 2026-06-09), so omitting it validates a
            stop the live system does not trade. ``None`` (default)
            preserves the legacy ATR-only model for older research
            scripts whose published numbers were produced without it.
        swap_pct_per_day: Daily overnight financing rate as a SIGNED decimal
            fraction applied to the position notional on every held day
            (including the exit day, excluding the entry day — matches FTMO
            rollover behaviour). POSITIVE = cost (drag on PnL, e.g. BTC long
            at ``+0.00072`` = -0.072%/day). NEGATIVE = income (carry credit
            to PnL, e.g. JPY-cross long at ``-0.00005`` = +0.005%/day from
            positive interest differential). Default 0 disables swap
            modeling for back-compat with callers that absorb swap in their
            live-degradation multiplier.

    Returns aggregated metrics + per-trade list + equity curve.
    """
    bars = bars.reset_index(drop=True)
    close = bars["close"].values
    low = bars["low"].values
    n = len(close)
    atr = _atr_pct(bars["close"], bars["high"], bars["low"]).values
    sigs = golden_cross_signals(bars, fast_window, slow_window).values

    pos = 0
    entry_price = 0.0
    entry_idx = 0
    equity = [1.0]
    trades = []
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
                # Pay entry cost
                equity[-1] *= (1 - cost_one_way * position_size_pct)
        else:  # pos == 1 (long)
            # IMPORTANT: equity[-1] already reflects all daily MTM accrued
            # since entry. The exit bar must book only the MARGINAL return
            # from prev_close to the actual fill price — not the full
            # trade pnl_pct relative to entry. Booking the full pnl on
            # exit double-counts every prior day's MTM, biasing CAGR/Sharpe
            # up on winning trades and down on losing ones.
            stop_dist = atr_stop_mult * atr[entry_idx]
            if inner_kill_pct is not None and stop_dist > inner_kill_pct:
                stop_dist = inner_kill_pct
            stop_price = entry_price * (1 - stop_dist)
            # Daily overnight swap on the bar where the position was open.
            # Positive rate = drag, negative = income (see docstring).
            swap_drag = swap_pct_per_day * position_size_pct
            if low[i] < stop_price:
                # Close at stop. Marginal return = stop_price vs yesterday's
                # close (last MTM reference point).
                marginal_ret = (stop_price - prev_close) / prev_close
                equity_change = (
                    marginal_ret * position_size_pct
                    - cost_one_way * position_size_pct
                    - swap_drag
                )
                equity.append(equity[-1] * (1 + equity_change))
                trades.append({
                    "entry_idx": entry_idx, "exit_idx": i,
                    "entry_price": entry_price, "exit_price": stop_price,
                    "pnl_pct": (stop_price - entry_price) / entry_price,
                    "exit_reason": "stop",
                })
                pos = 0
            elif new_sig == 0:
                # Exit on death cross at today's close. Marginal return is
                # one-day MTM — same as the hold branch — minus exit cost.
                marginal_ret = (cur_close - prev_close) / prev_close
                equity_change = (
                    marginal_ret * position_size_pct
                    - cost_one_way * position_size_pct
                    - swap_drag
                )
                equity.append(equity[-1] * (1 + equity_change))
                trades.append({
                    "entry_idx": entry_idx, "exit_idx": i,
                    "entry_price": entry_price, "exit_price": cur_close,
                    "pnl_pct": (cur_close - entry_price) / entry_price,
                    "exit_reason": "death_cross",
                })
                pos = 0
            else:
                # Hold — apply daily MTM and overnight swap.
                daily_ret = (cur_close - prev_close) / prev_close
                equity_change = daily_ret * position_size_pct - swap_drag
                equity.append(equity[-1] * (1 + equity_change))

    equity_arr = np.array(equity)
    n_days = len(equity_arr)
    n_years = n_days / 365.25

    if equity_arr[-1] <= 0 or n_years == 0:
        return {"trades": [], "equity_curve": equity_arr,
                "cagr": 0.0, "sharpe": 0.0, "max_dd": 0.0,
                "worst_day": 0.0, "n_trades": 0}

    cagr = equity_arr[-1] ** (1 / n_years) - 1
    daily_returns = np.diff(equity_arr) / equity_arr[:-1]
    sharpe = (daily_returns.mean() / daily_returns.std() * np.sqrt(365.25)
              if daily_returns.std() > 0 else 0.0)
    peak = np.maximum.accumulate(equity_arr)
    max_dd = float(((peak - equity_arr) / peak).max())
    worst_day = float(daily_returns.min()) if len(daily_returns) else 0.0

    return {
        "trades": trades,
        "equity_curve": equity_arr,
        "cagr": float(cagr),
        "sharpe": float(sharpe),
        "max_dd": max_dd,
        "worst_day": worst_day,
        "n_trades": len(trades),
        "wins": sum(1 for t in trades if t["pnl_pct"] > 0),
        "losses": sum(1 for t in trades if t["pnl_pct"] < 0),
        "total_return": float(equity_arr[-1] - 1),
    }
