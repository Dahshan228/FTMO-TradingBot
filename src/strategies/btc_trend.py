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


def backtest_btc_trend(
    bars: pd.DataFrame,
    position_size_pct: float = 0.05,
    fast_window: int = 50,
    slow_window: int = 200,
    atr_stop_mult: float = 3.0,
    cost_round_trip_bps: float = 10.0,
    slippage_bps_per_side: float = 5.0,
    swap_pct_per_day: float = 0.0,
) -> dict:
    """Backtest the BTC trend strategy on daily bars.

    Used by both BTC and forex bots — golden-cross primitive shared via
    ``scripts.combined_backtest``.

    Args:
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
            stop_price = entry_price * (1 - atr_stop_mult * atr[entry_idx])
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
