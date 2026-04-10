from __future__ import annotations

import numpy as np
import pandas as pd


def backtest_signals(
    prices: pd.Series,
    signals: pd.Series,
    threshold: float = 0.3,
    cost_bps: float = 10,
    time_stop: int = 5,
) -> list[dict]:
    """Minimal backtester — evaluate signal quality.

    Entry: LONG when signal > threshold, SHORT when signal < -threshold.
    Exit: signal crosses opposite threshold, or time_stop bars elapsed.
    Cost: cost_bps applied as round-trip (half on entry, half on exit).

    Args:
        prices: Close prices, same index as signals.
        signals: Signal scores in [-1, +1].
        threshold: Entry/exit threshold (default 0.3).
        cost_bps: Round-trip transaction cost in basis points.
        time_stop: Max bars to hold before forced exit.

    Returns:
        List of trade dicts with keys:
            side, entry_bar, exit_bar, entry_price, exit_price, pnl
    """
    trades = []
    n = len(prices)
    i = 0

    while i < n:
        sig = signals.iloc[i]

        # Check for entry
        if sig > threshold:
            side = "LONG"
        elif sig < -threshold:
            side = "SHORT"
        else:
            i += 1
            continue

        entry_bar = i
        entry_price = prices.iloc[i]

        # Scan for exit
        j = i + 1
        while j < n:
            bars_held = j - entry_bar
            sig_j = signals.iloc[j]

            # Time stop
            if bars_held >= time_stop:
                break

            # Signal reversal exit
            if side == "LONG" and sig_j < -threshold:
                break
            if side == "SHORT" and sig_j > threshold:
                break

            j += 1

        # If we ran past the end, exit at last bar
        exit_bar = min(j, n - 1)
        exit_price = prices.iloc[exit_bar]

        # PnL calculation
        if side == "LONG":
            raw_pnl = (exit_price - entry_price) / entry_price
        else:
            raw_pnl = (entry_price - exit_price) / entry_price

        cost = cost_bps / 10_000
        pnl = raw_pnl - cost

        trades.append({
            "side": side,
            "entry_bar": entry_bar,
            "exit_bar": exit_bar,
            "entry_price": entry_price,
            "exit_price": exit_price,
            "pnl": pnl,
        })

        # Resume after exit
        i = exit_bar + 1

    return trades


def compute_metrics(trades: list[dict], daily_returns: pd.Series) -> dict:
    """Compute backtest metrics from trade list and daily return series.

    Args:
        trades: List of trade dicts from backtest_signals.
        daily_returns: Daily portfolio returns series.

    Returns:
        Dict with: net_return, sharpe, max_drawdown, win_rate,
                   payoff_ratio, profit_factor, num_trades
    """
    if not trades:
        return {
            "net_return": 0.0,
            "sharpe": 0.0,
            "max_drawdown": 0.0,
            "win_rate": 0.0,
            "payoff_ratio": 0.0,
            "profit_factor": 0.0,
            "num_trades": 0,
        }

    pnls = [t["pnl"] for t in trades]
    winners = [p for p in pnls if p > 0]
    losers = [p for p in pnls if p <= 0]

    net_return = sum(pnls)
    win_rate = len(winners) / len(pnls) if pnls else 0.0
    avg_win = np.mean(winners) if winners else 0.0
    avg_loss = abs(np.mean(losers)) if losers else 0.0
    payoff_ratio = avg_win / avg_loss if avg_loss > 0 else float("inf")

    gross_profit = sum(winners)
    gross_loss = abs(sum(losers))
    profit_factor = gross_profit / gross_loss if gross_loss > 0 else float("inf")

    # Sharpe from daily returns
    if len(daily_returns) > 1 and daily_returns.std() > 0:
        sharpe = (daily_returns.mean() / daily_returns.std()) * np.sqrt(252)
    else:
        sharpe = 0.0

    # Max drawdown from daily returns
    cumulative = (1 + daily_returns).cumprod()
    rolling_max = cumulative.cummax()
    drawdowns = (cumulative - rolling_max) / rolling_max
    max_drawdown = abs(drawdowns.min()) if len(drawdowns) > 0 else 0.0

    return {
        "net_return": net_return,
        "sharpe": sharpe,
        "max_drawdown": max_drawdown,
        "win_rate": win_rate,
        "payoff_ratio": payoff_ratio,
        "profit_factor": profit_factor,
        "num_trades": len(trades),
    }
