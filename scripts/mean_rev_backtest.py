"""Mean-reversion backtest on ^GSPC — Connors 2-day RSI.

Tests whether a fast mean-reversion overlay on US500 has positive expectancy
that complements the existing trend-following 3-bot stack. Strategy logic:

  ENTRY: When RSI(2) drops below a low threshold (oversold) AND price is
         above the 200-day MA (trend filter — only buy dips inside uptrends)
  EXIT:  First of:
         - RSI(2) crosses back above 65 (mean reversion completed)
         - N-day time stop (max hold)
         - Fixed % stop loss (catastrophe protection)

Why long-only with 200-day trend filter: the well-documented Connors edge
holds for "buy the dip in an uptrend." Trying to fade rallies (short signal)
loses money historically. Only buy oversold conditions when the broader
trend is intact.

Sweep grid:
- RSI entry threshold: 5, 10, 15 (lower = rarer + stronger signal)
- RSI exit threshold: 50, 65, 75 (higher = let winners run further)
- Time stop: 3, 5, 7 days (max hold if RSI exit doesn't fire)
- Stop loss: -3%, -5% (tight catastrophe stops)
- Position size: 5%, 10%, 15%

Output: per-config Sharpe / max DD / correlation to existing legs / verdict.

Run: python -m scripts.mean_rev_backtest
"""
from __future__ import annotations

import logging
import numpy as np
import pandas as pd
import yfinance as yf

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)

INITIAL_EQUITY = 100_000.0
COST_ROUND_TRIP_BPS = 5.0  # ~2.5 bps spread + 2.5 bps slip on US500 CFD
LIVE_DEGRADATION = 0.60
TRADER_SPLIT = 0.80


def fetch_index(symbol: str, start: str = "2010-01-01") -> pd.DataFrame:
    df = yf.Ticker(symbol).history(start=start, interval="1d", auto_adjust=False)
    df = df.reset_index()
    df.columns = [str(c).lower() for c in df.columns]
    if "date" in df.columns:
        df = df.rename(columns={"date": "timestamp"})
    df["timestamp"] = pd.to_datetime(df["timestamp"]).dt.tz_localize(None)
    return df[["timestamp", "open", "high", "low", "close"]].dropna().reset_index(drop=True)


def rsi(series: pd.Series, period: int) -> pd.Series:
    """Standard RSI with Wilder's smoothing."""
    delta = series.diff()
    up = delta.where(delta > 0, 0.0)
    down = -delta.where(delta < 0, 0.0)
    # Wilder's smoothing = EMA with alpha = 1/period
    avg_up = up.ewm(alpha=1 / period, adjust=False).mean()
    avg_down = down.ewm(alpha=1 / period, adjust=False).mean()
    rs = avg_up / avg_down.replace(0, np.nan)
    return 100 - 100 / (1 + rs)


def backtest_mr(
    bars: pd.DataFrame,
    rsi_entry: float,
    rsi_exit: float,
    time_stop_days: int,
    stop_loss_pct: float,
    size_pct: float,
    use_trend_filter: bool = True,
) -> dict:
    """Long-only Connors 2-day RSI mean-reversion backtest.

    Returns equity curve, daily returns, trade list, summary metrics.
    """
    df = bars.copy()
    df["rsi2"] = rsi(df["close"], 2)
    df["ma200"] = df["close"].rolling(200).mean()
    df = df.dropna().reset_index(drop=True)

    n = len(df)
    in_position = False
    entry_idx = -1
    entry_price = 0.0
    cost_one_way = COST_ROUND_TRIP_BPS / 2 / 10_000

    daily_returns = np.zeros(n)
    trades = []

    for i in range(n - 1):
        if in_position:
            close = df["close"].iloc[i]
            bar_ret = (close - df["close"].iloc[i - 1]) / df["close"].iloc[i - 1]
            daily_returns[i] = size_pct * bar_ret

            # Check exits (priority: stop > rsi exit > time stop)
            position_pnl = (close - entry_price) / entry_price
            exit_reason = None
            if position_pnl <= -abs(stop_loss_pct):
                exit_reason = "stop_loss"
            elif df["rsi2"].iloc[i] >= rsi_exit:
                exit_reason = "rsi_exit"
            elif (i - entry_idx) >= time_stop_days:
                exit_reason = "time_stop"

            if exit_reason:
                # Pay exit cost
                daily_returns[i] -= cost_one_way * size_pct
                trades.append({
                    "entry_idx": entry_idx,
                    "exit_idx": i,
                    "entry_price": entry_price,
                    "exit_price": close,
                    "hold_days": i - entry_idx,
                    "pnl_pct": position_pnl,
                    "reason": exit_reason,
                })
                in_position = False
        else:
            # Entry: RSI(2) below threshold AND (optionally) price > 200-day MA
            rsi_oversold = df["rsi2"].iloc[i] < rsi_entry
            if use_trend_filter:
                trend_up = df["close"].iloc[i] > df["ma200"].iloc[i]
                signal = rsi_oversold and trend_up
            else:
                signal = rsi_oversold
            if signal:
                in_position = True
                entry_idx = i
                entry_price = df["close"].iloc[i]
                # Pay entry cost
                daily_returns[i] -= cost_one_way * size_pct

    rets = pd.Series(daily_returns, index=pd.DatetimeIndex(df["timestamp"]))
    eq_curve = (1 + rets).cumprod()
    final = float(eq_curve.iloc[-1])
    n_years = len(rets) / 252
    cagr = final ** (1 / max(n_years, 1e-9)) - 1
    sharpe = (rets.mean() / rets.std() * np.sqrt(252)) if rets.std() > 0 else 0.0
    peak = eq_curve.cummax()
    max_dd = float(((peak - eq_curve) / peak).max())

    if trades:
        wins = [t for t in trades if t["pnl_pct"] > 0]
        losses = [t for t in trades if t["pnl_pct"] <= 0]
        win_rate = len(wins) / len(trades)
        avg_win = np.mean([t["pnl_pct"] for t in wins]) if wins else 0.0
        avg_loss = np.mean([t["pnl_pct"] for t in losses]) if losses else 0.0
        avg_hold = np.mean([t["hold_days"] for t in trades])
    else:
        win_rate = avg_win = avg_loss = avg_hold = 0.0

    return {
        "n_trades": len(trades),
        "trades_per_yr": len(trades) / max(n_years, 1),
        "cagr": cagr,
        "sharpe": sharpe,
        "max_dd": max_dd,
        "win_rate": win_rate,
        "avg_win_pct": avg_win,
        "avg_loss_pct": avg_loss,
        "avg_hold_days": avg_hold,
        "rets": rets,
        "trades": trades,
    }


def sweep(symbol_label: str, bars: pd.DataFrame, btc_rets: pd.Series) -> pd.DataFrame:
    grid = []
    # Tighter grid focused on findings: lower RSI entry rare, exit higher = let winners run
    for rsi_entry in [5, 10, 15]:
        for rsi_exit in [65, 75]:
            for time_stop in [5, 7, 10]:
                for stop_loss in [0.03, 0.05]:
                    for size in [0.10, 0.15, 0.20, 0.25, 0.30]:
                        grid.append((rsi_entry, rsi_exit, time_stop, stop_loss, size))

    rows = []
    for rsi_e, rsi_x, ts, sl, sz in grid:
        r = backtest_mr(bars, rsi_e, rsi_x, ts, sl, sz, use_trend_filter=True)
        if r["n_trades"] < 10:
            continue
        annual_dollar = r["cagr"] * INITIAL_EQUITY * LIVE_DEGRADATION * TRADER_SPLIT
        btc_aligned = btc_rets.reindex(r["rets"].index).fillna(0)
        btc_corr = float(r["rets"].corr(btc_aligned)) if r["rets"].std() > 0 else 0.0
        rows.append({
            "symbol": symbol_label,
            "rsi_e": rsi_e, "rsi_x": rsi_x, "ts": ts, "sl": sl, "sz": sz,
            "n_trades": r["n_trades"], "tpy": r["trades_per_yr"],
            "cagr": r["cagr"], "sharpe": r["sharpe"], "max_dd": r["max_dd"],
            "win_rate": r["win_rate"], "avg_hold": r["avg_hold_days"],
            "annual_$": annual_dollar, "btc_corr": btc_corr,
        })
    return pd.DataFrame(rows)


def main() -> None:
    logger.info("Fetching ^GSPC, ^NDX, BTC for sweep + correlation...")
    gspc_bars = fetch_index("^GSPC", start="2000-01-01")
    ndx_bars = fetch_index("^NDX", start="2000-01-01")
    logger.info(f"^GSPC: {len(gspc_bars)} bars from {gspc_bars['timestamp'].iloc[0].date()}")
    logger.info(f"^NDX: {len(ndx_bars)} bars from {ndx_bars['timestamp'].iloc[0].date()}")

    btc_bars = fetch_index("BTC-USD", start="2013-01-01")
    btc_rets = btc_bars["close"].pct_change().dropna()
    btc_rets.index = pd.DatetimeIndex(btc_bars["timestamp"])[: len(btc_rets)]

    df_gspc = sweep("GSPC", gspc_bars, btc_rets)
    df_ndx = sweep("NDX", ndx_bars, btc_rets)
    df = pd.concat([df_gspc, df_ndx], ignore_index=True)

    # FTMO-safe filter
    safe = df[(df["max_dd"] < 0.05) & (df["cagr"] > 0)].copy()

    print("\n" + "=" * 140)
    print(f"MEAN-REVERSION SWEEP — {len(df)} configs evaluated, {len(safe)} pass FTMO-safe filter (DD < 5%, CAGR > 0)")
    print("=" * 140)

    if len(safe) == 0:
        print("\nNO CONFIGS PASSED THE FILTER. Top 15 by Sharpe (all configs):")
        top = df.nlargest(15, "sharpe")
    else:
        print("\n--- Top 15 FTMO-safe configs by Sharpe ---")
        top = safe.nlargest(15, "sharpe")

    cols = ["symbol", "rsi_e", "rsi_x", "ts", "sl", "sz", "n_trades", "tpy",
            "cagr", "sharpe", "max_dd", "win_rate", "avg_hold", "annual_$", "btc_corr"]
    fmt = {
        "cagr": "{:+.2%}".format,
        "max_dd": "{:.2%}".format,
        "sharpe": "{:.2f}".format,
        "win_rate": "{:.1%}".format,
        "avg_hold": "{:.1f}".format,
        "tpy": "{:.1f}".format,
        "sl": "{:.0%}".format,
        "sz": "{:.0%}".format,
        "annual_$": "${:>7,.0f}".format,
        "btc_corr": "{:+.3f}".format,
    }
    print(top[cols].to_string(index=False, formatters=fmt))

    if len(safe) > 0:
        for sym in ("GSPC", "NDX"):
            sym_df = safe[safe["symbol"] == sym]
            if len(sym_df) == 0:
                continue
            best = sym_df.nlargest(1, "sharpe").iloc[0]
            print(f"\n--- Best FTMO-safe config on {sym} ---")
            print(f"  RSI entry < {int(best['rsi_e'])}, exit > {int(best['rsi_x'])}, "
                  f"time stop {int(best['ts'])}d, stop loss {best['sl']*100:.0f}%, size {best['sz']*100:.0f}%")
            print(f"  CAGR: {best['cagr']*100:+.2f}%  Sharpe: {best['sharpe']:.2f}  Max DD: {best['max_dd']*100:.2f}%")
            print(f"  Win rate: {best['win_rate']*100:.1f}%  Avg hold: {best['avg_hold']:.1f}d  "
                  f"Trades/yr: {best['tpy']:.1f}")
            print(f"  Annual $: ${best['annual_$']:,.0f} live on $100K (80% split)")
            print(f"  Correlation to BTC: {best['btc_corr']:+.3f}")

    # Aggregate by symbol to compare GSPC vs NDX
    print("\n--- Per-symbol summary (FTMO-safe only) ---")
    if len(safe) > 0:
        agg = safe.groupby("symbol").agg(
            n=("sharpe", "size"),
            mean_sharpe=("sharpe", "mean"),
            best_sharpe=("sharpe", "max"),
            mean_cagr=("cagr", "mean"),
            best_cagr=("cagr", "max"),
            mean_dd=("max_dd", "mean"),
        )
        print(agg.to_string(formatters={
            "mean_cagr": "{:+.2%}".format,
            "best_cagr": "{:+.2%}".format,
            "mean_dd": "{:.2%}".format,
            "mean_sharpe": "{:.2f}".format,
            "best_sharpe": "{:.2f}".format,
        }))

    print()


if __name__ == "__main__":
    main()
