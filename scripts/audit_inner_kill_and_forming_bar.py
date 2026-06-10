"""Audit 2026-06-09: quantify two BTC live-vs-backtest divergences.

A) INNER-KILL BINDING. Live runners enforce a fixed 4% per-position inner
   kill (broker.btc.inner_kill_pct) checked every 5 minutes, on top of the
   ATR stop (1.5 x 14d ATR%). The backtests that validated 1.5x ATR
   (test_btc_atr_stop_sweep / test_btc_ma_walkforward) never model the
   inner kill. Whenever 14d ATR% > 4%/1.5 = 2.67%, the live stop is the
   4% kill, NOT the backtested ATR stop. This script measures how often
   that binds and what the P&L difference is.

B) FORMING-BAR SIGNALS. BTCTrendRunner._check_signal runs HOURLY and
   computes golden_cross_signals on MT5 D1 bars where the last row is the
   current FORMING daily bar (copy_rates_range includes it). The backtest
   uses completed closes only. With a 3-day fast MA the partial bar can
   flip the cross intraday, producing entries/exits the backtest never
   makes. Using the 1h cache (data/btc_1h.csv) this script emulates the
   hourly check and compares it to the close-confirmed baseline.

Conventions match scripts/test_btc_ma_walkforward.py:
  size 15%, cost 10 bps round-trip + 5 bps/side slippage, ATR(14),
  MA 3/50, swap from src.risk.swap_rates.BTC_SWAP_PCT_PER_DAY.

Run: python -m scripts.audit_inner_kill_and_forming_bar
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.risk.swap_rates import BTC_SWAP_PCT_PER_DAY

FAST, SLOW = 3, 50
ATR_WINDOW = 14
ATR_STOP_MULT = 1.5
INNER_KILL_PCT = 0.04
POSITION_SIZE_PCT = 0.15
COST_ONE_WAY = (10.0 / 2 + 5.0) / 1e4  # 10 bps RT + 5 bps/side slippage
SWAP = BTC_SWAP_PCT_PER_DAY
ACCOUNT = 200_000.0
LIVE_MULT = 0.60 * 0.80  # degradation x trader split


def fetch_btc_daily() -> pd.DataFrame:
    import yfinance as yf
    df = yf.Ticker("BTC-USD").history(
        start="2013-01-01", end="2026-06-09", interval="1d", auto_adjust=False,
    )
    df = df.reset_index()
    df.columns = [str(c).lower() for c in df.columns]
    if "date" in df.columns:
        df = df.rename(columns={"date": "timestamp"})
    df["timestamp"] = pd.to_datetime(df["timestamp"]).dt.tz_localize(None)
    return df[["timestamp", "open", "high", "low", "close"]].dropna().reset_index(drop=True)


def atr_pct_series(df: pd.DataFrame) -> pd.Series:
    prev_close = df["close"].shift(1)
    tr = pd.concat(
        [df["high"] - df["low"], (df["high"] - prev_close).abs(),
         (df["low"] - prev_close).abs()], axis=1,
    ).max(axis=1)
    return tr.rolling(ATR_WINDOW, min_periods=ATR_WINDOW).mean() / df["close"]


def backtest_daily(df: pd.DataFrame, *, cap_stop_at_inner_kill: bool) -> dict:
    """Replicates btc_trend.backtest_btc_trend mechanics (close-confirmed
    signals, stop vs intraday low, exit-day swap, no entry-day swap), with
    an optional min(ATR stop, 4%) cap emulating the live inner kill."""
    close = df["close"].values
    low = df["low"].values
    atr = atr_pct_series(df).values
    fast = df["close"].rolling(FAST).mean().values
    slow = df["close"].rolling(SLOW).mean().values

    pos = 0
    entry_price = 0.0
    stop_dist = 0.0
    equity = 1.0
    eq_curve = [1.0]
    trades = []
    n_capped = 0
    n_entries = 0
    for i in range(SLOW, len(close)):
        sig = 1 if fast[i] > slow[i] else 0
        prev_c, cur_c = close[i - 1], close[i]
        if pos == 0:
            eq_curve.append(equity)
            if sig == 1 and not np.isnan(atr[i]):
                pos = 1
                entry_price = cur_c
                n_entries += 1
                atr_dist = ATR_STOP_MULT * atr[i]
                if cap_stop_at_inner_kill and atr_dist > INNER_KILL_PCT:
                    stop_dist = INNER_KILL_PCT
                    n_capped += 1
                else:
                    stop_dist = atr_dist
                equity *= (1 - COST_ONE_WAY * POSITION_SIZE_PCT)
                eq_curve[-1] = equity
        else:
            stop_price = entry_price * (1 - stop_dist)
            swap_drag = SWAP * POSITION_SIZE_PCT
            if low[i] < stop_price:
                marginal = (stop_price - prev_c) / prev_c
                equity *= (1 + marginal * POSITION_SIZE_PCT
                           - COST_ONE_WAY * POSITION_SIZE_PCT - swap_drag)
                trades.append((stop_price - entry_price) / entry_price)
                pos = 0
            elif sig == 0:
                marginal = (cur_c - prev_c) / prev_c
                equity *= (1 + marginal * POSITION_SIZE_PCT
                           - COST_ONE_WAY * POSITION_SIZE_PCT - swap_drag)
                trades.append((cur_c - entry_price) / entry_price)
                pos = 0
            else:
                equity *= (1 + (cur_c - prev_c) / prev_c * POSITION_SIZE_PCT - swap_drag)
            eq_curve.append(equity)

    eq = np.array(eq_curve)
    years = len(eq) / 365.25
    rets = np.diff(eq) / eq[:-1]
    sharpe = rets.mean() / rets.std() * np.sqrt(365.25) if rets.std() > 0 else 0.0
    peak = np.maximum.accumulate(eq)
    max_dd = float(((peak - eq) / peak).max())
    return {
        "total_return": eq[-1] - 1,
        "yearly_gross_pct": (eq[-1] ** (1 / years) - 1),
        "sharpe": sharpe,
        "max_dd": max_dd,
        "n_trades": len(trades),
        "n_entries": n_entries,
        "n_capped": n_capped,
        "years": years,
    }


def analysis_a() -> None:
    df = fetch_btc_daily()
    print(f"\n=== A) INNER-KILL (4%) vs ATR STOP (1.5x) — daily BTC-USD "
          f"{df['timestamp'].iloc[0].date()} .. {df['timestamp'].iloc[-1].date()} ===")
    atr = atr_pct_series(df)
    valid = atr.dropna()
    binding = (ATR_STOP_MULT * valid > INNER_KILL_PCT)
    print(f"All days: ATR% median={valid.median():.2%}  mean={valid.mean():.2%}")
    print(f"Days where 1.5xATR > 4% (inner kill binds): {binding.mean():.1%}")
    # Recent era matters more for forward expectations.
    recent = atr[df["timestamp"] >= "2023-01-01"].dropna()
    print(f"2023+ days where inner kill binds: {(ATR_STOP_MULT * recent > INNER_KILL_PCT).mean():.1%}"
          f"  (ATR% median {recent.median():.2%})")

    base = backtest_daily(df, cap_stop_at_inner_kill=False)
    capped = backtest_daily(df, cap_stop_at_inner_kill=True)
    print(f"\nBacktest as validated (1.5xATR only):")
    print(f"  gross CAGR {base['yearly_gross_pct']:.2%}  sharpe {base['sharpe']:.2f}"
          f"  maxDD {base['max_dd']:.2%}  trades {base['n_trades']}")
    print(f"Live behavior (stop = min(1.5xATR, 4%)):")
    print(f"  gross CAGR {capped['yearly_gross_pct']:.2%}  sharpe {capped['sharpe']:.2f}"
          f"  maxDD {capped['max_dd']:.2%}  trades {capped['n_trades']}"
          f"  capped entries {capped['n_capped']}/{capped['n_entries']}")
    delta_yr = (capped["yearly_gross_pct"] - base["yearly_gross_pct"]) * ACCOUNT * LIVE_MULT
    print(f"\nLive-dollar delta at $200K (60% degr x 80% split): {delta_yr:+,.0f}/yr")


def emulate_hourly(df1h: pd.DataFrame, daily: pd.DataFrame) -> dict:
    """Hourly forming-bar emulation of BTCTrendRunner._check_signal.

    Maintains completed daily closes; at each hour the 'current day' close is
    the latest 1h close. Signal = mean(last FAST incl partial) > mean(last
    SLOW incl partial). Entry/exit at the hour's close. ATR stop (computed on
    completed days at entry, matching the runner's bar fetch closely enough)
    checked against each hour's low; inner kill 4% included (live reality).
    """
    df1h = df1h.copy()
    df1h["date"] = df1h["timestamp"].dt.date

    # Completed-day closes/highs/lows keyed by date, built from the 1h data
    # itself so both paths see identical price history.
    dgrp = df1h.groupby("date")
    dclose = dgrp["close"].last()
    dhigh = dgrp["high"].max()
    dlow = dgrp["low"].min()
    ddf = pd.DataFrame({"close": dclose, "high": dhigh, "low": dlow})
    ddf.index = pd.to_datetime(ddf.index)

    dates = list(ddf.index.date)
    date_pos = {d: i for i, d in enumerate(dates)}
    closes = ddf["close"].values

    # Daily ATR% on completed bars (what the runner sees just after midnight;
    # intraday it includes a partial last TR — second-order, ignored).
    prev_close = ddf["close"].shift(1)
    tr = pd.concat(
        [ddf["high"] - ddf["low"], (ddf["high"] - prev_close).abs(),
         (ddf["low"] - prev_close).abs()], axis=1,
    ).max(axis=1)
    atrp = (tr.rolling(ATR_WINDOW).mean() / ddf["close"]).values

    pos = 0
    entry = 0.0
    stop_price = 0.0
    equity = 1.0
    last_mtm_close = 0.0
    trades = []
    n_entries = 0
    eq_daily = []
    cur_day = None

    rows = df1h[["timestamp", "close", "low"]].itertuples(index=False)
    for ts, c, lo in rows:
        d = ts.date()
        di = date_pos[d]
        if di < SLOW + ATR_WINDOW:
            continue
        if cur_day is None:
            cur_day = d
        if d != cur_day:
            # day rolled: book MTM on yesterday's close for held positions
            if pos == 1:
                prev_i = date_pos[cur_day]
                pc = closes[prev_i]
                equity *= (1 + (pc - last_mtm_close) / last_mtm_close * POSITION_SIZE_PCT
                           - SWAP * POSITION_SIZE_PCT)
                last_mtm_close = pc
            eq_daily.append(equity)
            cur_day = d

        # forming-bar MAs: last (N-1) completed closes + current hourly close
        f = (closes[di - FAST + 1: di].sum() + c) / FAST
        s = (closes[di - SLOW + 1: di].sum() + c) / SLOW
        sig = 1 if f > s else 0

        if pos == 0:
            if sig == 1 and not np.isnan(atrp[di - 1]):
                pos = 1
                n_entries += 1
                entry = c
                last_mtm_close = c
                dist = ATR_STOP_MULT * atrp[di - 1]
                dist = min(dist, INNER_KILL_PCT)
                stop_price = entry * (1 - dist)
                equity *= (1 - COST_ONE_WAY * POSITION_SIZE_PCT)
        else:
            if lo <= stop_price:
                equity *= (1 + (stop_price - last_mtm_close) / last_mtm_close * POSITION_SIZE_PCT
                           - COST_ONE_WAY * POSITION_SIZE_PCT)
                trades.append((stop_price - entry) / entry)
                pos = 0
            elif sig == 0:
                equity *= (1 + (c - last_mtm_close) / last_mtm_close * POSITION_SIZE_PCT
                           - COST_ONE_WAY * POSITION_SIZE_PCT)
                trades.append((c - entry) / entry)
                pos = 0

    eq = np.array(eq_daily)
    years = len(eq) / 365.25
    rets = np.diff(eq) / eq[:-1]
    sharpe = rets.mean() / rets.std() * np.sqrt(365.25) if len(rets) and rets.std() > 0 else 0.0
    peak = np.maximum.accumulate(eq)
    max_dd = float(((peak - eq) / peak).max()) if len(eq) else 0.0
    return {
        "total_return": eq[-1] - 1 if len(eq) else 0.0,
        "yearly_gross_pct": (eq[-1] ** (1 / years) - 1) if len(eq) else 0.0,
        "sharpe": sharpe,
        "max_dd": max_dd,
        "n_trades": len(trades),
        "n_entries": n_entries,
        "years": years,
    }


def analysis_b() -> None:
    df1h = pd.read_csv("data/btc_1h.csv", parse_dates=["timestamp"])
    df1h = df1h.dropna().sort_values("timestamp").reset_index(drop=True)
    print(f"\n=== B) FORMING-BAR HOURLY SIGNALS vs CLOSE-CONFIRMED — 1h cache "
          f"{df1h['timestamp'].iloc[0]} .. {df1h['timestamp'].iloc[-1]} ===")

    # Close-confirmed baseline on daily bars built from the same 1h data,
    # with the live stop (min(1.5xATR,4%)) so ONLY the signal timing differs.
    g = df1h.copy()
    g["date"] = g["timestamp"].dt.date
    dgrp = g.groupby("date")
    daily = pd.DataFrame({
        "timestamp": pd.to_datetime(dgrp["timestamp"].first().index),
        "open": dgrp["open"].first(),
        "high": dgrp["high"].max(),
        "low": dgrp["low"].min(),
        "close": dgrp["close"].last(),
    }).reset_index(drop=True)

    base = backtest_daily(daily, cap_stop_at_inner_kill=True)
    live = emulate_hourly(df1h, daily)

    print(f"Close-confirmed (backtest assumption):")
    print(f"  gross CAGR {base['yearly_gross_pct']:.2%}  sharpe {base['sharpe']:.2f}"
          f"  maxDD {base['max_dd']:.2%}  round-trips {base['n_trades']}"
          f"  ({base['n_trades']/base['years']:.1f}/yr)")
    print(f"Hourly forming-bar (live behavior):")
    print(f"  gross CAGR {live['yearly_gross_pct']:.2%}  sharpe {live['sharpe']:.2f}"
          f"  maxDD {live['max_dd']:.2%}  round-trips {live['n_trades']}"
          f"  ({live['n_trades']/live['years']:.1f}/yr)")
    delta_yr = (live["yearly_gross_pct"] - base["yearly_gross_pct"]) * ACCOUNT * LIVE_MULT
    print(f"\nLive-dollar delta at $200K (60% degr x 80% split): {delta_yr:+,.0f}/yr")
    print(f"Extra round-trips/yr from forming-bar churn: "
          f"{live['n_trades']/live['years'] - base['n_trades']/base['years']:+.1f}")


if __name__ == "__main__":
    analysis_a()
    analysis_b()
