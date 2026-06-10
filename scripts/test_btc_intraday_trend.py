"""A2 discovery-menu candidate: BTC golden-cross trend on 1h/4h bars.

Question (untested per project_standard_account_plan_2026_05_13): does BTC
trend persistence exist at sub-daily horizons — either BEATING the daily
3/50 incumbent or adding a DECORRELATED sleeve?

Data: data/btc_1h.csv (2019-04 .. 2026-05, ~62K hourly bars; free, cached).

Conventions (identical to the daily incumbent so only the timeframe varies):
  long-only, 15% sizing, 10 bps round-trip + 5 bps/side slippage,
  swap 0.085%/day charged per UTC-midnight crossing, stop at
  min(atr_mult x ATR14%, 4% inner kill), entries/exits at completed-bar
  closes, stop fills at the stop price when the bar's low crosses it.

Protocol:
  1. In-sample discovery 2019-04 .. 2022-12 over a fixed ~40-config grid.
  2. Out-of-sample 2023-01 .. 2026-05 for ALL configs (so selection bias is
     visible), ranked by IS Sharpe.
  3. Incumbent benchmark: daily 3/50/1.5x (4% cap) on daily bars built from
     the SAME 1h data, same windows.
  4. Daily-return correlation of the IS-best candidates vs the incumbent.

Kill criteria (pre-registered):
  - OOS live income < ~$1.5K/yr at $200K (x0.60 degradation x0.80 split):
    too small to deploy (mean-reversion precedent died at $373-700/yr).
  - As replacement: must beat incumbent OOS on income AND Sharpe.
  - As 4th sleeve: daily-return correlation vs incumbent must be < 0.5
    (Fib precedent died at 0.78 corr).

Run: python -m scripts.test_btc_intraday_trend
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.risk.swap_rates import BTC_SWAP_PCT_PER_DAY

SIZE = 0.15
COST_ONE_WAY = (10.0 / 2 + 5.0) / 1e4
SWAP_DAY = BTC_SWAP_PCT_PER_DAY
INNER_KILL = 0.04
ATR_WINDOW = 14
ACCOUNT = 200_000.0
LIVE_MULT = 0.60 * 0.80

IS_END = pd.Timestamp("2022-12-31 23:59")
OOS_START = pd.Timestamp("2023-01-01")

GRID = {
    1: [(12, 72), (12, 120), (24, 120), (24, 168), (24, 240),
        (48, 240), (48, 336), (72, 336), (8, 48), (36, 168)],
    4: [(3, 18), (3, 30), (6, 30), (6, 42), (6, 60),
        (12, 60), (12, 84), (18, 84), (9, 50), (4, 24)],
}
ATR_MULTS = [2.0, 3.5]


def load_1h() -> pd.DataFrame:
    df = pd.read_csv("data/btc_1h.csv", parse_dates=["timestamp"])
    return df.dropna().sort_values("timestamp").reset_index(drop=True)


def resample(df1h: pd.DataFrame, hours: int) -> pd.DataFrame:
    if hours == 1:
        return df1h.copy()
    g = df1h.set_index("timestamp").resample(f"{hours}h").agg(
        {"open": "first", "high": "max", "low": "min", "close": "last"}
    ).dropna().reset_index()
    return g


def to_daily(df1h: pd.DataFrame) -> pd.DataFrame:
    g = df1h.set_index("timestamp").resample("1D").agg(
        {"open": "first", "high": "max", "low": "min", "close": "last"}
    ).dropna().reset_index()
    return g


def backtest(bars: pd.DataFrame, fast: int, slow: int, atr_mult: float,
             start=None, end=None) -> dict:
    """Bar-close trend backtest with the incumbent's friction model.

    Returns metrics plus a daily-sampled equity series (for Sharpe and
    cross-system correlation on a common calendar).
    """
    df = bars
    if start is not None or end is not None:
        # Warm-up: keep `slow + ATR_WINDOW` bars BEFORE the window so the
        # first in-window bars have valid MAs/ATR.
        mask = pd.Series(True, index=df.index)
        if start is not None:
            first = df.index[df["timestamp"] >= start]
            if len(first) == 0:
                return {}
            lo = max(0, first[0] - (slow + ATR_WINDOW + 2))
            mask &= df.index >= lo
        if end is not None:
            mask &= df["timestamp"] <= end
        df = df.loc[mask].reset_index(drop=True)
    ts = df["timestamp"].values
    close = df["close"].values
    low = df["low"].values
    n = len(close)
    if n < slow + ATR_WINDOW + 10:
        return {}

    prev_close = df["close"].shift(1)
    tr = pd.concat([df["high"] - df["low"],
                    (df["high"] - prev_close).abs(),
                    (df["low"] - prev_close).abs()], axis=1).max(axis=1)
    atr = (tr.rolling(ATR_WINDOW).mean() / df["close"]).values
    fast_ma = df["close"].rolling(fast).mean().values
    slow_ma = df["close"].rolling(slow).mean().values
    dates = df["timestamp"].dt.date.values

    trade_start = start if start is not None else df["timestamp"].iloc[0]

    pos = 0
    entry = 0.0
    stop_price = 0.0
    equity = 1.0
    trades = []
    cost_paid = 0.0
    swap_paid = 0.0
    day_equity: dict = {}

    for i in range(slow, n):
        if df["timestamp"].iloc[i] < trade_start:
            day_equity[dates[i]] = equity
            continue
        sig = 1 if fast_ma[i] > slow_ma[i] else 0
        if pos == 1:
            # Swap on UTC-midnight crossing (bar i opens a new date).
            if dates[i] != dates[i - 1]:
                equity *= (1 - SWAP_DAY * SIZE)
                swap_paid += SWAP_DAY * SIZE
            if low[i] < stop_price:
                ret = (stop_price - close[i - 1]) / close[i - 1]
                equity *= (1 + ret * SIZE - COST_ONE_WAY * SIZE)
                cost_paid += COST_ONE_WAY * SIZE
                trades.append((stop_price - entry) / entry)
                pos = 0
            elif sig == 0:
                ret = (close[i] - close[i - 1]) / close[i - 1]
                equity *= (1 + ret * SIZE - COST_ONE_WAY * SIZE)
                cost_paid += COST_ONE_WAY * SIZE
                trades.append((close[i] - entry) / entry)
                pos = 0
            else:
                equity *= (1 + (close[i] - close[i - 1]) / close[i - 1] * SIZE)
        if pos == 0 and sig == 1 and not np.isnan(atr[i]) and atr[i] > 0:
            pos = 1
            entry = close[i]
            stop_price = entry * (1 - min(atr_mult * atr[i], INNER_KILL))
            equity *= (1 - COST_ONE_WAY * SIZE)
            cost_paid += COST_ONE_WAY * SIZE
        day_equity[dates[i]] = equity

    eq = pd.Series(day_equity).sort_index()
    rets = eq.pct_change().dropna()
    years = len(eq) / 365.25
    if years <= 0 or eq.iloc[-1] <= 0:
        return {}
    cagr = eq.iloc[-1] ** (1 / years) - 1
    sharpe = (rets.mean() / rets.std() * np.sqrt(365.25)
              if len(rets) > 1 and rets.std() > 0 else 0.0)
    peak = eq.cummax()
    max_dd = float(((peak - eq) / peak).max())
    wins = sum(1 for t in trades if t > 0)
    return {
        "cagr": cagr,
        "live_usd": cagr * ACCOUNT * LIVE_MULT,
        "sharpe": sharpe,
        "max_dd": max_dd,
        "n_trades": len(trades),
        "trades_yr": len(trades) / years,
        "win_rate": wins / len(trades) if trades else 0.0,
        "cost_yr_pct": cost_paid / years,
        "swap_yr_pct": swap_paid / years,
        "daily_equity": eq,
        "years": years,
    }


def fmt_row(name: str, r: dict) -> str:
    return (f"{name:<22} {r['cagr']*100:+7.2f}%  ${r['live_usd']:>7,.0f}"
            f"  {r['sharpe']:5.2f}  {r['max_dd']*100:5.1f}%"
            f"  {r['trades_yr']:6.1f}  {r['win_rate']*100:4.0f}%"
            f"  {r['cost_yr_pct']*100:5.2f}%")


HEADER = (f"{'config':<22} {'CAGR':>8}  {'live$/yr':>8}  {'Sharpe':>5}"
          f"  {'MaxDD':>5}  {'tr/yr':>6}  {'win%':>4}  {'cost/yr':>7}")


def main() -> None:
    df1h = load_1h()
    print(f"Data: {df1h['timestamp'].iloc[0]} .. {df1h['timestamp'].iloc[-1]}"
          f"  ({len(df1h)} 1h bars)")
    daily = to_daily(df1h)

    # Incumbent benchmark on the same data (daily 3/50/1.5x, 4% cap).
    inc_is = backtest(daily, 3, 50, 1.5, end=IS_END)
    inc_oos = backtest(daily, 3, 50, 1.5, start=OOS_START)
    inc_full = backtest(daily, 3, 50, 1.5)

    results = []
    for hours, pairs in GRID.items():
        bars = resample(df1h, hours)
        for fast, slow in pairs:
            for am in ATR_MULTS:
                name = f"{hours}h {fast}/{slow} atr{am}"
                r_is = backtest(bars, fast, slow, am, end=IS_END)
                r_oos = backtest(bars, fast, slow, am, start=OOS_START)
                if not r_is or not r_oos:
                    continue
                results.append((name, hours, fast, slow, am, r_is, r_oos))

    results.sort(key=lambda x: x[5]["sharpe"], reverse=True)

    print(f"\n=== IN-SAMPLE 2019-04 .. 2022-12 (top 10 of {len(results)} by IS Sharpe) ===")
    print(HEADER)
    for name, *_rest, r_is, _r_oos in results[:10]:
        print(fmt_row(name, r_is))
    print(fmt_row("DAILY 3/50 incumbent", inc_is))

    print("\n=== OUT-OF-SAMPLE 2023-01 .. 2026-05 (same top 10, frozen) ===")
    print(HEADER)
    for name, *_rest, _r_is, r_oos in results[:10]:
        print(fmt_row(name, r_oos))
    print(fmt_row("DAILY 3/50 incumbent", inc_oos))

    # Correlation of the IS-best 3 candidates vs incumbent (full window).
    print("\n=== Daily-return correlation vs incumbent (full window) ===")
    inc_rets = inc_full["daily_equity"].pct_change().dropna()
    for name, hours, fast, slow, am, _r_is, _r_oos in results[:3]:
        bars = resample(df1h, hours)
        r_full = backtest(bars, fast, slow, am)
        cand = r_full["daily_equity"].pct_change().dropna()
        joined = pd.concat([inc_rets, cand], axis=1, join="inner").dropna()
        corr = joined.corr().iloc[0, 1] if len(joined) > 30 else float("nan")
        print(f"  {name:<22} corr={corr:+.2f}")

    # Pre-registered verdict.
    print("\n=== VERDICT (pre-registered criteria) ===")
    best = results[0]
    b_oos = best[6]
    print(f"IS-best: {best[0]}")
    print(f"  OOS live income ${b_oos['live_usd']:,.0f}/yr "
          f"(bar: >= $1,500/yr)  -> {'PASS' if b_oos['live_usd'] >= 1500 else 'FAIL'}")
    print(f"  OOS Sharpe {b_oos['sharpe']:.2f} vs incumbent {inc_oos['sharpe']:.2f} "
          f"-> {'beats' if b_oos['sharpe'] > inc_oos['sharpe'] else 'loses to'} incumbent")
    print(f"  OOS income vs incumbent ${b_oos['live_usd']:,.0f} vs "
          f"${inc_oos['live_usd']:,.0f}")


if __name__ == "__main__":
    main()
