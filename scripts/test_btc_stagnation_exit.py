"""Time-based stagnation exit on BTC bot.

Different mechanic from the failed ratchet/partial tests: after MFE >= K1 ATR,
close if no new MFE peak in N bars. Exits on lack of progress, not retracement.

Hypothesis: trends in BTC eventually consolidate before either resuming (false
stagnation) or rolling over (real stagnation). The death cross catches roll-over
late. A stagnation exit catches the early consolidation that often precedes
roll-over, AND it does NOT exit on simple retraces (which is what hurt ratchet).

Sweep:
  K1 (activation threshold ATR): {3, 5}
  stagnation_bars (N): {10, 20, 30, 60}

Run: python -m scripts.test_btc_stagnation_exit
"""
from __future__ import annotations

import logging
from typing import Optional

import numpy as np
import pandas as pd
import yfinance as yf

logging.basicConfig(level=logging.WARNING, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)

FAST_MA = 5
SLOW_MA = 75
ATR_STOP_MULT = 2.0
ATR_WINDOW = 14
POSITION_SIZE_PCT = 0.15

INITIAL_EQUITY = 100_000.0
LIVE_DEGRADATION = 0.60
TRADER_SPLIT = 0.80

COST_ROUND_TRIP_BPS = 10.0
SLIPPAGE_BPS_PER_SIDE = 5.0
COST_ONE_WAY = (COST_ROUND_TRIP_BPS / 2 + SLIPPAGE_BPS_PER_SIDE) / 1e4
SWAP_PCT_PER_DAY = 0.00072

DATA_START = "2010-01-01"
DATA_END = "2026-05-11"

SUB_WINDOWS = [
    ("2010-2014", 2010, 2014),
    ("2014-2018", 2014, 2018),
    ("2018-2022", 2018, 2022),
    ("2022-2026", 2022, 2026),
]

# (K1_activation_atr, stagnation_bars, label)
STAG_CONFIGS = [
    (3.0, 10, "K1=3 stale=10"),
    (3.0, 20, "K1=3 stale=20"),
    (3.0, 30, "K1=3 stale=30"),
    (3.0, 60, "K1=3 stale=60"),
    (5.0, 10, "K1=5 stale=10"),
    (5.0, 20, "K1=5 stale=20"),
    (5.0, 30, "K1=5 stale=30"),
    (5.0, 60, "K1=5 stale=60"),
]


def fetch_btc(start: str = DATA_START, end: str = DATA_END) -> pd.DataFrame:
    df = yf.Ticker("BTC-USD").history(start=start, end=end, interval="1d", auto_adjust=False)
    df = df.reset_index()
    df.columns = [str(c).lower() for c in df.columns]
    if "date" in df.columns:
        df = df.rename(columns={"date": "timestamp"})
    df["timestamp"] = pd.to_datetime(df["timestamp"]).dt.tz_localize(None)
    return df[["timestamp", "open", "high", "low", "close"]].dropna().reset_index(drop=True)


def _atr_pct(close: pd.Series, high: pd.Series, low: pd.Series,
             window: int = ATR_WINDOW) -> pd.Series:
    prev_close = close.shift(1)
    tr = pd.concat(
        [high - low, (high - prev_close).abs(), (low - prev_close).abs()],
        axis=1,
    ).max(axis=1)
    return tr.rolling(window=window, min_periods=window).mean() / close


def _atr_price(close: pd.Series, high: pd.Series, low: pd.Series,
               window: int = ATR_WINDOW) -> pd.Series:
    prev_close = close.shift(1)
    tr = pd.concat(
        [high - low, (high - prev_close).abs(), (low - prev_close).abs()],
        axis=1,
    ).max(axis=1)
    return tr.rolling(window=window, min_periods=window).mean()


def _golden_cross(close: pd.Series, fast: int, slow: int) -> pd.Series:
    f = close.rolling(fast).mean()
    s = close.rolling(slow).mean()
    sig = (f > s).astype(float)
    sig.iloc[: slow - 1] = np.nan
    return sig


def _backtest(
    bars: pd.DataFrame,
    K1: Optional[float] = None,
    stagnation_bars: Optional[int] = None,
) -> dict:
    df = bars.copy().reset_index(drop=True)
    close = df["close"].values
    low   = df["low"].values
    n = len(df)

    atr_pct_s = _atr_pct(df["close"], df["high"], df["low"])
    atr_price_s = _atr_price(df["close"], df["high"], df["low"])
    sig = _golden_cross(df["close"], FAST_MA, SLOW_MA).values

    daily_net = np.zeros(n)

    in_position = False
    entry_bar = -1
    entry_price = 0.0
    entry_atr_pct_v = 0.0
    entry_atr_price_v = 0.0
    static_stop_price = 0.0
    mfe_atr_units = 0.0
    bars_since_new_mfe = 0
    stag_armed = False  # have we crossed K1?
    trades = []
    stag_exits = 0

    start_i = max(SLOW_MA, ATR_WINDOW + 1)

    for i in range(start_i, n):
        prev_close = close[i - 1]
        cur_close  = close[i]
        cur_sig    = sig[i] if not np.isnan(sig[i]) else 0.0
        cur_atr_pct = float(atr_pct_s.iloc[i]) if not np.isnan(atr_pct_s.iloc[i]) else 0.0
        cur_atr_price = float(atr_price_s.iloc[i]) if not np.isnan(atr_price_s.iloc[i]) else 0.0

        if not in_position:
            if cur_sig == 1.0 and cur_atr_pct > 0:
                in_position = True
                entry_bar = i
                entry_price = cur_close
                entry_atr_pct_v = cur_atr_pct
                entry_atr_price_v = cur_atr_price
                static_stop_price = entry_price * (1.0 - ATR_STOP_MULT * entry_atr_pct_v)
                mfe_atr_units = 0.0
                bars_since_new_mfe = 0
                stag_armed = False
                daily_net[i] -= COST_ONE_WAY * POSITION_SIZE_PCT
            continue

        exit_reason = None
        fill_price = cur_close
        marginal_ret = (cur_close - prev_close) / prev_close

        if low[i] < static_stop_price:
            exit_reason = "atr_stop"
            fill_price = static_stop_price
            marginal_ret = (static_stop_price - prev_close) / prev_close
        elif cur_sig == 0.0:
            exit_reason = "death_cross"
        elif (K1 is not None and stagnation_bars is not None
              and stag_armed and bars_since_new_mfe >= stagnation_bars):
            exit_reason = "stagnation"

        daily_net[i] += (
            marginal_ret * POSITION_SIZE_PCT
            - SWAP_PCT_PER_DAY * POSITION_SIZE_PCT
        )

        if exit_reason is not None:
            if exit_reason == "stagnation":
                stag_exits += 1
            daily_net[i] -= COST_ONE_WAY * POSITION_SIZE_PCT
            trades.append({
                "entry_bar": entry_bar, "exit_bar": i,
                "entry_price": entry_price, "exit_price": fill_price,
                "pnl_pct": (fill_price - entry_price) / entry_price,
                "reason": exit_reason,
                "mfe_atr_units": mfe_atr_units,
            })
            in_position = False
            entry_bar = -1
            entry_price = 0.0
            mfe_atr_units = 0.0
            bars_since_new_mfe = 0
            stag_armed = False
        else:
            # Update MFE
            if entry_atr_price_v > 0:
                cur_unrealized_atr = (cur_close - entry_price) / entry_atr_price_v
                if cur_unrealized_atr > mfe_atr_units:
                    mfe_atr_units = cur_unrealized_atr
                    bars_since_new_mfe = 0
                    if K1 is not None and mfe_atr_units >= K1:
                        stag_armed = True
                else:
                    bars_since_new_mfe += 1

    ts = pd.DatetimeIndex(df["timestamp"])
    daily_net_s = pd.Series(daily_net)
    eq = (1.0 + daily_net_s).cumprod().values
    n_years = n / 365.25
    cagr = float(eq[-1]) ** (1.0 / max(n_years, 1e-9)) - 1.0
    sharpe = (
        daily_net.mean() / daily_net.std() * np.sqrt(365.25)
        if daily_net.std() > 0 else 0.0
    )
    peak = np.maximum.accumulate(eq)
    max_dd = float(((peak - eq) / peak).max())
    live_income = cagr * INITIAL_EQUITY * LIVE_DEGRADATION * TRADER_SPLIT

    by_year = daily_net_s.groupby(ts.year)
    yearly_ret = by_year.apply(lambda r: float((1.0 + r).prod() - 1.0))

    # Capture analysis on big winners
    n_big = 0
    big_mfe_sum = 0.0
    big_cap_sum = 0.0
    for t in trades:
        captured_atr_proxy = t["mfe_atr_units"] if t["reason"] != "death_cross" else t["mfe_atr_units"]
        if t["mfe_atr_units"] >= 5.0:
            n_big += 1
            big_mfe_sum += t["mfe_atr_units"]
            entry_atr_price = (close[t["entry_bar"]] - t["entry_price"]) / 1 if t["entry_bar"] >= 0 else 0
            # we don't carry entry_atr_price per trade; estimate capture from pnl
            cap_proxy_atr = (t["exit_price"] - t["entry_price"]) / t["entry_price"] / 0.05  # rough — 5% atr_pct
            big_cap_sum += max(cap_proxy_atr, 0.0)

    return {
        "cagr": cagr,
        "sharpe": sharpe,
        "max_dd": max_dd,
        "live_income": live_income,
        "n_trades": len(trades),
        "stag_exits": stag_exits,
        "yearly_ret": yearly_ret,
        "trades": trades,
    }


def _sub_window_live_income(yearly_ret: pd.Series, start_yr: int, end_yr: int) -> float:
    sub = yearly_ret[(yearly_ret.index >= start_yr) & (yearly_ret.index < end_yr)]
    if len(sub) == 0:
        return 0.0
    n_years = end_yr - start_yr
    cagr = float((1.0 + sub).prod()) ** (1.0 / max(n_years, 1)) - 1.0
    return cagr * INITIAL_EQUITY * LIVE_DEGRADATION * TRADER_SPLIT


def main():
    print("=" * 92)
    print("TIME-BASED STAGNATION EXIT ON BTC")
    print("=" * 92)
    print(f"  After MFE >= K1 ATR, exit if no new MFE peak in N bars.")
    print()

    print("Fetching BTC-USD...")
    bars = fetch_btc()
    print(f"  Loaded {len(bars)} bars: {bars['timestamp'].iloc[0].date()} -> "
          f"{bars['timestamp'].iloc[-1].date()}")
    print()

    print("Baseline...")
    baseline = _backtest(bars, K1=None)
    print(f"  CAGR {baseline['cagr']:.2%}  Sharpe {baseline['sharpe']:.3f}  "
          f"MaxDD {baseline['max_dd']:.2%}  live ${baseline['live_income']:,.0f}/yr")
    print()

    base_sw = {
        name: _sub_window_live_income(baseline["yearly_ret"], s, e)
        for name, s, e in SUB_WINDOWS
    }

    print("Variants...")
    print()
    header = (f"  {'Config':<22} {'live$/yr':>9} {'delta':>8} {'Sharpe':>7} "
              f"{'MaxDD':>6} {'stExit':>7}")
    print(header)
    print("  " + "-" * 62)

    results: dict[str, dict] = {}
    for K1, sbar, label in STAG_CONFIGS:
        r = _backtest(bars, K1=K1, stagnation_bars=sbar)
        delta = r["live_income"] - baseline["live_income"]
        d_str = f"{delta:+,.0f}"
        print(f"  {label:<22} {r['live_income']:>9,.0f} {d_str:>8} {r['sharpe']:>7.3f} "
              f"{r['max_dd']:>6.1%} {r['stag_exits']:>7}")
        results[label] = r

    best_label = max(results, key=lambda lb: results[lb]["live_income"])
    best = results[best_label]
    delta_best = best["live_income"] - baseline["live_income"]
    dd_delta = best["max_dd"] - baseline["max_dd"]

    print()
    print(f"  Best by live income: {best_label}")
    print()
    print("  Sub-window comparison:")
    print(f"  {'Window':<14} {'Baseline':>10} {'Best':>10} {'Delta':>11} {'Pass?':>6}")
    print("  " + "-" * 55)
    sw_positive = 0
    for name, s, e in SUB_WINDOWS:
        base_inc = base_sw[name]
        best_inc = _sub_window_live_income(best["yearly_ret"], s, e)
        d = best_inc - base_inc
        ok = "yes" if d >= 0 else "NO"
        if d >= 0:
            sw_positive += 1
        d_str = f"{d:+,.0f}"
        print(f"  {name:<14} {base_inc:>10,.0f} {best_inc:>10,.0f} {d_str:>11} {ok:>6}")

    print()
    print("=" * 92)
    print("STAGNATION EXIT PASS/FAIL")
    print("=" * 92)
    pass_income = delta_best > 100
    pass_subwins = sw_positive >= 3
    pass_dd = dd_delta <= 0.01
    verdict = "PASS" if (pass_income and pass_subwins and pass_dd) else "FAIL"
    print(f"  Best:               {best_label}")
    print(f"  Delta $/yr @$100K:  {delta_best:+,.0f}  (need > +$100)  {'PASS' if pass_income else 'FAIL'}")
    print(f"  Delta $/yr @$200K:  {delta_best*2:+,.0f}")
    print(f"  Sub-wins:           {sw_positive}/4         (need >= 3)    {'PASS' if pass_subwins else 'FAIL'}")
    print(f"  MaxDD delta:        {dd_delta:+.2%}      (need <= +1pp) {'PASS' if pass_dd else 'FAIL'}")
    print(f"  Stagnation exits:   {best['stag_exits']} of {best['n_trades']} trades")
    print()
    print(f"  VERDICT: {verdict}")
    print("=" * 92)

    print()
    print("Year-by-year:")
    print(f"  {'Year':<6} {'Baseline':>10} {'Best':>10} {'Delta':>11}")
    print("  " + "-" * 40)
    all_years = sorted(set(baseline["yearly_ret"].index) | set(best["yearly_ret"].index))
    for yr in all_years:
        b = baseline["yearly_ret"].get(yr, 0.0)
        x = best["yearly_ret"].get(yr, 0.0)
        delta_yr = f"{x-b:+.2%}"
        print(f"  {yr:<6} {b:>10.2%} {x:>10.2%} {delta_yr:>11}")


if __name__ == "__main__":
    main()
