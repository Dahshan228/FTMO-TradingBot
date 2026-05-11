"""BTC ATR-stop multiplier sweep on current 3/50 + B6 + main BE stack.

Production: atr_stop_mult=2.0. Test 1.5, 1.75, 2.0, 2.25, 2.5, 3.0, 4.0.

Tight stops = faster losses, less swap exposure on losers, but more whipsaws.
Loose stops = more drawdown tolerance, fewer whipsaws, but bigger losses on
hard reversals. Goal: find the multiplier that maximizes Sharpe-adjusted
income on the current MA configuration.

Run: python -m scripts.test_btc_atr_stop_sweep
"""
from __future__ import annotations
import logging
import numpy as np
import pandas as pd
import yfinance as yf

logging.basicConfig(level=logging.WARNING, format="%(asctime)s %(levelname)s %(message)s")

FAST_MA = 3
SLOW_MA = 50
ATR_WINDOW = 14
POSITION_SIZE_PCT = 0.15
INITIAL_EQUITY = 100_000.0
LIVE_DEGRADATION = 0.60
TRADER_SPLIT = 0.80
COST_ONE_WAY = (10.0 / 2 + 5.0) / 1e4
SWAP_PCT_PER_DAY = 0.00072
B6_TRIGGER_ATR = 1.0
B6_ADDON_FRAC = 0.5

SUB_WINDOWS = [
    ("2014-2018", 2014, 2018),
    ("2018-2022", 2018, 2022),
    ("2022-2026", 2022, 2026),
]


def fetch_btc():
    df = yf.Ticker("BTC-USD").history(start="2010-01-01", end="2026-05-11", interval="1d", auto_adjust=False)
    df = df.reset_index()
    df.columns = [str(c).lower() for c in df.columns]
    if "date" in df.columns:
        df = df.rename(columns={"date": "timestamp"})
    df["timestamp"] = pd.to_datetime(df["timestamp"]).dt.tz_localize(None)
    return df[["timestamp", "open", "high", "low", "close"]].dropna().reset_index(drop=True)


def _atr_pct(close, high, low, window=ATR_WINDOW):
    prev_close = close.shift(1)
    tr = pd.concat([high - low, (high - prev_close).abs(), (low - prev_close).abs()], axis=1).max(axis=1)
    return tr.rolling(window=window, min_periods=window).mean() / close


def _atr_price(close, high, low, window=ATR_WINDOW):
    prev_close = close.shift(1)
    tr = pd.concat([high - low, (high - prev_close).abs(), (low - prev_close).abs()], axis=1).max(axis=1)
    return tr.rolling(window=window, min_periods=window).mean()


def _gc(close, fast, slow):
    f = close.rolling(fast).mean()
    s = close.rolling(slow).mean()
    sig = (f > s).astype(float)
    sig.iloc[: slow - 1] = np.nan
    return sig


def _backtest(bars, atr_mult):
    df = bars.copy().reset_index(drop=True)
    close = df["close"].values
    low = df["low"].values
    n = len(df)
    atr_pct_s = _atr_pct(df["close"], df["high"], df["low"])
    atr_price_s = _atr_price(df["close"], df["high"], df["low"])
    sig = _gc(df["close"], FAST_MA, SLOW_MA).values
    daily_net = np.zeros(n)
    in_pos = False
    entry_bar = -1
    entry_price = 0.0
    entry_atr_pct_v = 0.0
    entry_atr_price_v = 0.0
    main_stop = 0.0
    main_be_fired = False
    b6_fired = False
    b6_entry = 0.0
    start_i = max(SLOW_MA, ATR_WINDOW + 1)
    for i in range(start_i, n):
        prev_close = close[i - 1]
        cur_close = close[i]
        cur_sig = sig[i] if not np.isnan(sig[i]) else 0.0
        cur_atr_pct = float(atr_pct_s.iloc[i]) if not np.isnan(atr_pct_s.iloc[i]) else 0.0
        cur_atr_price = float(atr_price_s.iloc[i]) if not np.isnan(atr_price_s.iloc[i]) else 0.0
        if not in_pos:
            if cur_sig == 1.0 and cur_atr_pct > 0:
                in_pos = True
                entry_bar = i
                entry_price = cur_close
                entry_atr_pct_v = cur_atr_pct
                entry_atr_price_v = cur_atr_price
                main_stop = entry_price * (1.0 - atr_mult * entry_atr_pct_v)
                main_be_fired = False
                b6_fired = False
                b6_entry = 0.0
                daily_net[i] -= COST_ONE_WAY * POSITION_SIZE_PCT
            continue
        exit_reason = None
        fill_price = cur_close
        marg_ret = (cur_close - prev_close) / prev_close
        if low[i] < main_stop:
            exit_reason = "main_stop"
            fill_price = main_stop
            marg_ret = (main_stop - prev_close) / prev_close
        elif cur_sig == 0.0:
            exit_reason = "death_cross"
        daily_net[i] += marg_ret * POSITION_SIZE_PCT - SWAP_PCT_PER_DAY * POSITION_SIZE_PCT
        addon_size = POSITION_SIZE_PCT * B6_ADDON_FRAC
        if b6_fired:
            if exit_reason is not None:
                addon_pnl = max((fill_price - b6_entry) / b6_entry, 0.0) * addon_size
                daily_net[i] += addon_pnl - SWAP_PCT_PER_DAY * addon_size - COST_ONE_WAY * addon_size
            else:
                daily_net[i] += marg_ret * addon_size - SWAP_PCT_PER_DAY * addon_size
        if exit_reason is not None:
            daily_net[i] -= COST_ONE_WAY * POSITION_SIZE_PCT
            in_pos = False
            entry_bar = -1
            entry_price = 0.0
            main_be_fired = False
            b6_fired = False
            b6_entry = 0.0
        else:
            if not b6_fired and entry_atr_price_v > 0:
                unr = (cur_close - entry_price) / entry_atr_price_v
                if unr >= B6_TRIGGER_ATR:
                    b6_fired = True
                    b6_entry = cur_close
                    daily_net[i] -= COST_ONE_WAY * addon_size
            if not main_be_fired and entry_atr_price_v > 0:
                unr = (cur_close - entry_price) / entry_atr_price_v
                if unr >= 1.0 and main_stop < entry_price:
                    main_stop = entry_price
                    main_be_fired = True

    ts = pd.DatetimeIndex(df["timestamp"])
    daily_net_s = pd.Series(daily_net)
    eq = (1.0 + daily_net_s).cumprod().values
    n_years = n / 365.25
    cagr = float(eq[-1]) ** (1.0 / max(n_years, 1e-9)) - 1.0
    sharpe = (daily_net.mean() / daily_net.std() * np.sqrt(365.25) if daily_net.std() > 0 else 0.0)
    peak = np.maximum.accumulate(eq)
    max_dd = float(((peak - eq) / peak).max())
    live = cagr * INITIAL_EQUITY * LIVE_DEGRADATION * TRADER_SPLIT
    return {"cagr": cagr, "sharpe": sharpe, "max_dd": max_dd, "live": live, "yearly": daily_net_s.groupby(ts.year).apply(lambda r: float((1.0 + r).prod() - 1.0))}


def _sw_live(yearly, s, e):
    sub = yearly[(yearly.index >= s) & (yearly.index < e)]
    if len(sub) == 0:
        return 0.0
    cagr = float((1.0 + sub).prod()) ** (1.0 / max(e - s, 1)) - 1.0
    return cagr * INITIAL_EQUITY * LIVE_DEGRADATION * TRADER_SPLIT


def main():
    print("=" * 92)
    print("BTC ATR-STOP MULTIPLIER SWEEP (3/50 + B6 + main BE)")
    print("=" * 92)
    bars = fetch_btc()
    multipliers = [1.5, 1.75, 2.0, 2.25, 2.5, 3.0, 4.0]
    print(f"  {'ATR mult':>10} {'live$/yr':>10} {'delta':>8} {'Sharpe':>7} {'MaxDD':>6}")
    print("  " + "-" * 55)
    prod = _backtest(bars, 2.0)
    results = {}
    for m in multipliers:
        r = _backtest(bars, m)
        d = r["live"] - prod["live"]
        marker = " <-- PROD" if m == 2.0 else ""
        print(f"  {m:>10.2f} {r['live']:>10,.0f} {d:>+8,.0f} {r['sharpe']:>7.3f} {r['max_dd']:>6.1%}{marker}")
        results[m] = r
    best = max(results.items(), key=lambda x: x[1]["live"])
    print(f"\n  Best by income: ATR={best[0]} -> live ${best[1]['live']:,.0f}/yr ({best[1]['live']-prod['live']:+,.0f})")
    print("\n  Sub-window stability (best vs prod):")
    print(f"  {'Window':<14} {'PROD':>10} {'Best':>10} {'Delta':>11}")
    print("  " + "-" * 50)
    for name, s, e in SUB_WINDOWS:
        p = _sw_live(prod["yearly"], s, e)
        b = _sw_live(best[1]["yearly"], s, e)
        print(f"  {name:<14} {p:>10,.0f} {b:>10,.0f} {b-p:>+11,.0f}")


if __name__ == "__main__":
    main()
