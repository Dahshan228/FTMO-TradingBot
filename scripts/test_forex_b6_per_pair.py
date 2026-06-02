"""Forex B6 parameters per-pair sweep.

!!! KNOWN-BUGGY ADD-ON ACCOUNTING (flagged 2026-06-02) !!!
This sweep floors the add-on's realized P&L at zero (`max(... , 0.0)`, ~line 115),
so its "all 3 pairs improve at addon=0.75" conclusion is a backtest artifact.
Correct accounting (`scripts/audit_b6_addon_pnl.py`) shows the forex add-ons add
~$0/yr AND lower Sharpe on every pair. Do NOT trust this script's output.
Kept as the audit record of the (since-corrected) 2026-05-11 decision.

Production: uniform B6 trigger=1.0 ATR, addon_fraction=0.5 for all 3 pairs.

GBPJPY, USDJPY, CHFJPY have different volatility / trend characteristics —
maybe each wants different B6 params.

Sweep per-pair: trigger ∈ {0.75, 1.0, 1.25, 1.5} × addon ∈ {0.25, 0.5, 0.75}.

Run: python -m scripts.test_forex_b6_per_pair
"""
from __future__ import annotations
import numpy as np
import pandas as pd
import yfinance as yf

ATR_WINDOW = 14
INITIAL_EQUITY = 100_000.0
LIVE_DEGRADATION = 0.60
TRADER_SPLIT = 0.80
COST_ONE_WAY = (2.0 / 2 + 0.5) / 1e4
WEDNESDAY_MULTIPLIER = 1.4

PAIRS = [
    {"sym": "GBPJPY=X", "name": "GBPJPY", "fast": 5, "slow": 20, "atr_mult": 2.0, "size": 0.10, "swap_daily": +0.00005},
    {"sym": "USDJPY=X", "name": "USDJPY", "fast": 5, "slow": 20, "atr_mult": 2.0, "size": 0.10, "swap_daily": +0.00005},
    {"sym": "CHFJPY=X", "name": "CHFJPY", "fast": 10, "slow": 30, "atr_mult": 3.0, "size": 0.10, "swap_daily": +0.00003},
]


def fetch(sym):
    df = yf.Ticker(sym).history(start="2010-01-01", end="2026-05-11", interval="1d", auto_adjust=False)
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


def _backtest_pair(bars, pair, b6_trigger, b6_addon):
    df = bars.copy().reset_index(drop=True)
    close = df["close"].values
    low = df["low"].values
    n = len(df)
    fast = pair["fast"]
    slow = pair["slow"]
    atr_mult = pair["atr_mult"]
    size = pair["size"]
    swap_per_day = pair["swap_daily"] * WEDNESDAY_MULTIPLIER
    atr_pct_s = _atr_pct(df["close"], df["high"], df["low"])
    atr_price_s = _atr_price(df["close"], df["high"], df["low"])
    sig = _gc(df["close"], fast, slow).values
    daily_net = np.zeros(n)
    in_pos = False
    entry_bar = -1
    entry_price = 0.0
    entry_atr_pct_v = 0.0
    entry_atr_price_v = 0.0
    main_stop = 0.0
    b6_fired = False
    b6_entry = 0.0
    start_i = max(slow, ATR_WINDOW + 1)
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
                b6_fired = False
                b6_entry = 0.0
                daily_net[i] -= COST_ONE_WAY * size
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
        daily_net[i] += marg_ret * size + swap_per_day * size
        addon_size = size * b6_addon
        if b6_fired:
            if exit_reason is not None:
                addon_pnl = max((fill_price - b6_entry) / b6_entry, 0.0) * addon_size
                daily_net[i] += addon_pnl + swap_per_day * addon_size - COST_ONE_WAY * addon_size
            else:
                daily_net[i] += marg_ret * addon_size + swap_per_day * addon_size
        if exit_reason is not None:
            daily_net[i] -= COST_ONE_WAY * size
            in_pos = False
            b6_fired = False
        else:
            if not b6_fired and entry_atr_price_v > 0:
                unr = (cur_close - entry_price) / entry_atr_price_v
                if unr >= b6_trigger:
                    b6_fired = True
                    b6_entry = cur_close
                    daily_net[i] -= COST_ONE_WAY * addon_size

    n_years = n / 252
    daily_net_s = pd.Series(daily_net)
    eq = (1.0 + daily_net_s).cumprod().values
    cagr = float(eq[-1]) ** (1.0 / max(n_years, 1e-9)) - 1.0
    sharpe = (daily_net.mean() / daily_net.std() * np.sqrt(252) if daily_net.std() > 0 else 0.0)
    peak = np.maximum.accumulate(eq)
    max_dd = float(((peak - eq) / peak).max())
    return {"live": cagr * INITIAL_EQUITY * LIVE_DEGRADATION * TRADER_SPLIT,
            "sharpe": sharpe, "max_dd": max_dd}


def main():
    print("=" * 92)
    print("FOREX B6 PARAMETERS PER-PAIR SWEEP")
    print("=" * 92)
    triggers = [0.5, 0.75, 1.0, 1.25, 1.5]
    addons = [0.25, 0.50, 0.75, 1.0]
    for p in PAIRS:
        bars = fetch(p["sym"])
        print(f"\n  {p['name']} (production: trigger=1.0, addon=0.5)")
        prod = _backtest_pair(bars, p, 1.0, 0.5)
        print(f"    PROD: live ${prod['live']:,.0f}/yr  Sharpe {prod['sharpe']:.3f}  MaxDD {prod['max_dd']:.2%}\n")
        print(f"    {'trigger':>8} {'addon':>6} {'live$/yr':>10} {'delta':>8} {'Sharpe':>7}")
        print("    " + "-" * 50)
        best = (1.0, 0.5, prod, 0)
        for t in triggers:
            for a in addons:
                r = _backtest_pair(bars, p, t, a)
                d = r["live"] - prod["live"]
                marker = " <-- PROD" if (t, a) == (1.0, 0.5) else ""
                print(f"    {t:>8.2f} {a:>6.2f} {r['live']:>10,.0f} {d:>+8,.0f} "
                      f"{r['sharpe']:>7.3f}{marker}")
                if d > best[3]:
                    best = (t, a, r, d)
            print()
        if best[3] > 30:
            print(f"    BEST for {p['name']}: trigger={best[0]} addon={best[1]}  "
                  f"delta {best[3]:+,.0f}/yr (Sharpe {best[2]['sharpe']:.3f})")
        else:
            print(f"    No variant beats production by > $30/yr.")


if __name__ == "__main__":
    main()
