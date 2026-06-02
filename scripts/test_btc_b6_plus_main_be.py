"""Combined B6 addon + main-position BE protection on BTC.

!!! KNOWN-BUGGY ADD-ON ACCOUNTING (flagged 2026-06-02) !!!
This script floors the add-on's realized P&L at zero (`max(raw, 0.0)`, ~line 191)
and never closes the add-on at its own stop independently -- so it OVERSTATES the
B6 add-on edge ~4x. The MAIN-BE finding (config C, add-on off) is unaffected and
still valid. For correct add-on numbers use `scripts/audit_b6_addon_pnl.py`.
Kept as the audit record of what drove the (since-corrected) 2026-05-11 decision.

Production today: B6 addon fires at +1 ATR with break-even SL on the addon.
The MAIN keeps its static -2 ATR stop, so a retrace to entry costs the main's
unrealized profit + the cost of riding the rest of the way down.

PROPOSAL: At the same trigger (+1 ATR), also move the MAIN's stop to break-even.
The addon's BE stop already handles the addon. The new main BE handles the main.
Net effect on the user's "+$400 round-trip" scenario:
  - Today: addon at BE on retrace, main rides -2 ATR static → net loss
  - Proposed: addon at BE on retrace, main also at BE → both legs flat

This test compares 4 configurations on identical data + cost model:
  (A) baseline      — no B6, no main BE (the legacy bot)
  (B) B6 only       — production today
  (C) main BE only  — K1=1.0 BE on main, no B6
  (D) B6 + main BE  — both layers active (proposal)

The cross check tells us whether the two protections compose, conflict, or
have a residual interaction worth knowing about.

Run: python -m scripts.test_btc_b6_plus_main_be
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

# B6 production params
B6_TRIGGER_ATR = 1.0     # add at +1 ATR
B6_ADDON_FRAC = 0.5      # add 50% of main size

# Main BE trigger (matches B6 by default)
MAIN_BE_TRIGGER_ATR = 1.0


def fetch_btc() -> pd.DataFrame:
    df = yf.Ticker("BTC-USD").history(
        start=DATA_START, end=DATA_END, interval="1d", auto_adjust=False,
    )
    df = df.reset_index()
    df.columns = [str(c).lower() for c in df.columns]
    if "date" in df.columns:
        df = df.rename(columns={"date": "timestamp"})
    df["timestamp"] = pd.to_datetime(df["timestamp"]).dt.tz_localize(None)
    return df[["timestamp", "open", "high", "low", "close"]].dropna().reset_index(drop=True)


def _atr_pct(close, high, low, window=ATR_WINDOW):
    prev_close = close.shift(1)
    tr = pd.concat([high - low, (high - prev_close).abs(),
                    (low - prev_close).abs()], axis=1).max(axis=1)
    return tr.rolling(window=window, min_periods=window).mean() / close


def _atr_price(close, high, low, window=ATR_WINDOW):
    prev_close = close.shift(1)
    tr = pd.concat([high - low, (high - prev_close).abs(),
                    (low - prev_close).abs()], axis=1).max(axis=1)
    return tr.rolling(window=window, min_periods=window).mean()


def _golden_cross(close, fast, slow):
    f = close.rolling(fast).mean()
    s = close.rolling(slow).mean()
    sig = (f > s).astype(float)
    sig.iloc[: slow - 1] = np.nan
    return sig


def _backtest(
    bars: pd.DataFrame,
    enable_b6: bool = False,
    enable_main_be: bool = False,
    main_be_trigger: float = MAIN_BE_TRIGGER_ATR,
) -> dict:
    """Single-pass backtest with optional B6 addon and main BE protection."""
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
    main_stop_price = 0.0         # current effective stop on MAIN

    # B6 addon state
    b6_fired = False
    b6_entry_price = 0.0          # = BE stop for addon

    trades = []
    main_be_fires = 0
    b6_addon_closes_be = 0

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
                main_stop_price = entry_price * (1.0 - ATR_STOP_MULT * entry_atr_pct_v)
                b6_fired = False
                b6_entry_price = 0.0
                daily_net[i] -= COST_ONE_WAY * POSITION_SIZE_PCT
            continue

        # --- Determine MAIN exit ---
        exit_reason = None
        fill_price = cur_close
        marginal_ret = (cur_close - prev_close) / prev_close

        if low[i] < main_stop_price:
            # Could be static stop OR moved-up BE stop
            if enable_main_be and main_stop_price >= entry_price:
                exit_reason = "main_be"
                main_be_fires += 1
            else:
                exit_reason = "atr_stop"
            fill_price = main_stop_price
            marginal_ret = (main_stop_price - prev_close) / prev_close
        elif cur_sig == 0.0:
            exit_reason = "death_cross"

        # --- Main bar P&L ---
        daily_net[i] += (
            marginal_ret * POSITION_SIZE_PCT
            - SWAP_PCT_PER_DAY * POSITION_SIZE_PCT
        )

        # --- B6 addon layer ---
        # Bar P&L on the addon (if active), then optional close.
        addon_size = POSITION_SIZE_PCT * B6_ADDON_FRAC
        addon_daily_net = 0.0
        if enable_b6 and b6_fired:
            if exit_reason is not None:
                # Main exits → addon cascades. Cap addon loss at BE per spec.
                addon_fill = fill_price
                addon_raw_pnl = (addon_fill - b6_entry_price) / b6_entry_price
                # Break-even stop: max(raw, 0)
                addon_gross = max(addon_raw_pnl, 0.0) * addon_size
                if addon_gross == 0.0 and addon_raw_pnl < 0.0:
                    b6_addon_closes_be += 1
                addon_daily_net += addon_gross - SWAP_PCT_PER_DAY * addon_size
                addon_daily_net -= COST_ONE_WAY * addon_size
            else:
                # Hold addon — daily MTM + swap
                addon_daily_net += (
                    marginal_ret * addon_size
                    - SWAP_PCT_PER_DAY * addon_size
                )

        daily_net[i] += addon_daily_net

        if exit_reason is not None:
            daily_net[i] -= COST_ONE_WAY * POSITION_SIZE_PCT
            trades.append({
                "entry_bar": entry_bar, "exit_bar": i,
                "entry_price": entry_price, "exit_price": fill_price,
                "pnl_pct": (fill_price - entry_price) / entry_price,
                "reason": exit_reason,
            })
            in_position = False
            entry_bar = -1
            entry_price = 0.0
            b6_fired = False
            b6_entry_price = 0.0
        else:
            # --- Check B6 fire (must use entry ATR like prod) ---
            if enable_b6 and not b6_fired and entry_atr_price_v > 0:
                unrealized_atr = (cur_close - entry_price) / entry_atr_price_v
                if unrealized_atr >= B6_TRIGGER_ATR:
                    b6_fired = True
                    b6_entry_price = cur_close
                    daily_net[i] -= COST_ONE_WAY * addon_size

            # --- Check main BE fire (independent of B6) ---
            if enable_main_be and entry_atr_price_v > 0:
                unrealized_atr = (cur_close - entry_price) / entry_atr_price_v
                if unrealized_atr >= main_be_trigger and main_stop_price < entry_price:
                    main_stop_price = entry_price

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

    return {
        "cagr": cagr, "sharpe": sharpe, "max_dd": max_dd,
        "live_income": live_income, "n_trades": len(trades),
        "main_be_fires": main_be_fires,
        "yearly_ret": yearly_ret,
    }


def _sub_window_live_income(yearly_ret, start_yr, end_yr):
    sub = yearly_ret[(yearly_ret.index >= start_yr) & (yearly_ret.index < end_yr)]
    if len(sub) == 0:
        return 0.0
    n_years = end_yr - start_yr
    cagr = float((1.0 + sub).prod()) ** (1.0 / max(n_years, 1)) - 1.0
    return cagr * INITIAL_EQUITY * LIVE_DEGRADATION * TRADER_SPLIT


def main():
    print("=" * 92)
    print("B6 ADDON + MAIN BE — INTERACTION TEST")
    print("=" * 92)
    bars = fetch_btc()
    print(f"  Loaded {len(bars)} bars\n")

    # Base configurations
    configs = [
        ("A) baseline (no B6, no main BE)", False, False, 1.0),
        ("B) B6 only (production today)",   True,  False, 1.0),
        ("C) main BE only (no B6)",         False, True,  1.0),
        ("D) B6 + main BE @ K1=1.0",        True,  True,  1.0),
        # Sweep main BE trigger threshold (all with B6 enabled)
        ("E) B6 + main BE @ K1=0.5",        True,  True,  0.5),
        ("F) B6 + main BE @ K1=1.5",        True,  True,  1.5),
        ("G) B6 + main BE @ K1=2.0",        True,  True,  2.0),
        ("H) B6 + main BE @ K1=3.0",        True,  True,  3.0),
    ]

    results = {}
    print(f"  {'Config':<36} {'live$/yr':>9} {'delta':>8} {'Sharpe':>7} "
          f"{'MaxDD':>6} {'mainBE':>7}")
    print("  " + "-" * 82)
    base_income = None
    for label, b6, be, trig in configs:
        r = _backtest(bars, enable_b6=b6, enable_main_be=be, main_be_trigger=trig)
        if base_income is None:
            base_income = r["live_income"]
        delta = r["live_income"] - base_income
        d_str = f"{delta:+,.0f}"
        print(f"  {label:<36} {r['live_income']:>9,.0f} {d_str:>8} "
              f"{r['sharpe']:>7.3f} {r['max_dd']:>6.1%} {r['main_be_fires']:>7}")
        results[label] = r

    print()
    a = results["A) baseline (no B6, no main BE)"]
    b = results["B) B6 only (production today)"]
    c = results["C) main BE only (no B6)"]
    d = results["D) B6 + main BE @ K1=1.0"]

    print("  Decomposition vs production (B):")
    print(f"    Marginal B6 lift (B - A):       ${b['live_income']-a['live_income']:+,.0f}/yr")
    print(f"    Marginal mainBE lift (C - A):   ${c['live_income']-a['live_income']:+,.0f}/yr")
    print(f"    Combined lift (D - A):          ${d['live_income']-a['live_income']:+,.0f}/yr")
    print(f"    Additive prediction (B-A)+(C-A): ${(b['live_income']-a['live_income'])+(c['live_income']-a['live_income']):+,.0f}/yr")
    print(f"    Interaction residual:           ${d['live_income']-a['live_income']-(b['live_income']-a['live_income'])-(c['live_income']-a['live_income']):+,.0f}/yr")
    print()
    print(f"    PROPOSAL lift over today (D - B): ${d['live_income']-b['live_income']:+,.0f}/yr @$100K  "
          f"({2*(d['live_income']-b['live_income']):+,.0f} @$200K)")
    print(f"    Sharpe today (B) vs proposal (D): {b['sharpe']:.3f} -> {d['sharpe']:.3f}  "
          f"({d['sharpe']-b['sharpe']:+.3f})")
    print(f"    MaxDD today (B) vs proposal (D):  {b['max_dd']:.2%} -> {d['max_dd']:.2%}  "
          f"({(d['max_dd']-b['max_dd'])*100:+.2f}pp)")

    print()
    print("  Sub-window: B (today) vs D (proposal):")
    print(f"  {'Window':<14} {'B today':>10} {'D propose':>11} {'Delta':>11}")
    print("  " + "-" * 50)
    for name, s, e in SUB_WINDOWS:
        bb = _sub_window_live_income(b["yearly_ret"], s, e)
        dd = _sub_window_live_income(d["yearly_ret"], s, e)
        delta = dd - bb
        d_str = f"{delta:+,.0f}"
        print(f"  {name:<14} {bb:>10,.0f} {dd:>11,.0f} {d_str:>11}")

    print()
    print("  Year-by-year: B vs D")
    print(f"  {'Year':<6} {'B today':>10} {'D propose':>11} {'Delta':>11}")
    print("  " + "-" * 42)
    all_years = sorted(set(b["yearly_ret"].index) | set(d["yearly_ret"].index))
    for yr in all_years:
        by = b["yearly_ret"].get(yr, 0.0)
        dy = d["yearly_ret"].get(yr, 0.0)
        delta_yr = f"{dy-by:+.2%}"
        print(f"  {yr:<6} {by:>10.2%} {dy:>11.2%} {delta_yr:>11}")


if __name__ == "__main__":
    main()
