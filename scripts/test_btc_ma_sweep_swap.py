"""BTC MA-window sweep optimized for swap cost.

Hypothesis: faster MA combos exit positions earlier (shorter average hold)
→ less cumulative swap drag per trade. But too-fast combos whipsaw more,
costing alpha. Sweet spot exists somewhere.

Sweeps fast/slow MA pairs covering:
  - Current production: 5/75
  - Faster: 3/40, 5/50, 5/60
  - Slower: 7/75, 10/75, 5/100
Each compared against the current production stack (B6 + main BE).

Cost stack:
  - Round-trip 20 bps total
  - Swap -0.072%/day
  - B6 addon enabled
  - Main BE @ +1 ATR enabled

Run: python -m scripts.test_btc_ma_sweep_swap
"""
from __future__ import annotations

import logging
from typing import Optional

import numpy as np
import pandas as pd
import yfinance as yf

logging.basicConfig(level=logging.WARNING, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)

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

B6_TRIGGER_ATR = 1.0
B6_ADDON_FRAC = 0.5

DATA_START = "2010-01-01"
DATA_END = "2026-05-11"

SUB_WINDOWS = [
    ("2010-2014", 2010, 2014),
    ("2014-2018", 2014, 2018),
    ("2018-2022", 2018, 2022),
    ("2022-2026", 2022, 2026),
]

# (fast, slow, label)
MA_CONFIGS = [
    # Original candidates
    (3, 40, "3/40 (fast)"),
    (3, 50, "3/50"),
    (5, 40, "5/40"),
    (5, 50, "5/50"),
    (5, 60, "5/60"),
    (5, 75, "5/75 PRODUCTION"),
    (5, 100, "5/100"),
    (7, 65, "7/65"),
    (7, 75, "7/75"),
    (10, 75, "10/75 (slow)"),
    # Neighborhood of 3/50 — parameter stability check
    (3, 45, "3/45 nbhd"),
    (3, 55, "3/55 nbhd"),
    (3, 60, "3/60 nbhd"),
    (4, 50, "4/50 nbhd"),
    (2, 50, "2/50 nbhd"),
    # Neighborhood of 5/100 — for completeness
    (5, 90, "5/90 nbhd"),
    (5, 110, "5/110 nbhd"),
    (4, 100, "4/100 nbhd"),
    (6, 100, "6/100 nbhd"),
]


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


def _backtest(bars: pd.DataFrame, fast: int, slow: int) -> dict:
    df = bars.copy().reset_index(drop=True)
    close = df["close"].values
    low   = df["low"].values
    n = len(df)

    atr_pct_s = _atr_pct(df["close"], df["high"], df["low"])
    atr_price_s = _atr_price(df["close"], df["high"], df["low"])
    sig = _golden_cross(df["close"], fast, slow).values

    daily_net = np.zeros(n)

    in_position = False
    entry_bar = -1
    entry_price = 0.0
    entry_atr_pct_v = 0.0
    entry_atr_price_v = 0.0
    main_stop_price = 0.0
    main_be_fired = False
    b6_fired = False
    b6_entry_price = 0.0
    trades = []
    total_days_in_market = 0

    start_i = max(slow, ATR_WINDOW + 1)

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
                main_be_fired = False
                b6_fired = False
                b6_entry_price = 0.0
                daily_net[i] -= COST_ONE_WAY * POSITION_SIZE_PCT
            continue

        total_days_in_market += 1

        exit_reason = None
        fill_price = cur_close
        marginal_ret = (cur_close - prev_close) / prev_close

        if low[i] < main_stop_price:
            exit_reason = "main_stop"
            fill_price = main_stop_price
            marginal_ret = (main_stop_price - prev_close) / prev_close
        elif cur_sig == 0.0:
            exit_reason = "death_cross"

        daily_net[i] += (
            marginal_ret * POSITION_SIZE_PCT
            - SWAP_PCT_PER_DAY * POSITION_SIZE_PCT
        )

        addon_size = POSITION_SIZE_PCT * B6_ADDON_FRAC
        if b6_fired:
            if exit_reason is not None:
                addon_fill = fill_price
                addon_raw_pnl = (addon_fill - b6_entry_price) / b6_entry_price
                addon_gross = max(addon_raw_pnl, 0.0) * addon_size
                daily_net[i] += addon_gross - SWAP_PCT_PER_DAY * addon_size
                daily_net[i] -= COST_ONE_WAY * addon_size
            else:
                daily_net[i] += (
                    marginal_ret * addon_size - SWAP_PCT_PER_DAY * addon_size
                )

        if exit_reason is not None:
            daily_net[i] -= COST_ONE_WAY * POSITION_SIZE_PCT
            trades.append({
                "entry_bar": entry_bar, "exit_bar": i,
                "entry_price": entry_price, "exit_price": fill_price,
                "pnl_pct": (fill_price - entry_price) / entry_price,
                "reason": exit_reason,
                "days_held": i - entry_bar,
            })
            in_position = False
            entry_bar = -1
            entry_price = 0.0
            main_be_fired = False
            b6_fired = False
            b6_entry_price = 0.0
        else:
            if not b6_fired and entry_atr_price_v > 0:
                unrealized_atr = (cur_close - entry_price) / entry_atr_price_v
                if unrealized_atr >= B6_TRIGGER_ATR:
                    b6_fired = True
                    b6_entry_price = cur_close
                    daily_net[i] -= COST_ONE_WAY * addon_size
            if not main_be_fired and entry_atr_price_v > 0:
                unrealized_atr = (cur_close - entry_price) / entry_atr_price_v
                if unrealized_atr >= B6_TRIGGER_ATR and main_stop_price < entry_price:
                    main_stop_price = entry_price
                    main_be_fired = True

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

    avg_days_held = (
        sum(t["days_held"] for t in trades) / len(trades) if trades else 0
    )
    # Estimated total swap cost on the main position only
    est_swap_drag = total_days_in_market * SWAP_PCT_PER_DAY * POSITION_SIZE_PCT * INITIAL_EQUITY / n_years

    return {
        "cagr": cagr, "sharpe": sharpe, "max_dd": max_dd,
        "live_income": live_income, "n_trades": len(trades),
        "avg_days_held": avg_days_held, "total_days_in_market": total_days_in_market,
        "est_swap_drag_per_yr": est_swap_drag, "yearly_ret": yearly_ret,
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
    print("BTC MA WINDOW SWEEP — SWAP-COST OPTIMIZATION")
    print("=" * 92)
    print(f"  Stack: B6 enabled, main BE @ +1 ATR enabled, swap -0.072%/day")
    print(f"  Goal: find a faster MA that reduces avg days held, capping swap drag")
    print()

    bars = fetch_btc()
    print(f"  Loaded {len(bars)} bars\n")

    # PROD = 5/75 is our reference
    prod = _backtest(bars, 5, 75)
    print(f"  REFERENCE 5/75 PRODUCTION: live ${prod['live_income']:,.0f}/yr  "
          f"avg_days={prod['avg_days_held']:.0f}  total_days_in_market={prod['total_days_in_market']}\n")

    print(f"  {'Config':<22} {'live$/yr':>9} {'delta':>8} {'Sharpe':>7} {'MaxDD':>6} "
          f"{'avgDays':>8} {'inMkt%':>7}")
    print("  " + "-" * 78)

    results = {}
    total_days_in_data = len(bars)
    for fast, slow, label in MA_CONFIGS:
        r = _backtest(bars, fast, slow)
        delta = r["live_income"] - prod["live_income"]
        d_str = f"{delta:+,.0f}"
        in_mkt_pct = r["total_days_in_market"] / total_days_in_data * 100
        print(f"  {label:<22} {r['live_income']:>9,.0f} {d_str:>8} "
              f"{r['sharpe']:>7.3f} {r['max_dd']:>6.1%} {r['avg_days_held']:>8.0f} "
              f"{in_mkt_pct:>6.1f}%")
        results[label] = r

    best = max(results, key=lambda lb: results[lb]["live_income"])
    delta_best = results[best]["live_income"] - prod["live_income"]

    print()
    print(f"  Best: {best}  delta {delta_best:+,.0f}/yr @$100K  ({delta_best*2:+,.0f} @$200K)")
    print()

    # Show sub-windows for all candidates that beat production by > $500/yr.
    print("  Sub-window stability check (all configs > production by $500+):")
    prod_sw = {n: _sub_window_live_income(prod["yearly_ret"], s, e)
               for n, s, e in SUB_WINDOWS}
    print(f"  {'Config':<22} " + " ".join(f"{n[:10]:>10}" for n, _, _ in SUB_WINDOWS) + f" {'SwPos':>6}")
    print("  " + "-" * 80)
    for fast, slow, label in MA_CONFIGS:
        r = results[label]
        delta = r["live_income"] - prod["live_income"]
        if delta <= 500 and label != "5/75 PRODUCTION":
            continue
        row = f"  {label:<22}"
        sw_pos = 0
        for n, s, e in SUB_WINDOWS:
            b = prod_sw[n]
            bb = _sub_window_live_income(r["yearly_ret"], s, e)
            d = bb - b
            if d >= 0:
                sw_pos += 1
            row += f" {d:>+10,.0f}"
        row += f" {sw_pos}/4"
        print(row)


if __name__ == "__main__":
    main()
