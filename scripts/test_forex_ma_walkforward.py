"""Forex MA-window walk-forward validation (3 pairs).

Parallel to the BTC MA finding (3/50 just shipped). For each forex pair,
sweep MA combos in-sample (2010-2018), test out-of-sample (2018-2026),
verify per-window stability.

Production today:
  GBPJPY: 5/20/2x  (size 0.10)
  USDJPY: 5/20/2x  (size 0.10)
  CHFJPY: 10/30/3x (size 0.10)

For each pair, sweep:
  fast: 3, 5, 7, 10
  slow: 15, 20, 25, 30, 50, 75
  atr_mult held at production value to isolate MA effect

Pass criteria (per-pair, applied to OOS):
  OOS delta > +$30/yr @$100K  (forex is smaller scale than BTC)
  OOS Sharpe >= production Sharpe
  Per-window wins >= 3/4

Engine: same as BTC (B6 addon enabled, main BE NOT enabled — main BE was
tested separately and rejected on forex combined sleeve).

Run: python -m scripts.test_forex_ma_walkforward
"""
from __future__ import annotations

import logging
from typing import Optional

import numpy as np
import pandas as pd
import yfinance as yf

logging.basicConfig(level=logging.WARNING, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)

ATR_WINDOW = 14
INITIAL_EQUITY = 100_000.0
LIVE_DEGRADATION = 0.60
TRADER_SPLIT = 0.80

COST_ROUND_TRIP_BPS = 2.0
SLIPPAGE_BPS_PER_SIDE = 0.5
COST_ONE_WAY = (COST_ROUND_TRIP_BPS / 2 + SLIPPAGE_BPS_PER_SIDE) / 1e4

WEDNESDAY_MULTIPLIER = 1.4

B6_TRIGGER_ATR = 1.0
B6_ADDON_FRAC = 0.5

DATA_START = "2010-01-01"
DATA_END = "2026-05-11"

# Production params per pair
PAIRS_PROD = {
    "GBPJPY=X": {
        "name": "GBPJPY", "fast": 5, "slow": 20, "atr_mult": 2.0,
        "size": 0.10, "swap_daily": +0.00005,
    },
    "USDJPY=X": {
        "name": "USDJPY", "fast": 5, "slow": 20, "atr_mult": 2.0,
        "size": 0.10, "swap_daily": +0.00005,
    },
    "CHFJPY=X": {
        "name": "CHFJPY", "fast": 10, "slow": 30, "atr_mult": 3.0,
        "size": 0.10, "swap_daily": +0.00003,
    },
}

# In-sample / out-of-sample split
IN_SAMPLE = ("2010-01-01", "2017-12-31")
OUT_OF_SAMPLE = ("2018-01-01", "2026-05-11")

# Non-overlapping regime windows
REGIME_WINDOWS = [
    ("2010-2013", "2010-01-01", "2013-12-31"),
    ("2014-2017", "2014-01-01", "2017-12-31"),
    ("2018-2021", "2018-01-01", "2021-12-31"),
    ("2022-2026", "2022-01-01", "2026-05-11"),
]

# Sweep grid — fast x slow combos
SWEEP_GRID = [
    # Fast/responsive
    (3, 15), (3, 20), (3, 25), (3, 30),
    # Medium-fast (incl. production for GBPJPY/USDJPY)
    (5, 15), (5, 20), (5, 25), (5, 30), (5, 40), (5, 50),
    # Medium (incl. production for CHFJPY)
    (7, 20), (7, 30), (7, 40),
    (10, 20), (10, 30), (10, 40), (10, 50), (10, 75),
    # Slower
    (15, 50), (15, 75),
    (20, 75), (20, 100),
]


def fetch(symbol: str) -> pd.DataFrame:
    df = yf.Ticker(symbol).history(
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


def _backtest_pair(
    bars: pd.DataFrame, pair_cfg: dict, fast: int, slow: int,
) -> Optional[dict]:
    df = bars.copy().reset_index(drop=True)
    close = df["close"].values
    low   = df["low"].values
    n = len(df)
    if n < slow + ATR_WINDOW + 10:
        return None

    atr_mult = pair_cfg["atr_mult"]
    size = pair_cfg["size"]
    swap_per_day = pair_cfg["swap_daily"] * WEDNESDAY_MULTIPLIER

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
    b6_fired = False
    b6_entry_price = 0.0
    trades = []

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
                main_stop_price = entry_price * (1.0 - atr_mult * entry_atr_pct_v)
                b6_fired = False
                b6_entry_price = 0.0
                daily_net[i] -= COST_ONE_WAY * size
            continue

        exit_reason = None
        fill_price = cur_close
        marginal_ret = (cur_close - prev_close) / prev_close

        if low[i] < main_stop_price:
            exit_reason = "main_stop"
            fill_price = main_stop_price
            marginal_ret = (main_stop_price - prev_close) / prev_close
        elif cur_sig == 0.0:
            exit_reason = "death_cross"

        daily_net[i] += marginal_ret * size + swap_per_day * size

        addon_size = size * B6_ADDON_FRAC
        if b6_fired:
            if exit_reason is not None:
                addon_raw_pnl = (fill_price - b6_entry_price) / b6_entry_price
                addon_gross = max(addon_raw_pnl, 0.0) * addon_size
                daily_net[i] += addon_gross + swap_per_day * addon_size
                daily_net[i] -= COST_ONE_WAY * addon_size
            else:
                daily_net[i] += marginal_ret * addon_size + swap_per_day * addon_size

        if exit_reason is not None:
            daily_net[i] -= COST_ONE_WAY * size
            trades.append({
                "entry_bar": entry_bar, "exit_bar": i,
                "pnl_pct": (fill_price - entry_price) / entry_price,
                "reason": exit_reason,
            })
            in_position = False
            entry_bar = -1
            entry_price = 0.0
            b6_fired = False
        else:
            if not b6_fired and entry_atr_price_v > 0:
                unrealized_atr = (cur_close - entry_price) / entry_atr_price_v
                if unrealized_atr >= B6_TRIGGER_ATR:
                    b6_fired = True
                    b6_entry_price = cur_close
                    daily_net[i] -= COST_ONE_WAY * addon_size

    daily_net_s = pd.Series(daily_net)
    eq = (1.0 + daily_net_s).cumprod().values
    n_years = n / 252
    cagr = float(eq[-1]) ** (1.0 / max(n_years, 1e-9)) - 1.0
    sharpe = (
        daily_net.mean() / daily_net.std() * np.sqrt(252)
        if daily_net.std() > 0 else 0.0
    )
    peak = np.maximum.accumulate(eq)
    max_dd = float(((peak - eq) / peak).max())
    live_income = cagr * INITIAL_EQUITY * LIVE_DEGRADATION * TRADER_SPLIT

    return {
        "cagr": cagr, "sharpe": sharpe, "max_dd": max_dd,
        "live_income": live_income, "n_trades": len(trades),
    }


def slice_bars(bars: pd.DataFrame, start: str, end: str) -> pd.DataFrame:
    mask = (bars["timestamp"] >= start) & (bars["timestamp"] <= end)
    return bars[mask].reset_index(drop=True)


def main():
    print("=" * 92)
    print("FOREX MA WALK-FORWARD VALIDATION (per-pair)")
    print("=" * 92)
    print(f"  In-sample:    {IN_SAMPLE[0]} to {IN_SAMPLE[1]}")
    print(f"  Out-of-sample:{OUT_OF_SAMPLE[0]} to {OUT_OF_SAMPLE[1]}")
    print(f"  Cost: {COST_ROUND_TRIP_BPS} bps RT  Engine: B6 addon enabled")
    print()

    pair_bars = {}
    for sym, cfg in PAIRS_PROD.items():
        print(f"Fetching {cfg['name']}...")
        pair_bars[sym] = fetch(sym)
        print(f"  {cfg['name']}: {len(pair_bars[sym])} bars")
    print()

    per_pair_results = {}

    for sym, cfg in PAIRS_PROD.items():
        name = cfg["name"]
        prod_fast, prod_slow = cfg["fast"], cfg["slow"]
        bars = pair_bars[sym]

        print("=" * 92)
        print(f"  {name} — production: {prod_fast}/{prod_slow} ATR {cfg['atr_mult']}x")
        print("=" * 92)

        # In-sample sweep
        is_bars = slice_bars(bars, *IN_SAMPLE)
        oos_bars = slice_bars(bars, *OUT_OF_SAMPLE)

        is_results = {}
        for fast, slow in SWEEP_GRID:
            r = _backtest_pair(is_bars, cfg, fast, slow)
            if r is not None:
                is_results[(fast, slow)] = r

        # Also test production
        prod_is = _backtest_pair(is_bars, cfg, prod_fast, prod_slow)
        if prod_is:
            is_results[(prod_fast, prod_slow)] = prod_is

        # Sort by IS income
        sorted_is = sorted(is_results.items(), key=lambda x: -x[1]["live_income"])
        top5_keys = [k for k, _ in sorted_is[:5]]

        # OOS test on top 5 + production
        candidate_set = set(top5_keys) | {(prod_fast, prod_slow)}
        # Also include the BTC-winner pattern translated to forex scale
        candidate_set.add((3, 15))
        candidate_set.add((3, 20))
        candidate_set.add((3, 25))

        oos_results = {}
        for fast, slow in sorted(candidate_set):
            r = _backtest_pair(oos_bars, cfg, fast, slow)
            if r is not None:
                oos_results[(fast, slow)] = r

        prod_oos = oos_results.get((prod_fast, prod_slow))

        print(f"  {'Config':<10} {'OOS $/yr':>10} {'D vs prod':>10} {'Sharpe':>8} {'MaxDD':>6}")
        print("  " + "-" * 55)
        sorted_oos = sorted(oos_results.items(), key=lambda x: -x[1]["live_income"])
        for (fast, slow), r in sorted_oos:
            delta = r["live_income"] - prod_oos["live_income"] if prod_oos else 0
            d_str = f"{delta:+,.0f}"
            marker = " <-- prod" if (fast, slow) == (prod_fast, prod_slow) else ""
            print(f"  {fast}/{slow:<7} {r['live_income']:>10,.0f} {d_str:>10} "
                  f"{r['sharpe']:>8.3f} {r['max_dd']:>6.1%}{marker}")

        # Per-window stability check for top 3 OOS winners
        print()
        print(f"  Per-window stability (top 3 OOS configs vs {prod_fast}/{prod_slow}):")
        prod_per_window = []
        for wname, wstart, wend in REGIME_WINDOWS:
            wbars = slice_bars(bars, wstart, wend)
            r = _backtest_pair(wbars, cfg, prod_fast, prod_slow)
            prod_per_window.append(r["live_income"] if r else 0.0)

        candidates_for_stability = [(k, oos_results[k]) for k in [x[0] for x in sorted_oos[:3]]
                                    if k != (prod_fast, prod_slow)]
        print(f"  {'Config':<10} " + " ".join(f"{wname:>10}" for wname, _, _ in REGIME_WINDOWS) + f" {'wins':>5}")
        print("  " + "-" * 70)
        # Print production
        print(f"  {prod_fast}/{prod_slow:<7} (PROD) " + " ".join(f"{x:>10,.0f}" for x in prod_per_window))

        # Print each candidate
        per_pair_results[name] = {
            "prod_oos": prod_oos,
            "candidates": [],
        }
        for (fast, slow), r in candidates_for_stability:
            per_window = []
            for wname, wstart, wend in REGIME_WINDOWS:
                wbars = slice_bars(bars, wstart, wend)
                rw = _backtest_pair(wbars, cfg, fast, slow)
                per_window.append(rw["live_income"] if rw else 0.0)
            wins = sum(1 for i in range(4) if per_window[i] > prod_per_window[i])
            row = f"  {fast}/{slow:<7}        " + " ".join(f"{x:>10,.0f}" for x in per_window) + f"  {wins}/4"
            print(row)
            delta = r["live_income"] - prod_oos["live_income"] if prod_oos else 0
            per_pair_results[name]["candidates"].append({
                "fast": fast, "slow": slow,
                "oos_lift": delta, "oos_sharpe": r["sharpe"], "oos_dd": r["max_dd"],
                "window_wins": wins,
            })
        print()

    # Synthesis
    print("=" * 92)
    print("SYNTHESIS — per-pair shipping recommendations")
    print("=" * 92)
    total_oos_lift = 0.0
    for name, data in per_pair_results.items():
        if not data["candidates"]:
            print(f"  {name}: no candidates beat production")
            continue
        best = max(data["candidates"], key=lambda c: c["oos_lift"])
        prod_sharpe = data["prod_oos"]["sharpe"] if data["prod_oos"] else 0.0
        pass1 = best["oos_lift"] > 30
        pass2 = best["oos_sharpe"] >= prod_sharpe
        pass3 = best["window_wins"] >= 3
        verdict = "SHIP" if (pass1 and pass2 and pass3) else "HOLD"
        print(f"  {name}: {best['fast']}/{best['slow']} — OOS lift ${best['oos_lift']:+,.0f}/yr "
              f"(@$100K)  Sharpe {best['oos_sharpe']:.3f} (vs prod {prod_sharpe:.3f})  "
              f"DD {best['oos_dd']:.1%}  wins {best['window_wins']}/4  --> {verdict}")
        if verdict == "SHIP":
            total_oos_lift += best["oos_lift"]

    print()
    print(f"  Total OOS lift if all shipping candidates deployed: ${total_oos_lift:+,.0f}/yr @$100K "
          f"({total_oos_lift*2:+,.0f} @$200K)")
    print("=" * 92)


if __name__ == "__main__":
    main()
