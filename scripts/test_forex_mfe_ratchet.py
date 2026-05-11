"""MFE-anchored ratchet on forex bot (3 pairs).

Same mechanic as test_btc_mfe_ratchet but applied to GBPJPY, USDJPY, CHFJPY.
Forex trends are smoother than BTC (less punctuated by parabolas), so the
ratchet's whipsaw cost may be smaller relative to the giveback savings.

Per-pair production parameters (from settings.yaml):
  GBPJPY: 5/20 MA, 2.0x ATR stop, 10% size, +0.005%/day swap
  USDJPY: 5/20 MA, 2.0x ATR stop, 10% size, +0.005%/day swap
  CHFJPY: 10/30 MA, 3.0x ATR stop, 10% size, +0.003%/day swap (estimated)

For each pair, sweeps the same K1/K2 grid as the BTC test, plus break-even-only
variants. Reports per-pair AND combined-sleeve metrics.

Run: python -m scripts.test_forex_mfe_ratchet
"""
from __future__ import annotations

import logging
from dataclasses import dataclass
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

# Forex costs (tight spreads)
COST_ROUND_TRIP_BPS = 2.0
SLIPPAGE_BPS_PER_SIDE = 0.5
COST_ONE_WAY = (COST_ROUND_TRIP_BPS / 2 + SLIPPAGE_BPS_PER_SIDE) / 1e4

WEDNESDAY_MULTIPLIER = 1.4  # bakes in Wed-3x averaged across weekdays

# Per-pair production config + swap rates
PAIRS = [
    {
        "symbol": "GBPJPY=X", "name": "GBPJPY",
        "fast": 5, "slow": 20, "atr_mult": 2.0, "size": 0.10,
        "swap_daily_long": +0.00005,
    },
    {
        "symbol": "USDJPY=X", "name": "USDJPY",
        "fast": 5, "slow": 20, "atr_mult": 2.0, "size": 0.10,
        "swap_daily_long": +0.00005,
    },
    {
        "symbol": "CHFJPY=X", "name": "CHFJPY",
        "fast": 10, "slow": 30, "atr_mult": 3.0, "size": 0.10,
        "swap_daily_long": +0.00003,
    },
]

DATA_START = "2010-01-01"
DATA_END = "2026-05-11"

SUB_WINDOWS = [
    ("2010-2014", 2010, 2014),
    ("2014-2018", 2014, 2018),
    ("2018-2022", 2018, 2022),
    ("2022-2026", 2022, 2026),
]

# (K1, K2, label). K2=None = BE-only (one-shot move to entry).
RATCHET_CONFIGS = [
    (0.5, None, "K1=0.5 BE only"),
    (1.0, None, "K1=1.0 BE only"),
    (1.5, None, "K1=1.5 BE only"),
    (2.0, None, "K1=2.0 BE only"),
    (3.0, None, "K1=3.0 BE only"),
    (1.0, 1.5, "K1=1.0 K2=1.5"),
    (1.0, 2.0, "K1=1.0 K2=2.0"),
    (2.0, 1.0, "K1=2.0 K2=1.0"),
]


def fetch(symbol: str, start: str = DATA_START, end: str = DATA_END) -> pd.DataFrame:
    df = yf.Ticker(symbol).history(start=start, end=end, interval="1d", auto_adjust=False)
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


def _backtest_pair(
    bars: pd.DataFrame,
    pair_cfg: dict,
    K1: Optional[float] = None,
    K2: Optional[float] = None,
) -> dict:
    """Single-pair backtest with optional MFE ratchet."""
    df = bars.copy().reset_index(drop=True)
    close = df["close"].values
    low   = df["low"].values
    n = len(df)

    fast = pair_cfg["fast"]
    slow = pair_cfg["slow"]
    atr_mult = pair_cfg["atr_mult"]
    size = pair_cfg["size"]
    swap_per_day = pair_cfg["swap_daily_long"] * WEDNESDAY_MULTIPLIER

    atr_pct_s = _atr_pct(df["close"], df["high"], df["low"])
    atr_price_s = _atr_price(df["close"], df["high"], df["low"])
    sig = _golden_cross(df["close"], fast, slow).values

    daily_net = np.zeros(n)

    in_position = False
    entry_bar = -1
    entry_price = 0.0
    entry_atr_pct_v = 0.0
    entry_atr_price_v = 0.0
    static_stop_price = 0.0
    mfe_atr_units = 0.0
    ratchet_active = False
    ratchet_floor_price = 0.0
    trades = []
    ratchet_exits = 0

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
                static_stop_price = entry_price * (1.0 - atr_mult * entry_atr_pct_v)
                mfe_atr_units = 0.0
                ratchet_active = False
                ratchet_floor_price = 0.0
                daily_net[i] -= COST_ONE_WAY * size
            continue

        # In position
        effective_stop = static_stop_price
        if K1 is not None and ratchet_active:
            effective_stop = max(static_stop_price, ratchet_floor_price)

        exit_reason = None
        fill_price = cur_close
        marginal_ret = (cur_close - prev_close) / prev_close

        if low[i] < effective_stop:
            if K1 is not None and ratchet_active and effective_stop == ratchet_floor_price:
                exit_reason = "ratchet"
            else:
                exit_reason = "atr_stop"
            fill_price = effective_stop
            marginal_ret = (effective_stop - prev_close) / prev_close
        elif cur_sig == 0.0:
            exit_reason = "death_cross"

        # Bar P&L: MTM + swap (forex has POSITIVE carry on these pairs)
        daily_net[i] += marginal_ret * size + swap_per_day * size

        if exit_reason is not None:
            if exit_reason == "ratchet":
                ratchet_exits += 1
            daily_net[i] -= COST_ONE_WAY * size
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
            ratchet_active = False
            ratchet_floor_price = 0.0
        else:
            # Update MFE
            if entry_atr_price_v > 0:
                cur_unrealized_atr = (cur_close - entry_price) / entry_atr_price_v
                if cur_unrealized_atr > mfe_atr_units:
                    mfe_atr_units = cur_unrealized_atr
                    if K1 is not None and mfe_atr_units >= K1:
                        ratchet_active = True
                        if K2 is None:
                            new_floor = entry_price
                        else:
                            new_floor = entry_price + (mfe_atr_units - K2) * entry_atr_price_v
                        if new_floor > ratchet_floor_price:
                            ratchet_floor_price = new_floor

    ts = pd.DatetimeIndex(df["timestamp"])
    daily_net_s = pd.Series(daily_net, index=ts)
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

    by_year = daily_net_s.groupby(ts.year)
    yearly_ret = by_year.apply(lambda r: float((1.0 + r).prod() - 1.0))

    # Big-winner capture
    n_big = 0
    big_mfe_sum = 0.0
    big_cap_sum = 0.0
    for t in trades:
        captured = (t["exit_price"] - t["entry_price"]) / t["entry_price"]
        # in price units, not ATR — translate to ATR
        # captured_atr ~ captured / atr_pct_at_entry — but we don't track per-trade entry_atr_pct
        # use mfe directly for relative metric
        if t["mfe_atr_units"] >= 5.0:
            n_big += 1
            big_mfe_sum += t["mfe_atr_units"]
            # Estimate captured ATR from pnl_pct and entry ATR (approximation)
            big_cap_sum += max(t["mfe_atr_units"] - 1.0, 0.0)  # rough proxy

    return {
        "cagr": cagr,
        "sharpe": sharpe,
        "max_dd": max_dd,
        "live_income": live_income,
        "n_trades": len(trades),
        "ratchet_exits": ratchet_exits,
        "n_big_winners": n_big,
        "yearly_ret": yearly_ret,
        "daily_net": daily_net_s,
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
    print("MFE-ANCHORED RATCHET ON FOREX (GBPJPY, USDJPY, CHFJPY)")
    print("=" * 92)
    print(f"  Forex costs: {COST_ROUND_TRIP_BPS} bps RT, {SLIPPAGE_BPS_PER_SIDE}/side slippage")
    print(f"  Per-pair swap (long, effective Wed-adj): "
          f"GBPJPY +{PAIRS[0]['swap_daily_long']*WEDNESDAY_MULTIPLIER*100:.4f}%, "
          f"USDJPY +{PAIRS[1]['swap_daily_long']*WEDNESDAY_MULTIPLIER*100:.4f}%, "
          f"CHFJPY +{PAIRS[2]['swap_daily_long']*WEDNESDAY_MULTIPLIER*100:.4f}%/day")
    print()

    pair_bars = {}
    for p in PAIRS:
        print(f"Fetching {p['name']}...")
        bars = fetch(p["symbol"])
        pair_bars[p["name"]] = bars
        print(f"  {p['name']}: {len(bars)} bars  {bars['timestamp'].iloc[0].date()} -> "
              f"{bars['timestamp'].iloc[-1].date()}")
    print()

    # Per-pair baselines
    pair_results: dict[str, dict[str, dict]] = {}
    print(f"  {'Pair':<8} {'Variant':<22} {'live$/yr':>9} {'delta':>8} "
          f"{'Sharpe':>7} {'MaxDD':>6} {'rExit':>6}")
    print("  " + "-" * 72)

    for p in PAIRS:
        name = p["name"]
        bars = pair_bars[name]
        baseline = _backtest_pair(bars, p, K1=None)
        pair_results[name] = {"baseline": baseline}
        print(f"  {name:<8} {'baseline':<22} {baseline['live_income']:>9,.0f} "
              f"{'—':>8} {baseline['sharpe']:>7.3f} {baseline['max_dd']:>6.1%} "
              f"{'—':>6}")
        for K1, K2, label in RATCHET_CONFIGS:
            r = _backtest_pair(bars, p, K1=K1, K2=K2)
            delta = r["live_income"] - baseline["live_income"]
            d_str = f"{delta:+,.0f}"
            print(f"  {'':<8} {label:<22} {r['live_income']:>9,.0f} {d_str:>8} "
                  f"{r['sharpe']:>7.3f} {r['max_dd']:>6.1%} {r['ratchet_exits']:>6}")
            pair_results[name][label] = r
        print()

    # Combined sleeve — sum daily P&L across pairs for each variant
    print("=" * 92)
    print("COMBINED FOREX SLEEVE (sum of 3 pair daily P&Ls)")
    print("=" * 92)

    def _combined(variant: str) -> dict:
        # Align all pair daily_net series and sum
        combined_daily = None
        for p in PAIRS:
            n_pair = p["name"]
            r = pair_results[n_pair].get(variant)
            if r is None:
                continue
            dn = r["daily_net"]
            if combined_daily is None:
                combined_daily = dn.copy()
            else:
                combined_daily = combined_daily.add(dn, fill_value=0.0)
        if combined_daily is None:
            return {"live_income": 0.0, "sharpe": 0.0, "max_dd": 0.0}
        eq = (1.0 + combined_daily).cumprod().values
        n_years = len(combined_daily) / 252
        cagr = float(eq[-1]) ** (1.0 / max(n_years, 1e-9)) - 1.0
        sharpe = (
            combined_daily.mean() / combined_daily.std() * np.sqrt(252)
            if combined_daily.std() > 0 else 0.0
        )
        peak = np.maximum.accumulate(eq)
        max_dd = float(((peak - eq) / peak).max())
        live_income = cagr * INITIAL_EQUITY * LIVE_DEGRADATION * TRADER_SPLIT
        yearly = combined_daily.groupby(pd.DatetimeIndex(combined_daily.index).year).apply(
            lambda r: float((1.0 + r).prod() - 1.0)
        )
        return {"live_income": live_income, "sharpe": sharpe, "max_dd": max_dd,
                "cagr": cagr, "yearly_ret": yearly}

    base_combined = _combined("baseline")
    print(f"  {'Variant':<22} {'live$/yr':>9} {'delta':>8} {'Sharpe':>7} {'MaxDD':>6}")
    print("  " + "-" * 60)
    print(f"  {'baseline':<22} {base_combined['live_income']:>9,.0f} {'—':>8} "
          f"{base_combined['sharpe']:>7.3f} {base_combined['max_dd']:>6.1%}")
    combined_results: dict[str, dict] = {"baseline": base_combined}
    for K1, K2, label in RATCHET_CONFIGS:
        c = _combined(label)
        delta = c["live_income"] - base_combined["live_income"]
        d_str = f"{delta:+,.0f}"
        print(f"  {label:<22} {c['live_income']:>9,.0f} {d_str:>8} "
              f"{c['sharpe']:>7.3f} {c['max_dd']:>6.1%}")
        combined_results[label] = c

    best_label = max(
        (k for k in combined_results if k != "baseline"),
        key=lambda lb: combined_results[lb]["live_income"],
    )
    best = combined_results[best_label]
    delta_best = best["live_income"] - base_combined["live_income"]
    dd_delta = best["max_dd"] - base_combined["max_dd"]

    print()
    print(f"  Best variant: {best_label}")
    print(f"  Sub-window live $/yr (combined sleeve):")
    print(f"  {'Window':<14} {'Baseline':>10} {'Best':>10} {'Delta':>11} {'Pass?':>6}")
    print("  " + "-" * 55)
    base_sw = {
        name: _sub_window_live_income(base_combined["yearly_ret"], s, e)
        for name, s, e in SUB_WINDOWS
    }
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
    print("FOREX MFE RATCHET PASS/FAIL")
    print("=" * 92)
    pass_income = delta_best > 50
    pass_subwins = sw_positive >= 3
    pass_dd = dd_delta <= 0.01
    verdict = "PASS" if (pass_income and pass_subwins and pass_dd) else "FAIL"
    print(f"  Best config:        {best_label}")
    print(f"  Combined delta $/yr @$100K: {delta_best:+,.0f}  (need > +$50)  {'PASS' if pass_income else 'FAIL'}")
    print(f"  Combined delta $/yr @$200K: {delta_best*2:+,.0f}  (informational)")
    print(f"  Sub-wins positive:   {sw_positive}/4    (need >= 3)    {'PASS' if pass_subwins else 'FAIL'}")
    print(f"  MaxDD delta:         {dd_delta:+.2%}      (need <= +1pp) {'PASS' if pass_dd else 'FAIL'}")
    print()
    print(f"  VERDICT: {verdict}")
    print("=" * 92)

    return verdict, best_label, delta_best


if __name__ == "__main__":
    main()
