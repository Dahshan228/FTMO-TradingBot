"""BTC entry-sizing modulation (E1 + E2 from the swap-mitigation brainstorm).

Unlike entry FILTERS (which block entries entirely — all variants tested in
test_btc_entry_filters.py and test_btc_funding_filter.py LOST money), these
tests modulate POSITION SIZE at entry without ever blocking. The hypothesis:
keep ALL trade option value but accrue less swap on uncertain entries.

Three architectures:
  E1 signal-strength sizing : size scales with MA gap (fast-slow)/close
       - bigger position on wide-gap (decisive trends)
       - smaller position on thin-gap (uncertain signals)
       - swap drag proportional to size, so weak signals eat less swap

  E2 warm-up sizing : enter at 50% size, scale to 100% after N days
       - reduces swap on whipsaws that die in first N days
       - real trends get full-size exposure after warmup
       - DIFFERENT from time-decay (which shrinks LONG holds — already rejected)

  E3 vol-conditional sizing : smaller when ATR% > p75 trailing, bigger when < p25
       - shorthand for "risk per dollar" — we're already getting plenty of
         volatility at high ATR, no need to add notional too

Production stack baseline: 3/50 MA, ATR=1.5x, B6, main BE, swap -0.072%/day.

Run: python -m scripts.test_btc_entry_sizing
"""
from __future__ import annotations

import logging
from typing import Callable

import numpy as np
import pandas as pd
import yfinance as yf

logging.basicConfig(level=logging.WARNING, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)

FAST_MA = 3
SLOW_MA = 50
ATR_STOP_MULT = 1.5
ATR_WINDOW = 14
BASE_SIZE = 0.15  # production size

INITIAL_EQUITY = 100_000.0
LIVE_DEGRADATION = 0.60
TRADER_SPLIT = 0.80

COST_ROUND_TRIP_BPS = 10.0
SLIPPAGE_BPS_PER_SIDE = 5.0
COST_ONE_WAY = (COST_ROUND_TRIP_BPS / 2 + SLIPPAGE_BPS_PER_SIDE) / 1e4
SWAP_PCT_PER_DAY = 0.00072

B6_TRIGGER_ATR = 1.0
B6_ADDON_FRAC = 0.5

REGIME_WINDOWS = [
    ("2014-2016", "2014-01-01", "2016-12-31"),
    ("2017-2019", "2017-01-01", "2019-12-31"),
    ("2020-2022", "2020-01-01", "2022-12-31"),
    ("2023-2026", "2023-01-01", "2026-05-15"),
]


def fetch_btc() -> pd.DataFrame:
    df = yf.Ticker("BTC-USD").history(
        start="2010-01-01", end="2026-05-15", interval="1d", auto_adjust=False,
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


def _ma_gap_pct(close, fast, slow):
    f = close.rolling(fast).mean()
    s = close.rolling(slow).mean()
    return (f - s) / close


# Sizing strategies. Each returns a (initial_size, warmup_schedule) tuple where:
#   initial_size: fraction of BASE_SIZE to enter at
#   warmup_schedule: list[(days_after_entry, size_fraction)] of step-ups
SizingFn = Callable[[float, float, float], "SizingPlan"]


from dataclasses import dataclass, field

@dataclass
class SizingPlan:
    initial_size: float  # fraction of base_size at entry
    warmup_schedule: list[tuple[int, float]] = field(default_factory=list)


def sizing_baseline(ma_gap: float, atr_pct: float, atr_p75: float) -> SizingPlan:
    """Baseline: always full size."""
    return SizingPlan(initial_size=1.0)


def make_signal_strength_sizing(thin_gap_pct: float, full_gap_pct: float,
                                min_size_frac: float = 0.5) -> SizingFn:
    """E1: linear scale between thin_gap_pct and full_gap_pct.
    At thin_gap, size = min_size_frac. At full_gap, size = 1.0."""
    def f(ma_gap: float, atr_pct: float, atr_p75: float) -> SizingPlan:
        if np.isnan(ma_gap):
            return SizingPlan(initial_size=1.0)
        if ma_gap <= thin_gap_pct / 100.0:
            return SizingPlan(initial_size=min_size_frac)
        if ma_gap >= full_gap_pct / 100.0:
            return SizingPlan(initial_size=1.0)
        # Linear interpolation
        slope = (1.0 - min_size_frac) / (full_gap_pct - thin_gap_pct) * 100.0
        size = min_size_frac + slope * (ma_gap - thin_gap_pct / 100.0)
        return SizingPlan(initial_size=min(1.0, max(min_size_frac, size)))
    return f


def make_warmup_sizing(warmup_days: int, initial_frac: float) -> SizingFn:
    """E2: enter at initial_frac, scale to 1.0 at +warmup_days bars."""
    def f(ma_gap: float, atr_pct: float, atr_p75: float) -> SizingPlan:
        return SizingPlan(
            initial_size=initial_frac,
            warmup_schedule=[(warmup_days, 1.0)],
        )
    return f


def make_vol_conditional_sizing(atr_low_q: float = 0.25,
                                atr_high_q: float = 0.75,
                                high_size_frac: float = 1.0,
                                low_size_frac: float = 0.5) -> SizingFn:
    """E3: smaller when ATR > p75 trailing, larger when ATR < p25."""
    def f(ma_gap: float, atr_pct: float, atr_p75: float) -> SizingPlan:
        if np.isnan(atr_pct) or np.isnan(atr_p75):
            return SizingPlan(initial_size=1.0)
        # high vol = smaller; low vol = larger (but capped at 1.0)
        if atr_pct >= atr_p75:
            return SizingPlan(initial_size=low_size_frac)
        if atr_pct <= atr_p75 * 0.5:  # well below p75 trailing
            return SizingPlan(initial_size=high_size_frac)
        # interpolate
        return SizingPlan(initial_size=(low_size_frac + high_size_frac) / 2.0)
    return f


def _backtest(bars: pd.DataFrame, sizing_fn: SizingFn) -> dict:
    """Backtest with dynamic initial size + warmup schedule.

    The B6 add-on continues to fire at its trigger; its size scales with the
    base position size of the trade (not BASE_SIZE constant). This keeps the
    B6:base ratio constant regardless of how the entry was sized.
    """
    df = bars.copy().reset_index(drop=True)
    close = df["close"].values
    low = df["low"].values
    n = len(df)
    if n < SLOW_MA + ATR_WINDOW + 10:
        return None

    atr_pct_s = _atr_pct(df["close"], df["high"], df["low"])
    atr_price_s = _atr_price(df["close"], df["high"], df["low"])
    sig = _golden_cross(df["close"], FAST_MA, SLOW_MA).values
    ma_gap = _ma_gap_pct(df["close"], FAST_MA, SLOW_MA).values
    # 60-day rolling p75 of ATR% for vol-conditional sizing
    atr_p75_s = atr_pct_s.rolling(60, min_periods=20).quantile(0.75)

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
    current_size = 0.0  # the active POSITION_SIZE_PCT for this trade
    base_for_trade = 0.0  # base size if no scaling (used for B6 add-on ratio)
    warmup_schedule: list[tuple[int, float]] = []  # remaining step-ups

    start_i = max(SLOW_MA, ATR_WINDOW + 1)

    for i in range(start_i, n):
        prev_close = close[i - 1]
        cur_close = close[i]
        cur_sig = sig[i] if not np.isnan(sig[i]) else 0.0
        cur_atr_pct = float(atr_pct_s.iloc[i]) if not np.isnan(atr_pct_s.iloc[i]) else 0.0
        cur_atr_price = float(atr_price_s.iloc[i]) if not np.isnan(atr_price_s.iloc[i]) else 0.0
        cur_ma_gap = float(ma_gap[i]) if not np.isnan(ma_gap[i]) else float("nan")
        cur_atr_p75 = float(atr_p75_s.iloc[i]) if not np.isnan(atr_p75_s.iloc[i]) else float("nan")

        if not in_position:
            if cur_sig == 1.0 and cur_atr_pct > 0:
                plan = sizing_fn(cur_ma_gap, cur_atr_pct, cur_atr_p75)
                in_position = True
                entry_bar = i
                entry_price = cur_close
                entry_atr_pct_v = cur_atr_pct
                entry_atr_price_v = cur_atr_price
                main_stop_price = entry_price * (1.0 - ATR_STOP_MULT * entry_atr_pct_v)
                main_be_fired = False
                b6_fired = False
                b6_entry_price = 0.0
                current_size = BASE_SIZE * plan.initial_size
                base_for_trade = BASE_SIZE  # B6 add-on stays at full base, not scaled
                warmup_schedule = list(plan.warmup_schedule)
                daily_net[i] -= COST_ONE_WAY * current_size
            continue

        # Apply any scheduled warmup step-ups
        days_in = i - entry_bar
        if warmup_schedule:
            new_schedule = []
            for step_days, target_frac in warmup_schedule:
                if days_in >= step_days:
                    new_size = BASE_SIZE * target_frac
                    if new_size > current_size:
                        # Add the marginal size: pay cost on the add
                        add_size = new_size - current_size
                        daily_net[i] -= COST_ONE_WAY * add_size
                        current_size = new_size
                else:
                    new_schedule.append((step_days, target_frac))
            warmup_schedule = new_schedule

        exit_reason = None
        fill_price = cur_close
        marginal_ret = (cur_close - prev_close) / prev_close

        if low[i] < main_stop_price:
            exit_reason = "main_stop"
            fill_price = main_stop_price
            marginal_ret = (main_stop_price - prev_close) / prev_close
        elif cur_sig == 0.0:
            exit_reason = "death_cross"

        daily_net[i] += marginal_ret * current_size - SWAP_PCT_PER_DAY * current_size

        addon_size = base_for_trade * B6_ADDON_FRAC
        if b6_fired:
            if exit_reason is not None:
                addon_fill = fill_price
                addon_raw_pnl = (addon_fill - b6_entry_price) / b6_entry_price
                addon_gross = max(addon_raw_pnl, 0.0) * addon_size
                daily_net[i] += addon_gross - SWAP_PCT_PER_DAY * addon_size
                daily_net[i] -= COST_ONE_WAY * addon_size
            else:
                daily_net[i] += marginal_ret * addon_size - SWAP_PCT_PER_DAY * addon_size

        if exit_reason is not None:
            daily_net[i] -= COST_ONE_WAY * current_size
            trades.append({
                "entry_bar": entry_bar, "exit_bar": i,
                "pnl_pct": (fill_price - entry_price) / entry_price,
                "reason": exit_reason,
                "days_held": i - entry_bar,
                "size": current_size,
            })
            in_position = False
            entry_bar = -1
            entry_price = 0.0
            main_be_fired = False
            b6_fired = False
            current_size = 0.0
            base_for_trade = 0.0
            warmup_schedule = []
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
    avg_size = float(np.mean([t["size"] for t in trades])) if trades else 0.0

    return {
        "cagr": cagr, "sharpe": sharpe, "max_dd": max_dd,
        "live_income": live_income, "n_trades": len(trades),
        "avg_size_pct": avg_size * 100,
    }


def slice_bars(bars: pd.DataFrame, start: str, end: str) -> pd.DataFrame:
    mask = (bars["timestamp"] >= start) & (bars["timestamp"] <= end)
    return bars[mask].reset_index(drop=True)


def main():
    print("=" * 100)
    print("BTC ENTRY-SIZING MODULATION (E1/E2/E3) — size dynamically without blocking")
    print("=" * 100)
    print(f"  Production stack: {FAST_MA}/{SLOW_MA} MA, ATR={ATR_STOP_MULT}x, "
          f"B6 enabled, main BE @+1 ATR, swap -{SWAP_PCT_PER_DAY*100:.3f}%/day, base {BASE_SIZE*100:.0f}%")
    print()

    bars = fetch_btc()
    print(f"  Loaded {len(bars)} BTC bars\n")

    sizings = [
        ("baseline (always 100%)", sizing_baseline),
        # E1: signal-strength sizing
        ("E1: gap-scale 0.5-3% min 0.5x", make_signal_strength_sizing(0.5, 3.0, 0.5)),
        ("E1: gap-scale 0.5-3% min 0.7x", make_signal_strength_sizing(0.5, 3.0, 0.7)),
        ("E1: gap-scale 1-5% min 0.5x", make_signal_strength_sizing(1.0, 5.0, 0.5)),
        ("E1: gap-scale 1-5% min 0.7x", make_signal_strength_sizing(1.0, 5.0, 0.7)),
        ("E1: gap-scale 0.5-2% min 0.5x", make_signal_strength_sizing(0.5, 2.0, 0.5)),
        # E2: warm-up sizing
        ("E2: warmup 3 days @ 50%", make_warmup_sizing(3, 0.5)),
        ("E2: warmup 5 days @ 50%", make_warmup_sizing(5, 0.5)),
        ("E2: warmup 5 days @ 70%", make_warmup_sizing(5, 0.7)),
        ("E2: warmup 7 days @ 50%", make_warmup_sizing(7, 0.5)),
        ("E2: warmup 7 days @ 70%", make_warmup_sizing(7, 0.7)),
        ("E2: warmup 10 days @ 60%", make_warmup_sizing(10, 0.6)),
        # E3: vol-conditional sizing
        ("E3: vol-cond p75/p25 (0.5/1.0)", make_vol_conditional_sizing(0.25, 0.75, 1.0, 0.5)),
        ("E3: vol-cond p75/p25 (0.7/1.0)", make_vol_conditional_sizing(0.25, 0.75, 1.0, 0.7)),
    ]

    # =====================================================================
    # PHASE 1: full-period 2014-2026 sweep
    # =====================================================================
    print("=" * 100)
    print("PHASE 1 — FULL PERIOD 2014-2026")
    print("=" * 100)

    full_bars = slice_bars(bars, "2014-01-01", "2026-05-15")
    baseline_r = None
    print(f"  {'Sizing':<40} {'live$/yr':>10} {'delta':>10} {'Sharpe':>7} {'MaxDD':>7} {'#trd':>5} {'avgSz%':>7}")
    print("  " + "-" * 100)
    results = {}
    for name, sf in sizings:
        r = _backtest(full_bars, sf)
        if r is None:
            continue
        results[name] = r
        if baseline_r is None:
            baseline_r = r
        delta = r["live_income"] - baseline_r["live_income"]
        marker = " <-- baseline" if name == "baseline (always 100%)" else ""
        print(f"  {name:<40} {r['live_income']:>10,.0f} {delta:>+10,.0f} "
              f"{r['sharpe']:>7.3f} {r['max_dd']:>6.1%} {r['n_trades']:>5} "
              f"{r['avg_size_pct']:>6.2f}%{marker}")

    # =====================================================================
    # PHASE 2: per-window stability for positives
    # =====================================================================
    print()
    print("=" * 100)
    print("PHASE 2 — PER-WINDOW STABILITY (positives only)")
    print("=" * 100)

    positives = [
        (name, r["live_income"] - baseline_r["live_income"])
        for name, r in results.items()
        if name != "baseline (always 100%)" and r["live_income"] > baseline_r["live_income"]
    ]
    if not positives:
        print("  No sizing modulation beat baseline at full-period level.")
        print()
        print("=" * 100)
        print("VERDICT")
        print("=" * 100)
        print("  No sizing strategy improves on production. Swap drag is structural.")
        return

    positives.sort(key=lambda x: -x[1])
    print(f"  Testing top {len(positives)} candidates across 4 regime windows:")
    for name, delta in positives:
        print(f"    {name}  (full-period: ${delta:+,.0f}/yr)")
    print()

    print(f"  Baseline live$/yr by window:")
    baseline_per_window = []
    for wname, start, end in REGIME_WINDOWS:
        wbars = slice_bars(bars, start, end)
        r = _backtest(wbars, sizing_baseline)
        baseline_per_window.append(r["live_income"] if r else 0.0)
        print(f"    {wname}  ${r['live_income']:>+10,.0f}/yr  (Sharpe {r['sharpe']:.3f}, DD {r['max_dd']:.1%})")
    print()

    print(f"  {'Sizing':<40} " + "  ".join(f"{n:>11}" for n, _, _ in REGIME_WINDOWS) + f"  {'wins':>5}")
    print("  " + "-" * 100)
    for name, _ in positives:
        sf = next(g for n, g in sizings if n == name)
        per_window_delta = []
        for i, (wname, start, end) in enumerate(REGIME_WINDOWS):
            wbars = slice_bars(bars, start, end)
            r = _backtest(wbars, sf)
            inc = r["live_income"] if r else 0.0
            per_window_delta.append(inc - baseline_per_window[i])
        wins = sum(1 for d in per_window_delta if d > 0)
        delta_strs = "  ".join(f"{d:>+11,.0f}" for d in per_window_delta)
        print(f"  {name:<40} {delta_strs}  {wins}/4")

    print()
    print("=" * 100)
    print("VERDICT")
    print("=" * 100)
    best_name, best_delta = positives[0]
    best_r = results[best_name]
    sf = next(g for n, g in sizings if n == best_name)
    per_window_delta = []
    for i, (wname, start, end) in enumerate(REGIME_WINDOWS):
        wbars = slice_bars(bars, start, end)
        r = _backtest(wbars, sf)
        inc = r["live_income"] if r else 0.0
        per_window_delta.append(inc - baseline_per_window[i])
    wins = sum(1 for d in per_window_delta if d > 0)
    c1 = best_delta > 500
    c2 = best_r["sharpe"] >= baseline_r["sharpe"]
    c3 = wins >= 3
    print(f"  Best: {best_name}")
    print(f"  Full-period lift: ${best_delta:+,.0f}/yr @$100K  (${best_delta*2:+,.0f} @$200K)")
    print(f"  Sharpe: {best_r['sharpe']:.3f} (baseline {baseline_r['sharpe']:.3f})")
    print(f"  MaxDD : {best_r['max_dd']:.2%} (baseline {baseline_r['max_dd']:.2%})")
    print()
    print(f"  Full-period lift > +$500: {'PASS' if c1 else 'FAIL'}")
    print(f"  Sharpe >= baseline:       {'PASS' if c2 else 'FAIL'}")
    print(f"  Per-window wins >= 3/4:   {'PASS' if c3 else 'FAIL'} ({wins}/4)")
    print()
    verdict = "PASS — candidate worth walk-forward" if (c1 and c2 and c3) else "FAIL — not robust"
    print(f"  VERDICT: {verdict}")
    print("=" * 100)


if __name__ == "__main__":
    main()
