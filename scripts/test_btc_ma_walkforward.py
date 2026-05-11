"""Walk-forward validation for BTC MA finding (3/50 vs 5/75 production).

The MA sweep on 2014-2026 data showed 3/50 beats 5/75 by +$1,599/yr. This
script validates that finding two ways:

1. **In-sample / out-of-sample split**: discover the best MA on 2014-2019
   data, then apply that config to 2020-2026 data without re-tuning. If the
   in-sample best is also competitive out-of-sample, the edge is genuine.

2. **Per-window stability**: hold 3/50 (and 5/100) constant, test in each
   of 4 non-overlapping regime windows, compare against current 5/75 production.
   Pass if 3/50 beats 5/75 in >= 3 of 4 windows.

Backtest engine uses full production stack (B6 addon + main BE @ +1 ATR +
measured -0.072%/day swap).

Run: python -m scripts.test_btc_ma_walkforward
"""
from __future__ import annotations

import logging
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

# Non-overlapping regime windows for per-window stability check.
REGIME_WINDOWS = [
    ("2014-2016", "2014-01-01", "2016-12-31"),  # post-Mt.Gox recovery + 2016 bull start
    ("2017-2019", "2017-01-01", "2019-12-31"),  # 2017 parabolic + 2018 bear + 2019 recovery
    ("2020-2022", "2020-01-01", "2022-12-31"),  # COVID + 2021 bull + 2022 crypto winter
    ("2023-2026", "2023-01-01", "2026-05-11"),  # recent era
]

# IN-SAMPLE / OUT-OF-SAMPLE split.
# In-sample: 2014-2019 — use to "discover" best MA.
# Out-of-sample: 2020-2026 — verify discovered config still wins.
IN_SAMPLE = ("2014-01-01", "2019-12-31")
OUT_OF_SAMPLE = ("2020-01-01", "2026-05-11")

# Grid for in-sample discovery.
DISCOVERY_GRID = [
    (3, 40), (3, 45), (3, 50), (3, 55), (3, 60),
    (4, 50), (4, 75), (4, 100),
    (5, 50), (5, 60), (5, 75), (5, 90), (5, 100), (5, 110),
    (6, 100), (7, 75), (7, 100),
    (10, 75),
]

# Configs to test in per-window stability.
STABILITY_CONFIGS = [
    (3, 50, "3/50 (candidate)"),
    (5, 75, "5/75 (production)"),
    (5, 100, "5/100 (income-max)"),
    (3, 45, "3/45"),
    (4, 50, "4/50 (low-DD)"),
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
    """Full-stack backtest: B6 + main BE + measured swap. Same engine as
    test_btc_ma_sweep_swap.py so results are directly comparable."""
    df = bars.copy().reset_index(drop=True)
    close = df["close"].values
    low   = df["low"].values
    n = len(df)
    if n < slow + ATR_WINDOW + 10:
        # Too short to backtest meaningfully
        return None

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
                "pnl_pct": (fill_price - entry_price) / entry_price,
                "reason": exit_reason,
                "days_held": i - entry_bar,
            })
            in_position = False
            entry_bar = -1
            entry_price = 0.0
            main_be_fired = False
            b6_fired = False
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

    return {
        "cagr": cagr, "sharpe": sharpe, "max_dd": max_dd,
        "live_income": live_income, "n_trades": len(trades),
        "n_years": n_years,
    }


def slice_bars(bars: pd.DataFrame, start: str, end: str) -> pd.DataFrame:
    mask = (bars["timestamp"] >= start) & (bars["timestamp"] <= end)
    return bars[mask].reset_index(drop=True)


def main():
    print("=" * 92)
    print("WALK-FORWARD VALIDATION — BTC MA finding (3/50 vs 5/75 production)")
    print("=" * 92)
    print(f"  Engine: B6 enabled, main BE @ +1 ATR enabled, swap -0.072%/day")
    print(f"  In-sample window:    {IN_SAMPLE[0]} to {IN_SAMPLE[1]}")
    print(f"  Out-of-sample window:{OUT_OF_SAMPLE[0]} to {OUT_OF_SAMPLE[1]}")
    print()

    bars = fetch_btc()
    print(f"  Loaded {len(bars)} BTC bars\n")

    # =====================================================================
    # PHASE 1: In-sample / out-of-sample split
    # =====================================================================
    print("=" * 92)
    print("PHASE 1 — IN-SAMPLE DISCOVERY (2014-2019)")
    print("=" * 92)

    is_bars = slice_bars(bars, *IN_SAMPLE)
    oos_bars = slice_bars(bars, *OUT_OF_SAMPLE)
    print(f"  In-sample:    {len(is_bars)} bars  ({is_bars['timestamp'].iloc[0].date()} -> {is_bars['timestamp'].iloc[-1].date()})")
    print(f"  Out-of-sample:{len(oos_bars)} bars  ({oos_bars['timestamp'].iloc[0].date()} -> {oos_bars['timestamp'].iloc[-1].date()})")
    print()

    is_results = {}
    print(f"  {'Config':<10} {'IS live$/yr':>12} {'IS Sharpe':>10} {'IS MaxDD':>9}")
    print("  " + "-" * 50)
    for fast, slow in DISCOVERY_GRID:
        r = _backtest(is_bars, fast, slow)
        if r is None:
            continue
        is_results[(fast, slow)] = r
        print(f"  {fast}/{slow:<7} {r['live_income']:>12,.0f} {r['sharpe']:>10.3f} {r['max_dd']:>9.1%}")

    # Pick top 5 by in-sample live income.
    sorted_is = sorted(is_results.items(), key=lambda x: -x[1]["live_income"])
    is_top5 = [(k, v) for k, v in sorted_is[:5]]

    print()
    print("  Top 5 by in-sample live income:")
    for (fast, slow), r in is_top5:
        print(f"    {fast}/{slow}  live=${r['live_income']:,.0f}/yr  Sharpe={r['sharpe']:.3f}  MaxDD={r['max_dd']:.1%}")

    # =====================================================================
    # PHASE 2: Out-of-sample evaluation
    # =====================================================================
    print()
    print("=" * 92)
    print("PHASE 2 — OUT-OF-SAMPLE EVALUATION (2020-2026)")
    print("=" * 92)
    print(f"  Take the IS-top-5 configs, apply unchanged to 2020-2026 data.")
    print(f"  Production 5/75 is included as reference.")
    print()

    candidate_configs = (
        set([k for k, _ in is_top5])
        | {(5, 75)}  # production
        | {(3, 45), (3, 50), (4, 50)}  # the Sharpe-best cluster (for direct comparison)
    )

    oos_results = {}
    for fast, slow in sorted(candidate_configs):
        r = _backtest(oos_bars, fast, slow)
        if r is None:
            continue
        oos_results[(fast, slow)] = r

    prod_oos = oos_results.get((5, 75))
    print(f"  {'Config':<10} {'OOS live$/yr':>13} {'delta vs 5/75':>15} {'Sharpe':>8} {'MaxDD':>6} {'IS rank':>8}")
    print("  " + "-" * 70)
    for (fast, slow), r in sorted(oos_results.items(), key=lambda x: -x[1]["live_income"]):
        delta = r["live_income"] - prod_oos["live_income"] if prod_oos else 0
        d_str = f"{delta:+,.0f}"
        # Find IS rank
        is_rank = next(
            (i+1 for i, ((f, s), _) in enumerate(sorted_is) if (f, s) == (fast, slow)),
            "—",
        )
        marker = " <-- PRODUCTION" if (fast, slow) == (5, 75) else ""
        print(f"  {fast}/{slow:<7} {r['live_income']:>13,.0f} {d_str:>15} "
              f"{r['sharpe']:>8.3f} {r['max_dd']:>6.1%} {str(is_rank):>8}{marker}")

    # =====================================================================
    # PHASE 3: Per-window stability
    # =====================================================================
    print()
    print("=" * 92)
    print("PHASE 3 — PER-WINDOW STABILITY (4 non-overlapping regime windows)")
    print("=" * 92)

    print(f"  {'Config':<24} " + "  ".join(f"{n:>9}" for n, _, _ in REGIME_WINDOWS))
    print("  " + "-" * 82)
    window_results = {}
    for fast, slow, label in STABILITY_CONFIGS:
        per_window = []
        for name, start, end in REGIME_WINDOWS:
            wbars = slice_bars(bars, start, end)
            r = _backtest(wbars, fast, slow)
            per_window.append(r["live_income"] if r else 0)
        window_results[label] = per_window
        print(f"  {label:<24} " + "  ".join(f"{x:>+9,.0f}" if x != 0 else f"{0:>9}" for x in per_window))

    # Beat production in N windows?
    prod_per_window = window_results["5/75 (production)"]
    print()
    print("  Delta vs 5/75 production by window:")
    print(f"  {'Config':<24} " + "  ".join(f"{n:>9}" for n, _, _ in REGIME_WINDOWS) + f"  {'wins':>5}")
    print("  " + "-" * 85)
    for fast, slow, label in STABILITY_CONFIGS:
        if label == "5/75 (production)":
            continue
        per_window = window_results[label]
        deltas = [per_window[i] - prod_per_window[i] for i in range(4)]
        wins = sum(1 for d in deltas if d > 0)
        delta_strs = "  ".join(f"{d:>+9,.0f}" for d in deltas)
        print(f"  {label:<24} {delta_strs}  {wins}/4")

    # =====================================================================
    # PHASE 4: Verdict
    # =====================================================================
    print()
    print("=" * 92)
    print("VERDICT")
    print("=" * 92)

    # 3/50 OOS performance
    candidate_50 = oos_results.get((3, 50))
    candidate_45 = oos_results.get((3, 45))
    prod_oos_r = oos_results.get((5, 75))

    if candidate_50 and prod_oos_r:
        oos_delta_50 = candidate_50["live_income"] - prod_oos_r["live_income"]
        print(f"  3/50 OOS lift vs 5/75: ${oos_delta_50:+,.0f}/yr @$100K  ({oos_delta_50*2:+,.0f} @$200K)")
        print(f"  3/50 OOS Sharpe:    {candidate_50['sharpe']:.3f} (vs production {prod_oos_r['sharpe']:.3f})")
        print(f"  3/50 OOS MaxDD:     {candidate_50['max_dd']:.2%} (vs production {prod_oos_r['max_dd']:.2%})")

    # Per-window wins for 3/50
    if "3/50 (candidate)" in window_results:
        per = window_results["3/50 (candidate)"]
        prod_per = window_results["5/75 (production)"]
        wins_50 = sum(1 for i in range(4) if per[i] > prod_per[i])
        print()
        print(f"  3/50 beats 5/75 in {wins_50}/4 regime windows")

    print()
    print("  Pass criteria for shipping 3/50:")
    print("    OOS delta > +$500/yr @$100K        (out-of-sample lift)")
    print("    OOS Sharpe >= production Sharpe    (no risk-adjusted regression)")
    print("    Per-window wins >= 3 of 4          (regime-robust)")
    print()

    # Compute verdict
    if candidate_50 and prod_oos_r:
        c1 = oos_delta_50 > 500
        c2 = candidate_50["sharpe"] >= prod_oos_r["sharpe"]
        wins_50 = sum(1 for i in range(4)
                      if window_results["3/50 (candidate)"][i] > window_results["5/75 (production)"][i])
        c3 = wins_50 >= 3
        verdict = "PASS — ship 3/50" if (c1 and c2 and c3) else "FAIL — hold 5/75"
        print(f"  OOS delta > +$500:   {'PASS' if c1 else 'FAIL'}")
        print(f"  OOS Sharpe >= prod:  {'PASS' if c2 else 'FAIL'}")
        print(f"  Per-window wins:     {'PASS' if c3 else 'FAIL'}")
        print()
        print(f"  VERDICT: {verdict}")

    print("=" * 92)


if __name__ == "__main__":
    main()
