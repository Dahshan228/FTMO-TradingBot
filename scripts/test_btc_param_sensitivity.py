"""BTC bot parameter sensitivity analysis.

Verifies whether the current production config (fast=5, slow=75, atr=2.0x,
size=15%) is at a local peak or happens to be on a ridge with near-equivalent
neighbours.

Grid: MA fast {3, 5, 8, 10} x MA slow {50, 75, 100, 150}
      ATR mult {1.5, 2.0, 2.5, 3.0} x size {0.10, 0.12, 0.15, 0.18}

Walk-forward: 4 non-overlapping sub-windows
  2013-2016 / 2017-2019 / 2020-2022 / 2023-2025

Output: income surface around production config; robustness verdict.

Run: python -m scripts.test_btc_param_sensitivity
"""
from __future__ import annotations

import itertools
import logging

import numpy as np
import pandas as pd
import yfinance as yf

from src.strategies.btc_trend import backtest_btc_trend

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
INITIAL_EQUITY = 100_000.0
LIVE_DEGRADATION = 0.60
TRADER_SPLIT = 0.80
BTC_COSTS = {"cost_round_trip_bps": 10.0, "slippage_bps_per_side": 5.0}
# FTMO swap: -0.072%/day actual (from CLAUDE.md live-divergence finding).
# Effective weekly = -0.072 * 7 * WEDNESDAY_MULT (1.4) ≈ -0.00504 per hold-day.
# Using a simplified per-position-day drag applied after backtest.
BTC_SWAP_DAILY = -0.00072   # -0.072%/day as fraction
BTC_SWAP_HOLDDAY_FRACTION = 0.10  # rough proportion of days-in-position per year (BTC holds ~35% of year)

WINDOWS = [
    ("2013-2016", "2013-01-01", "2016-12-31"),
    ("2017-2019", "2017-01-01", "2019-12-31"),
    ("2020-2022", "2020-01-01", "2022-12-31"),
    ("2023-2025", "2023-01-01", "2025-12-31"),
]

# Production config
PROD = dict(fast=5, slow=75, atr=2.0, size=0.15)

# Sensitivity grid
FAST_MA = [3, 5, 8, 10]
SLOW_MA = [50, 75, 100, 150]
ATR_MULT = [1.5, 2.0, 2.5, 3.0]
SIZES = [0.10, 0.12, 0.15, 0.18]


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------
def fetch_btc() -> pd.DataFrame:
    df = yf.Ticker("BTC-USD").history(start="2012-01-01", interval="1d", auto_adjust=False)
    df = df.reset_index()
    df.columns = [str(c).lower() for c in df.columns]
    if "date" in df.columns:
        df = df.rename(columns={"date": "timestamp"})
    elif "datetime" in df.columns:
        df = df.rename(columns={"datetime": "timestamp"})
    df["timestamp"] = pd.to_datetime(df["timestamp"]).dt.tz_localize(None)
    return df[["timestamp", "open", "high", "low", "close"]].dropna().reset_index(drop=True)


# ---------------------------------------------------------------------------
# Backtest helpers
# ---------------------------------------------------------------------------
def backtest_window(bars_full: pd.DataFrame, start: str, end: str,
                    fast: int, slow: int, atr: float, size: float) -> dict | None:
    mask = (bars_full["timestamp"] >= start) & (bars_full["timestamp"] <= end)
    bars = bars_full[mask].reset_index(drop=True)
    if len(bars) < slow + 30:
        return None
    r = backtest_btc_trend(
        bars, position_size_pct=size,
        fast_window=fast, slow_window=slow, atr_stop_mult=atr,
        cost_round_trip_bps=BTC_COSTS["cost_round_trip_bps"],
        slippage_bps_per_side=BTC_COSTS["slippage_bps_per_side"],
    )
    eq = np.asarray(r["equity_curve"], dtype=float)
    n_years = len(bars) / 365.25

    # Apply swap drag: on each trade day the position is held, apply swap
    # We approximate: use trade list to count hold days then apply drag
    total_hold_days = sum(t["exit_idx"] - t["entry_idx"] for t in r["trades"])
    swap_drag = BTC_SWAP_DAILY * total_hold_days * size  # total swap drag on equity
    eq_with_swap = eq.copy()
    if len(eq_with_swap) > 1:
        eq_with_swap[-1] *= (1 + swap_drag)  # apply as single terminal adjustment (approx)
        eq_with_swap[-1] = max(eq_with_swap[-1], 1e-6)

    total_ret = float(eq_with_swap[-1] - 1)
    cagr = float(eq_with_swap[-1] ** (1 / max(n_years, 1e-9)) - 1) if n_years > 0 else 0.0

    rets = np.diff(eq) / eq[:-1]
    sharpe = float(rets.mean() / rets.std() * np.sqrt(365.25)) if rets.std() > 0 else 0.0
    peak = np.maximum.accumulate(eq)
    max_dd = float(((peak - eq) / peak).max())

    live_income = INITIAL_EQUITY * cagr * LIVE_DEGRADATION * TRADER_SPLIT
    return {
        "cagr": cagr, "sharpe": sharpe, "max_dd": max_dd,
        "n_trades": r["n_trades"], "live_income": live_income,
        "total_ret": total_ret,
    }


def run_full_backtest(bars: pd.DataFrame, fast: int, slow: int, atr: float, size: float) -> dict:
    """Run backtest over full 2013-2025 window and all 4 sub-windows."""
    result = backtest_window(bars, "2013-01-01", "2025-12-31", fast, slow, atr, size)
    if result is None:
        return {}

    window_results = {}
    positive_windows = 0
    for label, start, end in WINDOWS:
        wr = backtest_window(bars, start, end, fast, slow, atr, size)
        if wr is not None:
            window_results[label] = wr
            if wr["cagr"] > 0:
                positive_windows += 1

    result["window_results"] = window_results
    result["positive_windows"] = positive_windows
    result["n_windows"] = len(window_results)
    return result


# ---------------------------------------------------------------------------
# Main sweep
# ---------------------------------------------------------------------------
def main() -> None:
    logger.info("Fetching BTC-USD data...")
    bars = fetch_btc()
    logger.info("Got %d bars (%s to %s)", len(bars),
                bars["timestamp"].iloc[0], bars["timestamp"].iloc[-1])

    rows = []
    grid = list(itertools.product(FAST_MA, SLOW_MA, ATR_MULT, SIZES))
    total = len([g for g in grid if g[0] < g[1]])  # valid combos only

    logger.info("Running %d valid configs...", total)
    count = 0
    for fast, slow, atr, size in grid:
        if fast >= slow:
            continue
        count += 1
        if count % 20 == 0:
            logger.info("  %d/%d...", count, total)
        res = run_full_backtest(bars, fast, slow, atr, size)
        if not res:
            continue
        is_prod = (fast == PROD["fast"] and slow == PROD["slow"]
                   and atr == PROD["atr"] and abs(size - PROD["size"]) < 1e-6)
        rows.append({
            "fast": fast, "slow": slow, "atr": atr, "size": size,
            "is_prod": is_prod,
            "cagr": res["cagr"],
            "sharpe": res["sharpe"],
            "max_dd": res["max_dd"],
            "n_trades": res["n_trades"],
            "live_100k": res["live_income"],
            "live_200k": res["live_income"] * 2,
            "positive_windows": res["positive_windows"],
            "n_windows": res["n_windows"],
            **{f"sharpe_{lbl}": res["window_results"].get(lbl, {}).get("sharpe", float("nan"))
               for lbl, _, _ in WINDOWS},
            **{f"cagr_{lbl}": res["window_results"].get(lbl, {}).get("cagr", float("nan"))
               for lbl, _, _ in WINDOWS},
        })

    df = pd.DataFrame(rows)
    # Only rank FTMO-safe configs (max_dd < 8%, positive in 3+ windows)
    safe = df[(df["max_dd"] < 0.08) & (df["positive_windows"] >= 3)].copy()
    safe = safe.sort_values("live_100k", ascending=False).reset_index(drop=True)
    safe["rank"] = safe.index + 1

    prod_row = safe[safe["is_prod"]]
    prod_rank = int(prod_row["rank"].iloc[0]) if len(prod_row) else None
    prod_income = float(prod_row["live_100k"].iloc[0]) if len(prod_row) else None

    # -----------------------------------------------------------------------
    print("\n" + "=" * 100)
    print("BTC PARAMETER SENSITIVITY — production: fast=5 slow=75 atr=2.0x size=15%")
    print("=" * 100)
    print(f"\nTotal grid configs: {len(df)} | FTMO-safe (DD<8%, 3+pos windows): {len(safe)}")
    if prod_rank:
        print(f"Production config rank: #{prod_rank} of {len(safe)} (income ${prod_income:,.0f}/yr at $100K)")

    print("\nTop 10 configs by live income at $100K:")
    print(f"  {'Rank':>4} {'fast':>4} {'slow':>4} {'atr':>5} {'size':>5} | "
          f"{'income_100k':>11} {'income_200k':>11} | {'Sharpe':>6} {'MaxDD':>6} {'Trades':>6} | "
          f"{'PosWins':>7} | {'PROD?':>5}")
    for _, row in safe.head(10).iterrows():
        flag = "<-- PROD" if row["is_prod"] else ""
        print(
            f"  {int(row['rank']):>4} {int(row['fast']):>4} {int(row['slow']):>4} "
            f"{row['atr']:>4.1f}x {row['size']*100:>4.0f}% | "
            f"${row['live_100k']:>10,.0f} ${row['live_200k']:>10,.0f} | "
            f"{row['sharpe']:>6.2f} {row['max_dd']*100:>5.1f}% {int(row['n_trades']):>6} | "
            f"{int(row['positive_windows'])}/{int(row['n_windows']):>5} | {flag}"
        )

    # Sub-window breakdown for production vs best config
    best_row = safe.iloc[0]
    print(f"\nSub-window comparison — PROD vs BEST (#{1} fast={int(best_row['fast'])}"
          f"/slow={int(best_row['slow'])}/atr={best_row['atr']:.1f}x/size={best_row['size']*100:.0f}%):")
    print(f"  {'Window':>10} | {'PROD CAGR':>9} {'PROD Sharpe':>11} | "
          f"{'BEST CAGR':>9} {'BEST Sharpe':>11} | {'Delta':>8}")
    for lbl, _, _ in WINDOWS:
        pcagr = prod_row[f"cagr_{lbl}"].iloc[0] * 100 if len(prod_row) else float("nan")
        psharpe = prod_row[f"sharpe_{lbl}"].iloc[0] if len(prod_row) else float("nan")
        bcagr = best_row.get(f"cagr_{lbl}", float("nan")) * 100
        bsharpe = best_row.get(f"sharpe_{lbl}", float("nan"))
        delta_sharpe = bsharpe - psharpe
        print(f"  {lbl:>10} | {pcagr:>+8.2f}% {psharpe:>11.2f} | "
              f"{bcagr:>+8.2f}% {bsharpe:>11.2f} | d_sharpe {delta_sharpe:+.2f}")

    # Income surface: vary ONE parameter at a time around production
    print(f"\nSensitivity surface — income at $100K (varying one param at a time from production):")

    def surface_row(param, val, df_=safe):
        mask = (df_["fast"] == PROD["fast"]) & (df_["slow"] == PROD["slow"]) & \
               (df_["atr"] == PROD["atr"]) & (abs(df_["size"] - PROD["size"]) < 1e-6)
        if param == "fast":
            mask = (df_["fast"] == val) & (df_["slow"] == PROD["slow"]) & \
                   (df_["atr"] == PROD["atr"]) & (abs(df_["size"] - PROD["size"]) < 1e-6)
        elif param == "slow":
            mask = (df_["fast"] == PROD["fast"]) & (df_["slow"] == val) & \
                   (df_["atr"] == PROD["atr"]) & (abs(df_["size"] - PROD["size"]) < 1e-6)
        elif param == "atr":
            mask = (df_["fast"] == PROD["fast"]) & (df_["slow"] == PROD["slow"]) & \
                   (df_["atr"] == val) & (abs(df_["size"] - PROD["size"]) < 1e-6)
        elif param == "size":
            mask = (df_["fast"] == PROD["fast"]) & (df_["slow"] == PROD["slow"]) & \
                   (df_["atr"] == PROD["atr"]) & (abs(df_["size"] - val) < 1e-6)
        row = df_[mask]
        return float(row["live_100k"].iloc[0]) if len(row) else float("nan")

    def surface_row_full(param, val):
        mask = (df["fast"] == PROD["fast"]) & (df["slow"] == PROD["slow"]) & \
               (df["atr"] == PROD["atr"]) & (abs(df["size"] - PROD["size"]) < 1e-6)
        if param == "fast":
            mask = (df["fast"] == val) & (df["slow"] == PROD["slow"]) & \
                   (df["atr"] == PROD["atr"]) & (abs(df["size"] - PROD["size"]) < 1e-6)
        elif param == "slow":
            mask = (df["fast"] == PROD["fast"]) & (df["slow"] == val) & \
                   (df["atr"] == PROD["atr"]) & (abs(df["size"] - PROD["size"]) < 1e-6)
        elif param == "atr":
            mask = (df["fast"] == PROD["fast"]) & (df["slow"] == PROD["slow"]) & \
                   (df["atr"] == val) & (abs(df["size"] - PROD["size"]) < 1e-6)
        elif param == "size":
            mask = (df["fast"] == PROD["fast"]) & (df["slow"] == PROD["slow"]) & \
                   (df["atr"] == PROD["atr"]) & (abs(df["size"] - val) < 1e-6)
        row = df[mask]
        return (float(row["live_100k"].iloc[0]) if len(row) else float("nan"),
                float(row["max_dd"].iloc[0]) if len(row) else float("nan"),
                int(row["positive_windows"].iloc[0]) if len(row) else 0)

    prod_full_income = surface_row_full("fast", PROD["fast"])[0]

    print("\n  [fast MA, hold slow=75/atr=2.0/size=15%]")
    for v in FAST_MA:
        inc, dd, pw = surface_row_full("fast", v)
        flag = "<-- PROD" if v == PROD["fast"] else ""
        print(f"    fast={v:>3}: ${inc:>8,.0f}/yr  DD={dd*100:.1f}%  pos_windows={pw}/4  {flag}")

    print("\n  [slow MA, hold fast=5/atr=2.0/size=15%]")
    for v in SLOW_MA:
        inc, dd, pw = surface_row_full("slow", v)
        flag = "<-- PROD" if v == PROD["slow"] else ""
        print(f"    slow={v:>3}: ${inc:>8,.0f}/yr  DD={dd*100:.1f}%  pos_windows={pw}/4  {flag}")

    print("\n  [ATR mult, hold fast=5/slow=75/size=15%]")
    for v in ATR_MULT:
        inc, dd, pw = surface_row_full("atr", v)
        flag = "<-- PROD" if v == PROD["atr"] else ""
        print(f"    atr={v:.1f}x: ${inc:>8,.0f}/yr  DD={dd*100:.1f}%  pos_windows={pw}/4  {flag}")

    print("\n  [size, hold fast=5/slow=75/atr=2.0]")
    for v in SIZES:
        inc, dd, pw = surface_row_full("size", v)
        flag = "<-- PROD" if abs(v - PROD["size"]) < 1e-6 else ""
        print(f"    size={v*100:.0f}%: ${inc:>8,.0f}/yr  DD={dd*100:.1f}%  pos_windows={pw}/4  {flag}")

    # Verdict
    print("\n" + "=" * 100)
    print("BTC SENSITIVITY VERDICT")
    print("=" * 100)
    if prod_rank is None:
        print("Production config did NOT pass the FTMO-safe filter (DD<8%, 3+positive windows).")
    else:
        total_safe = len(safe)
        pct = prod_rank / total_safe
        if pct <= 0.10:
            status = "NEAR-PEAK"
        elif pct <= 0.25:
            status = "ROBUST (top quartile)"
        else:
            status = "CHECK — not top quartile"

        top_income = safe.iloc[0]["live_100k"]
        income_gap = top_income - prod_income
        print(f"  Production rank: #{prod_rank} / {total_safe} safe configs -> {status}")
        print(f"  Income gap to best: ${income_gap:,.0f}/yr at $100K (${income_gap*2:,.0f}/yr at $200K)")
        if income_gap > 200:
            print(f"  Best config: fast={int(best_row['fast'])} slow={int(best_row['slow'])} "
                  f"atr={best_row['atr']:.1f}x size={best_row['size']*100:.0f}%")
            print(f"  -> PASSES acceptance bar (>${200}/yr lift). Recommend further validation.")
        else:
            print(f"  Income gap <$200/yr — production config is at or near peak. NO CHANGE.")


if __name__ == "__main__":
    main()
