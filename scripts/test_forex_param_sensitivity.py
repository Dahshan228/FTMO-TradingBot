"""Forex per-pair parameter sensitivity analysis.

Verifies whether current production configs are at local peaks or on slopes.

Production configs:
  GBPJPY: fast=5, slow=20, atr=2.0x, size=10%
  USDJPY: fast=5, slow=20, atr=2.0x, size=10%
  CHFJPY: fast=10, slow=30, atr=3.0x, size=10%

Grids:
  GBPJPY: fast in {3,5,8} x slow in {15,20,25,30} x atr in {1.5,2.0,2.5,3.0}
  USDJPY: same as GBPJPY
  CHFJPY: fast in {5,8,10,12} x slow in {25,30,40,50} x atr in {2.0,2.5,3.0,3.5}
  size fixed at 10% (production) for each pair

Walk-forward: 4 non-overlapping sub-windows (same as btc script).

Swap credit applied per-pair:
  GBPJPY/USDJPY: +0.005%/day (positive carry)
  CHFJPY: 0.0%/day (approximately neutral)

Run: python -m scripts.test_forex_param_sensitivity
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

INITIAL_EQUITY = 100_000.0
LIVE_DEGRADATION = 0.60
TRADER_SPLIT = 0.80
FOREX_COSTS = {"cost_round_trip_bps": 2.0, "slippage_bps_per_side": 0.5}

# Swap per hold-day (positive = credit)
SWAP_DAILY = {
    "GBPJPY=X": +0.00005,
    "USDJPY=X": +0.00005,
    "CHFJPY=X": 0.0,
}
WEDNESDAY_MULT = 1.4  # bakes in Weds triple-swap averaged across week

WINDOWS = [
    ("2013-2016", "2013-01-01", "2016-12-31"),
    ("2017-2019", "2017-01-01", "2019-12-31"),
    ("2020-2022", "2020-01-01", "2022-12-31"),
    ("2023-2025", "2023-01-01", "2025-12-31"),
]

# Per-pair grids
PAIR_CONFIGS = {
    "GBPJPY=X": {
        "prod": dict(fast=5, slow=20, atr=2.0, size=0.10),
        "fast_grid": [3, 5, 8],
        "slow_grid": [15, 20, 25, 30],
        "atr_grid": [1.5, 2.0, 2.5, 3.0],
        "sizes": [0.10],  # size is fixed per FTMO exposure cap
    },
    "USDJPY=X": {
        "prod": dict(fast=5, slow=20, atr=2.0, size=0.10),
        "fast_grid": [3, 5, 8],
        "slow_grid": [15, 20, 25, 30],
        "atr_grid": [1.5, 2.0, 2.5, 3.0],
        "sizes": [0.10],
    },
    "CHFJPY=X": {
        "prod": dict(fast=10, slow=30, atr=3.0, size=0.10),
        "fast_grid": [5, 8, 10, 12],
        "slow_grid": [25, 30, 40, 50],
        "atr_grid": [2.0, 2.5, 3.0, 3.5],
        "sizes": [0.10],
    },
}


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------
def fetch_pair(symbol: str) -> pd.DataFrame:
    df = yf.Ticker(symbol).history(start="2012-01-01", interval="1d", auto_adjust=False)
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
def backtest_with_swap(bars: pd.DataFrame, symbol: str,
                       fast: int, slow: int, atr: float, size: float) -> dict | None:
    r = backtest_btc_trend(
        bars, position_size_pct=size,
        fast_window=fast, slow_window=slow, atr_stop_mult=atr,
        cost_round_trip_bps=FOREX_COSTS["cost_round_trip_bps"],
        slippage_bps_per_side=FOREX_COSTS["slippage_bps_per_side"],
    )
    eq = np.asarray(r["equity_curve"], dtype=float)
    if len(eq) < 2:
        return None

    from src.strategies.btc_trend import golden_cross_signals
    sig = golden_cross_signals(bars, fast, slow).fillna(0).astype(int).values[:len(eq) - 1]
    swap_per_day = SWAP_DAILY.get(symbol, 0.0) * WEDNESDAY_MULT
    rets = np.diff(eq) / eq[:-1]
    swap_adj = sig * swap_per_day * size
    rets_adj = rets + swap_adj[:len(rets)]

    n_years = len(bars) / 252
    eq_adj = np.cumprod(1 + rets_adj)
    cagr = float(eq_adj[-1] ** (1 / max(n_years, 1e-9)) - 1) if n_years > 0 else 0.0
    sharpe = float(rets.mean() / rets.std() * np.sqrt(252)) if rets.std() > 0 else 0.0
    peak = np.maximum.accumulate(eq)
    max_dd = float(((peak - eq) / peak).max())
    live_income = INITIAL_EQUITY * cagr * LIVE_DEGRADATION * TRADER_SPLIT
    return {
        "cagr": cagr, "sharpe": sharpe, "max_dd": max_dd,
        "n_trades": r["n_trades"], "live_income": live_income,
    }


def window_backtest(bars_full: pd.DataFrame, symbol: str, start: str, end: str,
                    fast: int, slow: int, atr: float, size: float) -> dict | None:
    mask = (bars_full["timestamp"] >= start) & (bars_full["timestamp"] <= end)
    bars = bars_full[mask].reset_index(drop=True)
    if len(bars) < slow + 30:
        return None
    return backtest_with_swap(bars, symbol, fast, slow, atr, size)


def run_grid_pair(symbol: str, bars: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    prod = cfg["prod"]
    rows = []
    grid = list(itertools.product(cfg["fast_grid"], cfg["slow_grid"],
                                  cfg["atr_grid"], cfg["sizes"]))
    for fast, slow, atr, size in grid:
        if fast >= slow:
            continue
        full = backtest_with_swap(bars, symbol, fast, slow, atr, size)
        if full is None:
            continue
        # Window breakdown
        positive_windows = 0
        window_sharpes = {}
        window_cagrs = {}
        for lbl, start, end in WINDOWS:
            wr = window_backtest(bars, symbol, start, end, fast, slow, atr, size)
            if wr is not None:
                window_sharpes[lbl] = wr["sharpe"]
                window_cagrs[lbl] = wr["cagr"]
                if wr["cagr"] > 0:
                    positive_windows += 1

        is_prod = (fast == prod["fast"] and slow == prod["slow"]
                   and atr == prod["atr"] and abs(size - prod["size"]) < 1e-6)
        row = {
            "symbol": symbol,
            "fast": fast, "slow": slow, "atr": atr, "size": size,
            "is_prod": is_prod,
            "cagr": full["cagr"],
            "sharpe": full["sharpe"],
            "max_dd": full["max_dd"],
            "n_trades": full["n_trades"],
            "live_100k": full["live_income"],
            "positive_windows": positive_windows,
        }
        for lbl, _, _ in WINDOWS:
            row[f"sharpe_{lbl}"] = window_sharpes.get(lbl, float("nan"))
            row[f"cagr_{lbl}"] = window_cagrs.get(lbl, float("nan"))
        rows.append(row)

    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main() -> None:
    print("\n" + "=" * 100)
    print("FOREX PARAMETER SENSITIVITY ANALYSIS")
    print("Production: GBPJPY 5/20/2x | USDJPY 5/20/2x | CHFJPY 10/30/3x | all 10% size")
    print("=" * 100)

    summary_rows = []

    for symbol, cfg in PAIR_CONFIGS.items():
        pair_name = symbol.replace("=X", "")
        logger.info("Sweeping %s...", symbol)
        bars = fetch_pair(symbol)
        logger.info("  %d bars (%s to %s)", len(bars),
                    bars["timestamp"].iloc[0], bars["timestamp"].iloc[-1])

        df = run_grid_pair(symbol, bars, cfg)
        prod = cfg["prod"]

        # FTMO-safe filter: max_dd < 5% (forex at 10% sizing should be tighter)
        safe = df[(df["max_dd"] < 0.05) & (df["positive_windows"] >= 3)].copy()
        safe = safe.sort_values("live_100k", ascending=False).reset_index(drop=True)
        safe["rank"] = safe.index + 1

        prod_rows = safe[safe["is_prod"]]
        prod_rank = int(prod_rows["rank"].iloc[0]) if len(prod_rows) else None
        prod_income = float(prod_rows["live_100k"].iloc[0]) if len(prod_rows) else None

        print(f"\n--- {pair_name} (production: fast={prod['fast']} slow={prod['slow']} "
              f"atr={prod['atr']:.1f}x size={prod['size']*100:.0f}%) ---")
        print(f"  Grid configs: {len(df)} | FTMO-safe (DD<5%, 3+pos windows): {len(safe)}")
        if prod_rank:
            print(f"  Production rank: #{prod_rank} / {len(safe)}")

        print(f"\n  Top 8 configs:")
        print(f"  {'Rank':>4} {'fast':>4} {'slow':>4} {'atr':>5} | "
              f"{'income_100k':>11} {'income_200k':>11} | {'Sharpe':>6} {'MaxDD':>5} | "
              f"{'PosWins':>7} | {'PROD?':>5}")
        for _, row in safe.head(8).iterrows():
            flag = "<-- PROD" if row["is_prod"] else ""
            print(
                f"  {int(row['rank']):>4} {int(row['fast']):>4} {int(row['slow']):>4} "
                f"{row['atr']:>4.1f}x | "
                f"${row['live_100k']:>10,.0f} ${row['live_100k']*2:>10,.0f} | "
                f"{row['sharpe']:>6.2f} {row['max_dd']*100:>4.1f}% | "
                f"{int(row['positive_windows'])}/{4} | {flag}"
            )

        # Income surface — vary one param at a time
        print(f"\n  Income surface (vary one param, fix others at production):")

        def get_income(f, s, a, sz=0.10, df_=df):
            mask = ((df_["fast"] == f) & (df_["slow"] == s) &
                    (df_["atr"] == a) & (abs(df_["size"] - sz) < 1e-6))
            row = df_[mask]
            if len(row) == 0:
                return float("nan"), float("nan"), 0
            return (float(row["live_100k"].iloc[0]),
                    float(row["max_dd"].iloc[0]),
                    int(row["positive_windows"].iloc[0]))

        pf, ps, pa, pz = prod["fast"], prod["slow"], prod["atr"], prod["size"]

        print(f"\n  [fast MA, fixing slow={ps}/atr={pa}/size={pz*100:.0f}%]")
        for v in cfg["fast_grid"]:
            if v >= ps:
                continue
            inc, dd, pw = get_income(v, ps, pa, pz)
            flag = "<-- PROD" if v == pf else ""
            print(f"    fast={v:>3}: ${inc:>7,.0f}/yr  DD={dd*100:.1f}%  pos_wins={pw}/4  {flag}")

        print(f"\n  [slow MA, fixing fast={pf}/atr={pa}/size={pz*100:.0f}%]")
        for v in cfg["slow_grid"]:
            if v <= pf:
                continue
            inc, dd, pw = get_income(pf, v, pa, pz)
            flag = "<-- PROD" if v == ps else ""
            print(f"    slow={v:>3}: ${inc:>7,.0f}/yr  DD={dd*100:.1f}%  pos_wins={pw}/4  {flag}")

        print(f"\n  [ATR mult, fixing fast={pf}/slow={ps}/size={pz*100:.0f}%]")
        for v in cfg["atr_grid"]:
            inc, dd, pw = get_income(pf, ps, v, pz)
            flag = "<-- PROD" if v == pa else ""
            print(f"    atr={v:.1f}x: ${inc:>7,.0f}/yr  DD={dd*100:.1f}%  pos_wins={pw}/4  {flag}")

        # Verdict per pair
        if prod_rank and len(safe) > 0:
            best_income = float(safe.iloc[0]["live_100k"])
            income_gap = best_income - prod_income
            pct_rank = prod_rank / len(safe)
            if pct_rank <= 0.10:
                status = "NEAR-PEAK"
            elif pct_rank <= 0.25:
                status = "ROBUST (top quartile)"
            else:
                status = "CHECK"
            print(f"\n  Verdict: {status} | income gap to best: ${income_gap:,.0f}/yr")
            summary_rows.append({
                "pair": pair_name,
                "prod_rank": prod_rank,
                "total_safe": len(safe),
                "prod_income_100k": prod_income,
                "best_income_100k": best_income,
                "income_gap": income_gap,
                "status": status,
            })
        else:
            print(f"\n  Verdict: production config NOT in safe set — investigate!")
            summary_rows.append({
                "pair": pair_name,
                "prod_rank": None,
                "total_safe": len(safe),
                "prod_income_100k": None,
                "best_income_100k": float(safe.iloc[0]["live_100k"]) if len(safe) else float("nan"),
                "income_gap": float("nan"),
                "status": "NOT-SAFE",
            })

    print("\n" + "=" * 100)
    print("FOREX SENSITIVITY SUMMARY")
    print("=" * 100)
    print(f"  {'Pair':>8} | {'Rank':>8} | {'Prod $100K':>10} | {'Best $100K':>10} | "
          f"{'Gap':>8} | {'Status':>20}")
    total_potential_lift = 0.0
    for r in summary_rows:
        gap = r["income_gap"] if r["income_gap"] == r["income_gap"] else 0  # nan check
        if gap > 200:
            total_potential_lift += gap
        print(f"  {r['pair']:>8} | "
              f"#{r['prod_rank'] or '-':>7} | "
              f"${r['prod_income_100k'] or 0:>9,.0f} | "
              f"${r['best_income_100k']:>9,.0f} | "
              f"${gap:>7,.0f} | {r['status']:>20}")
    if total_potential_lift > 0:
        print(f"\n  Total potential lift (gaps > $200): ${total_potential_lift:,.0f}/yr at $100K")
        print(f"  = ${total_potential_lift*2:,.0f}/yr at $200K")
    else:
        print("\n  No gaps exceed $200/yr — forex configs confirmed at local peaks.")


if __name__ == "__main__":
    main()
