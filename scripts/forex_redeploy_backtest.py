"""Forex redeployment scenario backtest.

Question: forex bot earns ~1% CAGR. Should we drop it and redeploy the 15%
exposure budget into BTC, keep both, or change the forex sizing?

Tests sizing variants on BTC and forex while holding all strategy configs
(MA windows, ATR mults) at current production values. Equity bot is held
fixed at its actual fold_metrics.json output (can't trivially rescale
without re-running the model backtest at a different max_position_pct).

Scenarios:
  PROD            BTC 12% + forex 5x3 = 27%   (current)
  NO_FX           BTC 12%, no forex
  NO_FX_BTC15     BTC 15%, no forex            (modest bump)
  NO_FX_BTC18     BTC 18%, no forex            (full transplant of half forex's 15%)
  NO_FX_BTC20     BTC 20%, no forex            (sanity check tail risk)
  NO_FX_BTC27     BTC 27%, no forex            (extreme: BTC absorbs ALL freed budget)
  KEEP_FX_BTC15   BTC 15% + forex 5x3 = 30%   (bump BTC, keep forex hedge)
  FX_DOUBLED      BTC 12% + forex 10x3 = 42%  (would need exposure cap > 72%)

For each: CAGR (gross + live), Sharpe, max DD, worst day, FTMO clips, hedge
behaviour in 2022 (forex's signature year), and per-year breakdown.

Run:  python -m scripts.forex_redeploy_backtest
"""
from __future__ import annotations

import json
import logging
from pathlib import Path

import numpy as np
import pandas as pd
import yfinance as yf

from src.strategies.btc_trend import backtest_btc_trend

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)

INITIAL_EQUITY = 100_000.0
LIVE_DEGRADATION = 0.60
TRADER_SPLIT = 0.80
FTMO_DAILY_LOSS_PCT = 0.05
FTMO_OVERALL_LOSS_PCT = 0.10
START_YEAR = 2015

BTC_COSTS = {"cost_round_trip_bps": 10.0, "slippage_bps_per_side": 5.0}
FOREX_COSTS = {"cost_round_trip_bps": 2.0, "slippage_bps_per_side": 0.5}

# Production strategy configs (windows + ATR mults frozen)
BTC_STRAT = {"fast": 5, "slow": 75, "atr_mult": 2.0}
FOREX_PAIRS = [
    {"name": "GBPJPY", "yf": "GBPJPY=X", "fast": 5,  "slow": 20, "atr_mult": 2.0},
    {"name": "USDJPY", "yf": "USDJPY=X", "fast": 5,  "slow": 20, "atr_mult": 2.0},
    {"name": "GBPUSD", "yf": "GBPUSD=X", "fast": 20, "slow": 75, "atr_mult": 2.0},
]

EQUITY_FOLD_METRICS_PATH = Path("models_gspc_full_kelly/fold_metrics.json")


# --------------------------------------------------------------------------
# Data + helper backtest runners
# --------------------------------------------------------------------------


def fetch(symbol: str, start: str = "2013-01-01") -> pd.DataFrame:
    df = yf.Ticker(symbol).history(start=start, interval="1d", auto_adjust=False)
    df = df.reset_index()
    df.columns = [str(c).lower() for c in df.columns]
    if "date" in df.columns:
        df = df.rename(columns={"date": "timestamp"})
    elif "datetime" in df.columns:
        df = df.rename(columns={"datetime": "timestamp"})
    df["timestamp"] = pd.to_datetime(df["timestamp"]).dt.tz_localize(None)
    return df[["timestamp", "open", "high", "low", "close"]].dropna().reset_index(drop=True)


def run_btc(size_pct: float) -> pd.Series:
    """BTC daily-return series at the given size, all other params at production."""
    bars = fetch("BTC-USD")
    r = backtest_btc_trend(
        bars,
        position_size_pct=size_pct,
        fast_window=BTC_STRAT["fast"],
        slow_window=BTC_STRAT["slow"],
        atr_stop_mult=BTC_STRAT["atr_mult"],
        cost_round_trip_bps=BTC_COSTS["cost_round_trip_bps"],
        slippage_bps_per_side=BTC_COSTS["slippage_bps_per_side"],
    )
    eq = np.asarray(r["equity_curve"], dtype=float)
    if len(eq) < 2:
        return pd.Series(dtype=float)
    rets = np.diff(eq) / eq[:-1]
    dates = pd.DatetimeIndex(bars["timestamp"])[: len(rets)]
    return pd.Series(rets, index=dates)


def run_forex(size_pct_per_pair: float) -> pd.Series:
    """Sum daily returns across the 3 production forex pairs at given per-pair size.

    size_pct_per_pair = 0 disables forex entirely (returns a zero series).
    """
    if size_pct_per_pair <= 0:
        return pd.Series(dtype=float)
    pair_rets = []
    for cfg in FOREX_PAIRS:
        bars = fetch(cfg["yf"])
        r = backtest_btc_trend(
            bars,
            position_size_pct=size_pct_per_pair,
            fast_window=cfg["fast"],
            slow_window=cfg["slow"],
            atr_stop_mult=cfg["atr_mult"],
            cost_round_trip_bps=FOREX_COSTS["cost_round_trip_bps"],
            slippage_bps_per_side=FOREX_COSTS["slippage_bps_per_side"],
        )
        eq = np.asarray(r["equity_curve"], dtype=float)
        if len(eq) < 2:
            continue
        rets = np.diff(eq) / eq[:-1]
        dates = pd.DatetimeIndex(bars["timestamp"])[: len(rets)]
        pair_rets.append(pd.Series(rets, index=dates))
    if not pair_rets:
        return pd.Series(dtype=float)
    idx = sorted(set().union(*[r.index for r in pair_rets]))
    aligned = pd.DataFrame({i: r.reindex(idx).fillna(0.0) for i, r in enumerate(pair_rets)})
    return aligned.sum(axis=1)


def equity_daily_returns(cal: pd.DatetimeIndex) -> pd.Series:
    """Spread cached fold_metrics annual returns uniformly across each year."""
    folds = json.loads(EQUITY_FOLD_METRICS_PATH.read_text())
    annual = {int(f["test_year"]): float(f["net_return"]) for f in folds}
    rets = pd.Series(0.0, index=cal)
    for year, ann in annual.items():
        mask = cal.year == year
        n = int(mask.sum())
        if n == 0:
            continue
        if 1 + ann <= 0:
            daily = -1.0
        else:
            daily = (1.0 + ann) ** (1.0 / n) - 1.0
        rets.loc[mask] = daily
    return rets


# --------------------------------------------------------------------------
# Combined sim with FTMO checks
# --------------------------------------------------------------------------


def simulate(btc: pd.Series, forex: pd.Series, equity: pd.Series) -> dict:
    """Day-by-day combined equity walk with FTMO daily clip + 10% halt."""
    if forex.empty:
        forex = pd.Series(0.0, index=btc.index)
    idx = sorted(set(btc.index) | set(forex.index) | set(equity.index))
    df = pd.DataFrame({
        "btc": btc.reindex(idx).fillna(0.0),
        "forex": forex.reindex(idx).fillna(0.0),
        "equity_bot": equity.reindex(idx).fillna(0.0),
    })
    df = df[df.index.year >= START_YEAR]
    df["combined_raw"] = df.sum(axis=1)
    df["combined"] = df["combined_raw"].clip(lower=-FTMO_DAILY_LOSS_PCT)
    df["clipped"] = df["combined_raw"] < -FTMO_DAILY_LOSS_PCT

    eq_val = INITIAL_EQUITY
    floor = INITIAL_EQUITY * (1 - FTMO_OVERALL_LOSS_PCT)
    halt = None
    curve = []
    for date, row in df.iterrows():
        if halt is not None:
            curve.append(eq_val)
            continue
        eq_val *= (1 + row["combined"])
        if eq_val < floor:
            halt = date
        curve.append(eq_val)
    df["equity"] = curve

    df["year"] = df.index.year
    yearly = df.groupby("year", group_keys=False).apply(
        lambda g: (1 + g["combined"]).prod() - 1, include_groups=False,
    )
    yearly_dd = df.groupby("year", group_keys=False).apply(
        lambda g: ((g["equity"] / g["equity"].cummax()) - 1).min(),
        include_groups=False,
    )

    n_years = len(df) / 365.25
    cagr = (eq_val / INITIAL_EQUITY) ** (1 / max(n_years, 1e-9)) - 1
    sharpe = (df["combined"].mean() / df["combined"].std() * np.sqrt(252)
              if df["combined"].std() > 0 else 0.0)
    peak = df["equity"].cummax()
    max_dd = float(((peak - df["equity"]) / peak).max())
    worst_day = float(df["combined"].min())
    n_clipped = int(df["clipped"].sum())

    return {
        "yearly": yearly,
        "yearly_dd": yearly_dd,
        "final_equity": eq_val,
        "cagr_gross": cagr,
        "sharpe": sharpe,
        "max_dd": max_dd,
        "worst_day": worst_day,
        "n_clipped": n_clipped,
        "halt": halt,
        "df": df,
    }


# --------------------------------------------------------------------------
# Scenario definitions
# --------------------------------------------------------------------------


SCENARIOS = [
    {"name": "PROD",          "btc": 0.12, "fx": 0.05, "max_combined": 0.57,
     "desc": "Current production"},
    {"name": "NO_FX",         "btc": 0.12, "fx": 0.00, "max_combined": 0.42,
     "desc": "Drop forex, no replacement"},
    {"name": "NO_FX_BTC15",   "btc": 0.15, "fx": 0.00, "max_combined": 0.45,
     "desc": "Drop forex, BTC 12 -> 15%"},
    {"name": "NO_FX_BTC18",   "btc": 0.18, "fx": 0.00, "max_combined": 0.48,
     "desc": "Drop forex, BTC 12 -> 18%"},
    {"name": "KEEP_FX_BTC15", "btc": 0.15, "fx": 0.05, "max_combined": 0.60,
     "desc": "Keep forex, bump BTC 12 -> 15%"},
    {"name": "FX_DOUBLED",    "btc": 0.12, "fx": 0.10, "max_combined": 0.72,
     "desc": "Double forex 5 -> 10% (cap 75%)"},
    {"name": "FX_DBL_BTC15",  "btc": 0.15, "fx": 0.10, "max_combined": 0.75,
     "desc": "Double forex AND BTC 15% (cap 75%)"},
    {"name": "FX_BUMP_BTC15", "btc": 0.15, "fx": 0.07, "max_combined": 0.66,
     "desc": "Forex 7% + BTC 15% (cap 70% — moderate dual bump)"},
    {"name": "FX_DBL_BTC18",  "btc": 0.18, "fx": 0.10, "max_combined": 0.78,
     "desc": "Double forex AND BTC 18% (cap 80%)"},
]


# Estimated annualized swap-fee adjustments (decimal % per year on account).
# FTMO swap rates per public schedules + 175d/yr BTC, 125d/yr per FX pair,
# 250d/yr equity hold averages. Wed triple-swap effect blended in. Equity
# bot's swap drag is the same across all scenarios (held fixed at 30% cap)
# and is implicitly absorbed by the 60% live multiplier already (the
# multiplier was calibrated on equity+BTC live data including swap).
# So we only model the DIFFERENTIAL swap impact relative to PROD.
def swap_adjustment_pct(btc_size: float, fx_size: float) -> float:
    """Differential annual swap impact vs PROD (BTC=0.12, fx=0.05).

    BTC swap is -0.072%/day on position (live measured 2026-05-08+; was
    -0.015%/day in pre-2026-05-09 versions of this script — 5x understated,
    fixed 2026-05-15). Forex blended is ~+0.005%/day (USDJPY/GBPJPY positive
    carry partly offset by small costs on the JPY-cross). Days/yr in position:
    BTC ~175, forex per pair ~125. With 3 forex pairs and adjusting for
    triple-Wed (1.4x effective).
    """
    btc_drag = -0.00072 * 175 * btc_size           # -0.072%/day * days * size
    fx_carry = +0.00005 * 125 * 3 * fx_size * 1.4  # 3 pairs, Wed mult
    prod_btc = -0.00072 * 175 * 0.12
    prod_fx  = +0.00005 * 125 * 3 * 0.05 * 1.4
    return (btc_drag + fx_carry) - (prod_btc + prod_fx)


def main() -> None:
    logger.info("Pre-computing per-size backtests (cached across scenarios)...")
    btc_sizes = sorted({s["btc"] for s in SCENARIOS})
    fx_sizes = sorted({s["fx"] for s in SCENARIOS if s["fx"] > 0})
    btc_cache = {sz: run_btc(sz) for sz in btc_sizes}
    fx_cache = {sz: run_forex(sz) for sz in fx_sizes}
    fx_cache[0.0] = pd.Series(dtype=float)
    logger.info("Backtests complete. Building scenario sims...")

    cal_idx = sorted(set().union(*[s.index for s in btc_cache.values()],
                                  *[s.index for s in fx_cache.values() if not s.empty]))
    cal = pd.DatetimeIndex(cal_idx)
    equity_daily = equity_daily_returns(cal)

    results = []
    sims = {}
    for s in SCENARIOS:
        sim = simulate(btc_cache[s["btc"]], fx_cache[s["fx"]], equity_daily)
        sims[s["name"]] = sim
        cagr_g = sim["cagr_gross"]
        swap_adj = swap_adjustment_pct(s["btc"], s["fx"])
        cagr_g_swap = cagr_g + swap_adj
        cagr_l = cagr_g_swap * LIVE_DEGRADATION
        annual_l = INITIAL_EQUITY * cagr_l * TRADER_SPLIT
        median_l = (
            INITIAL_EQUITY * float(sim["yearly"].median())
            * LIVE_DEGRADATION * TRADER_SPLIT
        )
        # 2022 is the canonical "forex hedge" year
        ret_2022 = float(sim["yearly"].get(2022, float("nan")))
        # 2017 is the canonical "BTC bull" year — bigger BTC should pop here
        ret_2017 = float(sim["yearly"].get(2017, float("nan")))
        worst_year = float(sim["yearly"].min())
        worst_year_idx = int(sim["yearly"].idxmin())
        results.append({
            "Scenario":        s["name"],
            "BTC%":            f"{s['btc']*100:.0f}",
            "FX%/pair":        f"{s['fx']*100:.0f}",
            "MaxComb%":        f"{s['max_combined']*100:.0f}",
            "CAGR_gross":      f"{cagr_g*100:+.2f}%",
            "Swap_adj":        f"{swap_adj*100:+.2f}%",
            "CAGR_live":       f"{cagr_l*100:+.2f}%",
            "Annual$_live":    f"${annual_l:>7,.0f}",
            "Median$_live":    f"${median_l:>7,.0f}",
            "Sharpe":          f"{sim['sharpe']:.2f}",
            "MaxDD":           f"{sim['max_dd']*100:.2f}%",
            "WorstDay":        f"{sim['worst_day']*100:+.2f}%",
            "WorstYear":       f"{worst_year*100:+.2f}% ({worst_year_idx})",
            "2022_hedge":      f"{ret_2022*100:+.2f}%",
            "2017_BTCbull":    f"{ret_2017*100:+.2f}%",
            "FTMOclips":       sim["n_clipped"],
            "ProfitYrs":       f"{int((sim['yearly']>0).sum())}/{len(sim['yearly'])}",
            "Halt":            "YES" if sim["halt"] else "no",
        })

    print("\n" + "=" * 180)
    print(f"FOREX REDEPLOYMENT SCENARIO COMPARISON  (2015-2025, $100K, FTMO)")
    print("=" * 180)
    df = pd.DataFrame(results)
    print(df.to_string(index=False))
    print()

    # Per-year breakdown
    print("=" * 180)
    print("PER-YEAR COMBINED RETURNS (gross %)")
    print("=" * 180)
    yearly_table = {}
    for s in SCENARIOS:
        for year, ret in sims[s["name"]]["yearly"].items():
            yearly_table.setdefault(int(year), {})[s["name"]] = f"{ret*100:+6.2f}"
    yearly_df = pd.DataFrame.from_dict(yearly_table, orient="index").sort_index()
    yearly_df = yearly_df[[s["name"] for s in SCENARIOS]]
    print(yearly_df.to_string())
    print()

    # Per-year max DD breakdown
    print("=" * 180)
    print("PER-YEAR MAX DRAWDOWN (%)")
    print("=" * 180)
    dd_table = {}
    for s in SCENARIOS:
        for year, dd in sims[s["name"]]["yearly_dd"].items():
            dd_table.setdefault(int(year), {})[s["name"]] = f"{dd*100:6.2f}"
    dd_df = pd.DataFrame.from_dict(dd_table, orient="index").sort_index()
    dd_df = dd_df[[s["name"] for s in SCENARIOS]]
    print(dd_df.to_string())
    print()


if __name__ == "__main__":
    main()
