"""Oil trend-following sweep — research output, NOT deployment.

Tests whether a golden-cross trend-follow bot on crude oil (CL=F) has
positive expectancy when run alongside the existing 3-bot stack. Modeled on
forex_param_sweep — same MA/ATR grid, FTMO-safe DD filter.

Critical adjustments vs forex/BTC:
- CFD roll/contango drag: -3%/yr structural cost on continuous CFDs
- FTMO swap: oil swaps are negative both directions (~$15-25/lot/day),
  modeled at ~-0.025%/day on position notional
- COVID negative-price day (2020-04-20): excluded as regime-anomalous

Output: per-config metrics + correlation to BTC and S&P + verdict.

Run: python -m scripts.oil_trend_sweep
"""
from __future__ import annotations

import logging
import numpy as np
import pandas as pd
import yfinance as yf

from src.strategies.btc_trend import backtest_btc_trend, golden_cross_signals

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)

INITIAL_EQUITY = 100_000.0

# CFD roll cost + FTMO swap, applied as gross CAGR drag
OIL_STRUCTURAL_DRAG_PCT_PER_YEAR = 0.03 + 0.025 * 0.40  # roll + swap-on-position

OIL_COSTS = {"cost_round_trip_bps": 4.0, "slippage_bps_per_side": 1.5}

# Reuse BTC's golden-cross machinery, sweep MA windows + ATR multipliers
SWEEP_GRID = [
    (5, 20), (5, 50), (5, 75), (10, 50), (10, 75),
    (20, 50), (20, 75), (20, 100), (30, 100), (30, 150),
    (50, 150), (50, 200),
]
ATR_MULTS = [2.0, 3.0, 4.0]
SIZES = [0.05, 0.075, 0.10]


def fetch_oil(start: str = "2013-01-01") -> pd.DataFrame:
    df = yf.Ticker("CL=F").history(start=start, interval="1d", auto_adjust=False)
    df = df.reset_index()
    df.columns = [str(c).lower() for c in df.columns]
    if "date" in df.columns:
        df = df.rename(columns={"date": "timestamp"})
    elif "datetime" in df.columns:
        df = df.rename(columns={"datetime": "timestamp"})
    df["timestamp"] = pd.to_datetime(df["timestamp"]).dt.tz_localize(None)
    # Exclude April 2020 — negative-price regime was operationally untradeable
    df = df[~((df["timestamp"].dt.year == 2020) & (df["timestamp"].dt.month == 4))]
    return df[["timestamp", "open", "high", "low", "close"]].dropna().reset_index(drop=True)


def fetch_btc(start: str = "2013-01-01") -> pd.Series:
    df = yf.Ticker("BTC-USD").history(start=start, interval="1d", auto_adjust=False)
    df = df.reset_index()
    df.columns = [str(c).lower() for c in df.columns]
    if "date" in df.columns:
        df = df.rename(columns={"date": "timestamp"})
    df["timestamp"] = pd.to_datetime(df["timestamp"]).dt.tz_localize(None)
    df = df[["timestamp", "close"]].dropna()
    return df.set_index("timestamp")["close"].pct_change().dropna()


def fetch_spy(start: str = "2013-01-01") -> pd.Series:
    df = yf.Ticker("^GSPC").history(start=start, interval="1d", auto_adjust=False)
    df = df.reset_index()
    df.columns = [str(c).lower() for c in df.columns]
    if "date" in df.columns:
        df = df.rename(columns={"date": "timestamp"})
    df["timestamp"] = pd.to_datetime(df["timestamp"]).dt.tz_localize(None)
    df = df[["timestamp", "close"]].dropna()
    return df.set_index("timestamp")["close"].pct_change().dropna()


def run_one(bars: pd.DataFrame, fast: int, slow: int, atr_mult: float, size: float) -> dict:
    r = backtest_btc_trend(
        bars, position_size_pct=size, fast_window=fast, slow_window=slow,
        atr_stop_mult=atr_mult,
        cost_round_trip_bps=OIL_COSTS["cost_round_trip_bps"],
        slippage_bps_per_side=OIL_COSTS["slippage_bps_per_side"],
    )
    eq = np.asarray(r["equity_curve"], dtype=float)
    if len(eq) < 2:
        return None
    rets = pd.Series(np.diff(eq) / eq[:-1],
                     index=pd.DatetimeIndex(bars["timestamp"])[: len(eq) - 1])
    n_years = len(rets) / 252
    cagr_gross = (eq[-1] / eq[0]) ** (1 / max(n_years, 1e-9)) - 1
    cagr_after_drag = cagr_gross - OIL_STRUCTURAL_DRAG_PCT_PER_YEAR * size  # drag scales with size
    sharpe = (rets.mean() / rets.std() * np.sqrt(252)) if rets.std() > 0 else 0.0
    return {
        "fast": fast, "slow": slow, "atr": atr_mult, "size": size,
        "n_trades": r["n_trades"],
        "cagr_gross": cagr_gross,
        "cagr_after_drag": cagr_after_drag,
        "max_dd": r["max_dd"],
        "sharpe": sharpe,
        "total_return": r["total_return"],
        "trades_per_yr": r["n_trades"] / max(n_years, 1),
        "rets": rets,
    }


def main() -> None:
    logger.info("Fetching crude oil + BTC + SPY...")
    oil_bars = fetch_oil()
    btc_rets = fetch_btc()
    spy_rets = fetch_spy()
    logger.info(f"Oil: {len(oil_bars)} bars | BTC: {len(btc_rets)} | SPY: {len(spy_rets)}")

    rows = []
    for fast, slow in SWEEP_GRID:
        if fast >= slow:
            continue
        for atr in ATR_MULTS:
            for size in SIZES:
                r = run_one(oil_bars, fast, slow, atr, size)
                if r is None:
                    continue
                btc_corr = r["rets"].corr(btc_rets.reindex(r["rets"].index).fillna(0))
                spy_corr = r["rets"].corr(spy_rets.reindex(r["rets"].index).fillna(0))
                r["btc_corr"] = btc_corr
                r["spy_corr"] = spy_corr
                rows.append(r)

    df = pd.DataFrame([{k: v for k, v in r.items() if k != "rets"} for r in rows])
    # FTMO-safe filter: max DD < 5%, positive after-drag CAGR
    safe = df[(df["max_dd"] < 0.05) & (df["cagr_after_drag"] > 0)].copy()

    print("\n" + "=" * 130)
    print(f"OIL TREND SWEEP — {len(df)} configs tested, {len(safe)} pass FTMO-safe filter")
    print(f"(max DD < 5%, positive after-drag CAGR; structural drag = {OIL_STRUCTURAL_DRAG_PCT_PER_YEAR*100:.1f}%/yr × size)")
    print("=" * 130)

    if len(safe) == 0:
        print("\nNO CONFIGS PASSED THE FILTER.")
        print("\nTop 10 by gross Sharpe (all configs, for context):")
        top = df.nlargest(10, "sharpe")
        cols = ["fast", "slow", "atr", "size", "n_trades", "trades_per_yr",
                "cagr_gross", "cagr_after_drag", "max_dd", "sharpe", "btc_corr", "spy_corr"]
        print(top[cols].to_string(index=False, formatters={
            "cagr_gross": "{:+.2%}".format,
            "cagr_after_drag": "{:+.2%}".format,
            "max_dd": "{:.2%}".format,
            "sharpe": "{:.2f}".format,
            "btc_corr": "{:+.2f}".format,
            "spy_corr": "{:+.2f}".format,
            "trades_per_yr": "{:.1f}".format,
        }))
        return

    print("\n--- Top 15 FTMO-safe configs by Sharpe ---")
    top = safe.nlargest(15, "sharpe")
    cols = ["fast", "slow", "atr", "size", "n_trades", "trades_per_yr",
            "cagr_gross", "cagr_after_drag", "max_dd", "sharpe", "btc_corr", "spy_corr"]
    print(top[cols].to_string(index=False, formatters={
        "cagr_gross": "{:+.2%}".format,
        "cagr_after_drag": "{:+.2%}".format,
        "max_dd": "{:.2%}".format,
        "sharpe": "{:.2f}".format,
        "btc_corr": "{:+.2f}".format,
        "spy_corr": "{:+.2f}".format,
        "trades_per_yr": "{:.1f}".format,
    }))

    best = safe.nlargest(1, "sharpe").iloc[0]
    print("\n--- Best config ---")
    print(f"  fast={int(best['fast'])} slow={int(best['slow'])} atr={best['atr']:.1f}x size={best['size']*100:.0f}%")
    print(f"  CAGR (gross): {best['cagr_gross']:+.2%}")
    print(f"  CAGR (after CFD/swap drag): {best['cagr_after_drag']:+.2%}")
    print(f"  Max DD: {best['max_dd']:.2%}")
    print(f"  Sharpe: {best['sharpe']:.2f}")
    print(f"  Trades/year: {best['trades_per_yr']:.1f}")
    print(f"  BTC correlation: {best['btc_corr']:+.3f} (lower abs = better diversifier)")
    print(f"  SPY correlation: {best['spy_corr']:+.3f}")

    annual_dollar = best["cagr_after_drag"] * INITIAL_EQUITY * 0.60 * 0.80  # live mult * trader split
    print(f"\n  Annual income contribution on $100K (live, 80% split): ${annual_dollar:>7,.0f}")


if __name__ == "__main__":
    main()
