"""Forex/BTC frequency diagnostic — test whether faster MA configs would
have captured more alpha at acceptable risk.

Concern: current production configs trade only 1-2 times per year per pair.
Is the bot leaving alpha on the table, or is low frequency inherent to
trend-following?

Tests:
  - Forex pairs at FAST configs (5/30, 10/50, 15/75) — does Sharpe survive
    the higher whipsaw rate?
  - BTC at FAST configs (10/50, 20/80) — same question.
  - Compare to production configs side by side.

Output: ranks each (symbol, config) by Sharpe within FTMO-safe DD < 7%.
If any FAST config beats the production config, we have an alpha gap to fill.
"""
from __future__ import annotations

import logging
from pathlib import Path

import pandas as pd
import yfinance as yf

from src.strategies.btc_trend import backtest_btc_trend

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)

# Cost models (same as production sweep).
FOREX_COSTS = {"cost_round_trip_bps": 2.0, "slippage_bps_per_side": 0.5}
BTC_COSTS = {"cost_round_trip_bps": 10.0, "slippage_bps_per_side": 5.0}

# Symbols + their PRODUCTION configs (for baseline comparison).
PRODUCTION_CONFIGS = {
    "GBPJPY=X": {"fast": 50, "slow": 200, "atr_mult": 3.0, "size_pct": 0.05},
    "USDJPY=X": {"fast": 50, "slow": 150, "atr_mult": 4.0, "size_pct": 0.05},
    "GBPUSD=X": {"fast": 20, "slow": 100, "atr_mult": 5.0, "size_pct": 0.05},
    "BTC-USD":  {"fast": 30, "slow": 150, "atr_mult": 4.0, "size_pct": 0.12},
    # Extra forex pairs not currently in production but worth checking.
    "EURUSD=X": {"fast": 30, "slow": 150, "atr_mult": 4.0, "size_pct": 0.05},
    "AUDJPY=X": {"fast": 30, "slow": 150, "atr_mult": 4.0, "size_pct": 0.05},
}

# FAST grid — much shorter MAs than production. If any of these beat
# production config Sharpe with FTMO-safe DD, we have undertrading.
FAST_GRID = [
    (fast, slow, atr_mult)
    for fast in (5, 10, 15, 20, 30)
    for slow in (20, 30, 50, 75, 100)
    for atr_mult in (2.0, 3.0, 4.0, 5.0)
    if fast < slow
]


def fetch(symbol: str) -> pd.DataFrame:
    df = yf.Ticker(symbol).history(start="2013-01-01", interval="1d", auto_adjust=False)
    df = df.reset_index()
    df.columns = [str(c).lower() for c in df.columns]
    if "date" in df.columns:
        df = df.rename(columns={"date": "timestamp"})
    elif "datetime" in df.columns:
        df = df.rename(columns={"datetime": "timestamp"})
    return df[["timestamp", "open", "high", "low", "close"]].dropna().reset_index(drop=True)


def is_btc(symbol: str) -> bool:
    return symbol == "BTC-USD"


def evaluate(symbol: str, bars: pd.DataFrame, fast: int, slow: int,
             atr_mult: float, size_pct: float) -> dict:
    costs = BTC_COSTS if is_btc(symbol) else FOREX_COSTS
    r = backtest_btc_trend(
        bars, position_size_pct=size_pct, fast_window=fast, slow_window=slow,
        atr_stop_mult=atr_mult,
        cost_round_trip_bps=costs["cost_round_trip_bps"],
        slippage_bps_per_side=costs["slippage_bps_per_side"],
    )
    n_years = len(bars) / 252
    return {
        "fast": fast, "slow": slow, "atr_mult": atr_mult, "size_pct": size_pct,
        "n_trades": r["n_trades"],
        "trades_per_year": r["n_trades"] / n_years if n_years > 0 else 0.0,
        "cagr": r["cagr"], "sharpe": r["sharpe"], "max_dd": r["max_dd"],
        "total_return": r["total_return"],
        "win_rate": r["wins"] / r["n_trades"] if r["n_trades"] > 0 else 0.0,
    }


def diagnose_one(symbol: str) -> None:
    print(f"\n{'='*84}")
    print(f"FREQUENCY DIAGNOSTIC: {symbol}")
    print(f"{'='*84}")

    bars = fetch(symbol)
    prod = PRODUCTION_CONFIGS[symbol]

    # Baseline: production config.
    base = evaluate(
        symbol, bars, prod["fast"], prod["slow"], prod["atr_mult"], prod["size_pct"],
    )
    print(f"\nProduction config: fast={prod['fast']}, slow={prod['slow']}, "
          f"atr={prod['atr_mult']:.0f}x, size={prod['size_pct']*100:.0f}%")
    print(f"  Trades/year: {base['trades_per_year']:.2f}  "
          f"CAGR: {base['cagr']*100:+.2f}%  Sharpe: {base['sharpe']:.2f}  "
          f"Max DD: {base['max_dd']*100:.2f}%  Win rate: {base['win_rate']*100:.0f}%")

    # Sweep faster configs at the production size_pct.
    rows = []
    for fast, slow, atr in FAST_GRID:
        r = evaluate(symbol, bars, fast, slow, atr, prod["size_pct"])
        rows.append(r)

    df = pd.DataFrame(rows)
    # FTMO-safe filter: max_dd < 7%
    safe = df[df["max_dd"] < 0.07].copy()
    if len(safe) == 0:
        print("  No FAST config passed the FTMO-safe filter (max_dd < 7%).")
        return

    # Sort by Sharpe.
    safe = safe.sort_values("sharpe", ascending=False)
    print(f"\nTop FAST configs (max_dd < 7%, ranked by Sharpe):")
    print(f"  {'fast':>4} {'slow':>4} {'atr':>4} | "
          f"{'trades/yr':>9} {'CAGR':>7} {'Sharpe':>6} {'DD':>6} {'win':>5} | "
          f"{'vs prod':>10}")
    for _, r in safe.head(8).iterrows():
        sharpe_delta = r["sharpe"] - base["sharpe"]
        cagr_delta = r["cagr"] - base["cagr"]
        flag = "  *BETTER" if sharpe_delta > 0.05 else ""
        print(
            f"  {int(r['fast']):>4} {int(r['slow']):>4} {r['atr_mult']:>3.0f}x | "
            f"{r['trades_per_year']:>8.2f}  {r['cagr']*100:+6.2f}% "
            f"{r['sharpe']:>5.2f}  {r['max_dd']*100:>4.1f}%  {r['win_rate']*100:>3.0f}% | "
            f"d_sharpe {sharpe_delta:+.2f}{flag}"
        )

    # Best FAST config overall.
    best = safe.iloc[0]
    print(f"\nVerdict for {symbol}:")
    if best["sharpe"] > base["sharpe"] + 0.05:
        print(f"  FAST config ({int(best['fast'])}/{int(best['slow'])}/{best['atr_mult']:.0f}x) "
              f"materially beats production ({base['sharpe']:.2f} -> {best['sharpe']:.2f}). "
              f"Possible alpha gap from undertrading.")
    elif best["sharpe"] > base["sharpe"]:
        print(f"  FAST config marginally better ({base['sharpe']:.2f} -> {best['sharpe']:.2f}). "
              f"Within noise — current cadence is fine.")
    else:
        print(f"  Production beats every FAST config. Current cadence is correct; "
              f"shorter MAs just whipsaw and pay more cost.")


def main() -> None:
    Path("data").mkdir(exist_ok=True)
    for sym in PRODUCTION_CONFIGS:
        try:
            diagnose_one(sym)
        except Exception as exc:
            logger.exception(f"Failed for {sym}: {exc}")
            continue


if __name__ == "__main__":
    main()
