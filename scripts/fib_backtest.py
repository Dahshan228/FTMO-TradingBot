"""Full-history Fibonacci-retracement sweep on BTC daily, vs the golden-cross
incumbent.

R&D only. Answers the first-order question: across the whole sample, does ANY
mechanical Fib-pullback config beat the BTC bot's golden-cross entry on income,
Sharpe, and drawdown — holding MA windows, ATR stop, costs and swap identical?

Data: prefers yfinance BTC-USD daily; falls back to resampling data/btc_1h.csv
to daily (the only source available offline). The Fib-vs-golden-cross compare is
apples-to-apples either way because both strategies see the SAME bars.

Run: python -m scripts.fib_backtest
"""
from __future__ import annotations

import itertools
import os

import numpy as np
import pandas as pd

from src.strategies.btc_trend import backtest_btc_trend
from src.strategies.fib_retracement import backtest_fib
from src.risk.swap_rates import BTC_SWAP_PCT_PER_DAY

INITIAL_EQUITY = 100_000.0
LIVE_DEGRADATION = 0.60
TRADER_SPLIT = 0.80

# Production-matched shared params (held constant so only the ENTRY differs).
POSITION_SIZE_PCT = 0.15
FAST, SLOW = 3, 50
ATR_STOP_MULT = 2.0
COST_RT_BPS = 10.0
SLIP_BPS = 5.0

# Fib-specific knobs (the overfitting surface CPCV will probe).
PIVOT_KS = [3, 5, 8, 10]
RATIOS = [0.382, 0.5, 0.618, 0.786]
TOLS = [0.005, 0.01, 0.02]


def load_btc_daily() -> pd.DataFrame:
    """BTC daily OHLC. yfinance first, else resample the 1h cache to daily."""
    try:
        import yfinance as yf
        df = yf.Ticker("BTC-USD").history(
            start="2014-01-01", end="2026-05-16", interval="1d",
            auto_adjust=False,
        )
        if len(df) > 100:
            df = df.reset_index()
            df.columns = [str(c).lower() for c in df.columns]
            df = df.rename(columns={"date": "timestamp"})
            df["timestamp"] = pd.to_datetime(df["timestamp"]).dt.tz_localize(None)
            return (df[["timestamp", "open", "high", "low", "close"]]
                    .dropna().reset_index(drop=True))
    except Exception:
        pass

    path = "data/btc_1h.csv"
    if not os.path.exists(path):
        raise FileNotFoundError("No BTC data: yfinance failed and data/btc_1h.csv missing")
    h = pd.read_csv(path, parse_dates=["timestamp"]).set_index("timestamp").sort_index()
    d = (h.resample("1D")
         .agg({"open": "first", "high": "max", "low": "min", "close": "last"})
         .dropna().reset_index())
    return d[["timestamp", "open", "high", "low", "close"]]


def live_income(cagr: float, equity: float = INITIAL_EQUITY) -> float:
    return cagr * equity * LIVE_DEGRADATION * TRADER_SPLIT


def run_fib(bars: pd.DataFrame, k: int, ratio: float, tol: float) -> dict:
    return backtest_fib(
        bars, position_size_pct=POSITION_SIZE_PCT, k=k, ratio=ratio, tol=tol,
        fast_window=FAST, slow_window=SLOW, atr_stop_mult=ATR_STOP_MULT,
        cost_round_trip_bps=COST_RT_BPS, slippage_bps_per_side=SLIP_BPS,
        swap_pct_per_day=BTC_SWAP_PCT_PER_DAY,
    )


def run_incumbent(bars: pd.DataFrame) -> dict:
    return backtest_btc_trend(
        bars, position_size_pct=POSITION_SIZE_PCT, fast_window=FAST,
        slow_window=SLOW, atr_stop_mult=ATR_STOP_MULT,
        cost_round_trip_bps=COST_RT_BPS, slippage_bps_per_side=SLIP_BPS,
        swap_pct_per_day=BTC_SWAP_PCT_PER_DAY,
    )


def main() -> None:
    print("=" * 92)
    print("FIBONACCI RETRACEMENT SWEEP — BTC daily (R&D)")
    print("=" * 92)
    bars = load_btc_daily()
    print(f"  Loaded {len(bars)} daily bars "
          f"({bars['timestamp'].iloc[0].date()} -> {bars['timestamp'].iloc[-1].date()})")
    print(f"  Shared: size={POSITION_SIZE_PCT:.0%}  MA={FAST}/{SLOW}  "
          f"ATRx{ATR_STOP_MULT}  swap={BTC_SWAP_PCT_PER_DAY:.5f}/day  "
          f"cost={COST_RT_BPS}/{SLIP_BPS}bps")
    print()

    inc = run_incumbent(bars)
    print("  INCUMBENT golden-cross 3/50:")
    print(f"    live ${live_income(inc['cagr']):,.0f}/yr @100K  "
          f"(${live_income(inc['cagr'], 200_000):,.0f} @200K)  "
          f"Sharpe {inc['sharpe']:.3f}  MaxDD {inc['max_dd']:.1%}  "
          f"trades {inc['n_trades']}")
    print()

    rows = []
    for k, ratio, tol in itertools.product(PIVOT_KS, RATIOS, TOLS):
        r = run_fib(bars, k, ratio, tol)
        rows.append((k, ratio, tol, r))

    rows.sort(key=lambda x: -x[3]["cagr"])
    print(f"  {'k':>3} {'ratio':>6} {'tol':>6} {'live$/yr@100K':>14} "
          f"{'Sharpe':>7} {'MaxDD':>7} {'trades':>7} {'vs inc $':>10}")
    print("  " + "-" * 74)
    inc_inc = live_income(inc["cagr"])
    for k, ratio, tol, r in rows:
        li = live_income(r["cagr"])
        print(f"  {k:>3} {ratio:>6.3f} {tol:>6.3f} {li:>14,.0f} "
              f"{r['sharpe']:>7.3f} {r['max_dd']:>7.1%} {r['n_trades']:>7} "
              f"{li - inc_inc:>+10,.0f}")

    best = rows[0]
    print()
    print("=" * 92)
    print(f"  BEST Fib config by CAGR: k={best[0]} ratio={best[1]} tol={best[2]}")
    bi = live_income(best[3]["cagr"])
    print(f"    Fib   : live ${bi:,.0f}/yr @100K  Sharpe {best[3]['sharpe']:.3f}  "
          f"MaxDD {best[3]['max_dd']:.1%}  trades {best[3]['n_trades']}")
    print(f"    Incumb: live ${inc_inc:,.0f}/yr @100K  Sharpe {inc['sharpe']:.3f}  "
          f"MaxDD {inc['max_dd']:.1%}  trades {inc['n_trades']}")
    print(f"    delta : ${bi - inc_inc:+,.0f}/yr @100K   (${(bi - inc_inc) * 2:+,.0f} @200K)")
    print("  NOTE: best-by-CAGR in-sample is the overfit-prone number. The")
    print("        walk-forward and CPCV scripts are the ones that count.")
    print("=" * 92)


if __name__ == "__main__":
    main()
