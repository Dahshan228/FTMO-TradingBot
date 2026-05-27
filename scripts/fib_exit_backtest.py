"""Fibonacci EXIT overlay sweep on BTC daily (R&D).

Keeps the production golden-cross ENTRY and tests two Fib exit overlays against
the incumbent's no-take-profit exit: (1) Fib extension take-profit, (2) Fib
trailing giveback. Same data/costs/swap as scripts.fib_backtest. The prior
(CLAUDE.md "Never Reintroduce") is that profit-taking clips BTC's right tail;
this puts a Fib-specific number on it.

Run: python -m scripts.fib_exit_backtest
"""
from __future__ import annotations

import itertools

from scripts.fib_backtest import (
    load_btc_daily, run_incumbent, live_income,
    POSITION_SIZE_PCT, FAST, SLOW, ATR_STOP_MULT, COST_RT_BPS, SLIP_BPS,
)
from src.strategies.fib_retracement import backtest_fib_exit
from src.risk.swap_rates import BTC_SWAP_PCT_PER_DAY

TP_EXTS = [0.618, 1.0, 1.618, 2.618]
TP_LOOKBACKS = [20, 50]
GIVEBACKS = [0.236, 0.382, 0.5, 0.618]


def _exit(bars, **kw):
    return backtest_fib_exit(
        bars, position_size_pct=POSITION_SIZE_PCT, fast_window=FAST,
        slow_window=SLOW, atr_stop_mult=ATR_STOP_MULT,
        cost_round_trip_bps=COST_RT_BPS, slippage_bps_per_side=SLIP_BPS,
        swap_pct_per_day=BTC_SWAP_PCT_PER_DAY, **kw)


def main() -> None:
    print("=" * 92)
    print("FIB EXIT-OVERLAY SWEEP — BTC daily (entry = production golden cross)")
    print("=" * 92)
    bars = load_btc_daily()
    print(f"  {len(bars)} bars  {bars['timestamp'].iloc[0].date()} -> {bars['timestamp'].iloc[-1].date()}")

    inc = run_incumbent(bars)
    inc_i = live_income(inc["cagr"])
    print(f"\n  INCUMBENT (no take-profit): live ${inc_i:,.0f}/yr @100K  "
          f"Sharpe {inc['sharpe']:.3f}  MaxDD {inc['max_dd']:.1%}  trades {inc['n_trades']}")

    print(f"\n  {'overlay':<26} {'live$/yr@100K':>14} {'vs inc':>9} "
          f"{'Sharpe':>7} {'MaxDD':>7} {'trades':>7}")
    print("  " + "-" * 76)

    rows = []
    for ext, lb in itertools.product(TP_EXTS, TP_LOOKBACKS):
        r = _exit(bars, mode="tp_ext", tp_ext=ext, tp_lookback=lb)
        rows.append((f"tp_ext ext={ext} lb={lb}", r))
    for gb in GIVEBACKS:
        r = _exit(bars, mode="trail_giveback", giveback=gb)
        rows.append((f"trail giveback={gb}", r))

    for label, r in rows:
        li = live_income(r["cagr"])
        print(f"  {label:<26} {li:>14,.0f} {li - inc_i:>+9,.0f} "
              f"{r['sharpe']:>7.3f} {r['max_dd']:>7.1%} {r['n_trades']:>7}")

    best = max(rows, key=lambda x: x[1]["cagr"])
    best_sh = max(rows, key=lambda x: x[1]["sharpe"])
    print("\n" + "=" * 92)
    bi = live_income(best[1]["cagr"])
    print(f"  Best overlay by income: {best[0]}  ${bi:,.0f}/yr  (vs inc ${inc_i:,.0f}, "
          f"{bi - inc_i:+,.0f})")
    print(f"  Best overlay by Sharpe: {best_sh[0]}  Sharpe {best_sh[1]['sharpe']:.3f}  "
          f"(vs inc {inc['sharpe']:.3f})")
    print("  Any overlay that BEATS incumbent income would warrant walk-forward + CPCV.")
    print("=" * 92)


if __name__ == "__main__":
    main()
