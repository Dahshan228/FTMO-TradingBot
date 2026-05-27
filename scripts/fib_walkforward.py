"""Walk-forward validation of the Fib-retracement entry on BTC daily.

Mirrors scripts.test_btc_ma_walkforward: (1) discover the best Fib config on an
in-sample window, apply it unchanged out-of-sample; (2) per-window stability
across regimes; (3) verdict against the pre-registered acceptance bar. The
benchmark throughout is the golden-cross incumbent the BTC bot already runs.

Run: python -m scripts.fib_walkforward
"""
from __future__ import annotations

import itertools

import numpy as np

from scripts.fib_backtest import (
    load_btc_daily, run_fib, run_incumbent, live_income,
    PIVOT_KS, RATIOS, TOLS,
)

IN_SAMPLE = ("2014-09-17", "2019-12-31")
OUT_OF_SAMPLE = ("2020-01-01", "2026-05-15")
REGIME_WINDOWS = [
    ("2015-2016", "2015-01-01", "2016-12-31"),
    ("2017-2019", "2017-01-01", "2019-12-31"),
    ("2020-2022", "2020-01-01", "2022-12-31"),
    ("2023-2026", "2023-01-01", "2026-05-15"),
]


def slice_bars(bars, start, end):
    m = (bars["timestamp"] >= start) & (bars["timestamp"] <= end)
    return bars[m].reset_index(drop=True)


def oos_returns(res) -> np.ndarray:
    eq = res["equity_curve"]
    return np.diff(eq) / eq[:-1]


def main() -> None:
    print("=" * 92)
    print("WALK-FORWARD — Fib retracement entry vs golden-cross incumbent (BTC daily)")
    print("=" * 92)
    bars = load_btc_daily()
    print(f"  {len(bars)} bars  {bars['timestamp'].iloc[0].date()} -> {bars['timestamp'].iloc[-1].date()}")
    is_bars = slice_bars(bars, *IN_SAMPLE)
    oos_bars = slice_bars(bars, *OUT_OF_SAMPLE)

    # ---- PHASE 1: in-sample discovery -------------------------------------
    print("\nPHASE 1 — IN-SAMPLE DISCOVERY (2014-2019)")
    is_results = {}
    for k, ratio, tol in itertools.product(PIVOT_KS, RATIOS, TOLS):
        r = run_fib(is_bars, k, ratio, tol)
        is_results[(k, ratio, tol)] = r
    ranked = sorted(is_results.items(), key=lambda x: -x[1]["cagr"])
    top5 = ranked[:5]
    inc_is = run_incumbent(is_bars)
    print(f"  Incumbent IS: live ${live_income(inc_is['cagr']):,.0f}/yr  "
          f"Sharpe {inc_is['sharpe']:.3f}  MaxDD {inc_is['max_dd']:.1%}")
    print("  Top-5 Fib configs in-sample (by CAGR):")
    for (k, ratio, tol), r in top5:
        print(f"    k={k} r={ratio:.3f} tol={tol:.3f}: "
              f"live ${live_income(r['cagr']):,.0f}/yr  Sharpe {r['sharpe']:.3f}  "
              f"MaxDD {r['max_dd']:.1%}")

    # ---- PHASE 2: out-of-sample -------------------------------------------
    print("\nPHASE 2 — OUT-OF-SAMPLE (2020-2026), configs applied unchanged")
    inc_oos = run_incumbent(oos_bars)
    inc_oos_inc = live_income(inc_oos["cagr"])
    print(f"  Incumbent OOS: live ${inc_oos_inc:,.0f}/yr  Sharpe {inc_oos['sharpe']:.3f}  "
          f"MaxDD {inc_oos['max_dd']:.1%}  trades {inc_oos['n_trades']}")
    print(f"  {'config':<22} {'OOS live$/yr':>13} {'vs inc':>10} {'Sharpe':>8} {'MaxDD':>7}")
    print("  " + "-" * 64)
    best_is_cfg = top5[0][0]
    best_oos = None
    for (k, ratio, tol), _ in top5:
        r = run_fib(oos_bars, k, ratio, tol)
        li = live_income(r["cagr"])
        tag = f"k={k} r={ratio:.3f} t={tol:.3f}"
        print(f"  {tag:<22} {li:>13,.0f} {li - inc_oos_inc:>+10,.0f} "
              f"{r['sharpe']:>8.3f} {r['max_dd']:>7.1%}")
        if (k, ratio, tol) == best_is_cfg:
            best_oos = r

    # Diversification check: correlation of daily returns vs incumbent (OOS).
    corr = np.nan
    if best_oos is not None:
        a, b = oos_returns(best_oos), oos_returns(inc_oos)
        m = min(len(a), len(b))
        if m > 10:
            corr = float(np.corrcoef(a[:m], b[:m])[0, 1])

    # ---- PHASE 3: per-window stability ------------------------------------
    print("\nPHASE 3 — PER-WINDOW STABILITY (IS-best Fib vs incumbent)")
    k, ratio, tol = best_is_cfg
    print(f"  IS-best config: k={k} r={ratio:.3f} tol={tol:.3f}")
    print(f"  {'window':<12} {'Fib live$/yr':>13} {'Inc live$/yr':>13} {'delta':>10}")
    print("  " + "-" * 52)
    wins = 0
    for name, start, end in REGIME_WINDOWS:
        wb = slice_bars(bars, start, end)
        rf = run_fib(wb, k, ratio, tol)
        ri = run_incumbent(wb)
        df, di = live_income(rf["cagr"]), live_income(ri["cagr"])
        if df > di:
            wins += 1
        print(f"  {name:<12} {df:>13,.0f} {di:>13,.0f} {df - di:>+10,.0f}")

    # ---- PHASE 4: verdict --------------------------------------------------
    print("\n" + "=" * 92)
    print("VERDICT (pre-registered bar: must BEAT or DIVERSIFY the incumbent)")
    print("=" * 92)
    if best_oos is not None:
        oos_delta = live_income(best_oos["cagr"]) - inc_oos_inc
        c_income = oos_delta > 0
        c_sharpe = best_oos["sharpe"] >= inc_oos["sharpe"]
        c_div = (not np.isnan(corr)) and corr < 0.4
        c_window = wins >= 3
        print(f"  OOS income beats incumbent:  {'PASS' if c_income else 'FAIL'} "
              f"(${oos_delta:+,.0f}/yr @100K)")
        print(f"  OOS Sharpe >= incumbent:     {'PASS' if c_sharpe else 'FAIL'} "
              f"({best_oos['sharpe']:.3f} vs {inc_oos['sharpe']:.3f})")
        print(f"  Diversifies (corr < 0.40):   {'PASS' if c_div else 'FAIL'} "
              f"(corr={corr:.2f})")
        print(f"  Beats incumbent >=3/4 windows:{'PASS' if c_window else 'FAIL'} "
              f"({wins}/4)")
        overall = "PASS" if (c_income or (c_sharpe and c_div)) else "FAIL"
        print(f"\n  VERDICT: {overall}")
    print("=" * 92)


if __name__ == "__main__":
    main()
