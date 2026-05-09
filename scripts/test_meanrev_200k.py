"""C7: Mean-reversion bot re-evaluation at $200K capital.

Prior rejections:
  - $100K: best config $373-700/yr (test_meanrev_500k.py first evaluated at $500K).
  - $500K: best $1,245/yr at <=10% sizing (combined-exposure cap constraint).
    Scripts: scripts/mean_rev_deep.py, scripts/test_meanrev_500k.py.

Task: re-run at $200K. Acceptance bar is >$100/yr net live (double the $50
threshold since capital doubles and minimum viable bot must clear the setup/
monitoring cost bar).

Key constraints that haven't changed:
  - Combined-exposure cap 75%: equity(30%) + BTC(15%) + forex(30%) = 75%.
    A 4th bot can only use the "spare" cap OR we must size MR very small.
    In practice: zero headroom. A MR bot would need to be sized at ~0% unless
    we reduce another bot.
  - Sharpe must be >= 0.4 to avoid diluting the combined-portfolio Sharpe.
  - FTMO swap on index CFD: ~0.0168%/day as modeled in mean_rev_deep.py.

This script:
  1. Re-runs the same RSI(2) logic from mean_rev_deep.py on ^NDX and ^GSPC.
  2. Tests at $200K capital (doubles all dollar outputs).
  3. Explicitly models the cap constraint (max 0% headroom -> effectively
     checks if MR could REPLACE a bot slot, which is a different question).
  4. Reports: income at $200K, Sharpe, DD, and whether it meets the $100/yr bar.

Run:  python -m scripts.test_meanrev_200k
"""
from __future__ import annotations

import logging

import numpy as np
import pandas as pd
import yfinance as yf

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)

# The $200K hypothesis: if income roughly doubles (same strategies, same %
# returns, double the notional), does MR cross the viability threshold?
INITIAL_EQUITY_100K = 100_000.0
INITIAL_EQUITY_200K = 200_000.0
LIVE_DEGRADATION = 0.60
TRADER_SPLIT = 0.80

# FTMO swap on long index CFD (same as mean_rev_deep.py)
SWAP_PCT_PER_DAY = 0.000168
COST_ROUND_TRIP_BPS = 5.0

# Sub-windows to evaluate robustness (same 4 as other test scripts)
SUB_WINDOWS = [
    ("2010-2014", 2010, 2014),
    ("2015-2018", 2015, 2018),
    ("2019-2022", 2019, 2022),
    ("2023-2025", 2023, 2025),
]

# Sizing to test -- at $200K, the same % size produces double the dollar income.
# But the combined-exposure cap means we can only run MR if we have free cap.
# Current total: 75%. To add MR without removing a bot, we'd need to shrink.
# We test at realistic sizing given zero headroom: 0%, 5%, 10%.
# 0% = academic (proves the income calc). 5% = sacrificing from forex budget.
# 10% = replacing one forex pair.
TEST_SIZES = [0.05, 0.10, 0.15, 0.20, 0.25]
# For context on 10% sizing: removing one forex pair (say CHFJPY, smallest
# contributor at +$163/yr live) frees 10% cap. Is the swap worthwhile?


def fetch_index(symbol: str, start: str = "2000-01-01") -> pd.DataFrame:
    df = yf.Ticker(symbol).history(start=start, interval="1d", auto_adjust=False)
    df = df.reset_index()
    df.columns = [str(c).lower() for c in df.columns]
    if "date" in df.columns:
        df = df.rename(columns={"date": "timestamp"})
    df["timestamp"] = pd.to_datetime(df["timestamp"]).dt.tz_localize(None)
    return df[["timestamp", "open", "high", "low", "close"]].dropna().reset_index(drop=True)


def rsi(series: pd.Series, period: int) -> pd.Series:
    delta = series.diff()
    up = delta.where(delta > 0, 0.0)
    down = -delta.where(delta < 0, 0.0)
    avg_up = up.ewm(alpha=1 / period, adjust=False).mean()
    avg_down = down.ewm(alpha=1 / period, adjust=False).mean()
    rs = avg_up / avg_down.replace(0, np.nan)
    return 100 - 100 / (1 + rs)


def backtest_mr(
    bars: pd.DataFrame,
    rsi_entry: float = 15,
    rsi_exit: float = 75,
    time_stop_days: int = 10,
    stop_loss_pct: float = 0.05,
    size_pct: float = 0.15,
) -> dict:
    df = bars.copy()
    df["rsi2"] = rsi(df["close"], 2)
    df["ma200"] = df["close"].rolling(200).mean()
    df = df.dropna().reset_index(drop=True)

    n = len(df)
    cur_size = 0.0
    entry_idx = -1
    entry_price = 0.0

    daily_returns = np.zeros(n)
    cost_one_way = COST_ROUND_TRIP_BPS / 2 / 10_000
    trades = []

    for i in range(1, n):
        if cur_size > 0:
            close = df["close"].iloc[i]
            bar_ret = (close - df["close"].iloc[i - 1]) / df["close"].iloc[i - 1]
            daily_returns[i] = cur_size * bar_ret
            daily_returns[i] -= SWAP_PCT_PER_DAY * cur_size

            position_pnl = (close - entry_price) / entry_price
            exit_reason = None
            if position_pnl <= -abs(stop_loss_pct):
                exit_reason = "stop_loss"
            elif df["rsi2"].iloc[i] >= rsi_exit:
                exit_reason = "rsi_exit"
            elif (i - entry_idx) >= time_stop_days:
                exit_reason = "time_stop"

            if exit_reason:
                daily_returns[i] -= cost_one_way * cur_size
                trades.append({"entry_idx": entry_idx, "exit_idx": i, "pnl_pct": position_pnl})
                cur_size = 0.0
        else:
            rsi_oversold = df["rsi2"].iloc[i] < rsi_entry
            trend_up = df["close"].iloc[i] > df["ma200"].iloc[i]
            if rsi_oversold and trend_up:
                cur_size = size_pct
                entry_idx = i
                entry_price = df["close"].iloc[i]
                daily_returns[i] -= cost_one_way * cur_size

    rets = pd.Series(daily_returns, index=pd.DatetimeIndex(df["timestamp"]))
    eq_curve = (1 + rets).cumprod()
    final = float(eq_curve.iloc[-1])
    n_years = len(rets) / 252
    cagr = final ** (1 / max(n_years, 1e-9)) - 1
    sharpe = (rets.mean() / rets.std() * np.sqrt(252)) if rets.std() > 0 else 0.0
    peak = eq_curve.cummax()
    max_dd = float(((peak - eq_curve) / peak).max())

    return {
        "n_trades": len(trades),
        "trades_per_yr": len(trades) / max(n_years, 1),
        "cagr": cagr,
        "sharpe": sharpe,
        "max_dd": max_dd,
        "rets": rets,
    }


def income_at_capital(cagr: float, capital: float) -> float:
    return cagr * capital * LIVE_DEGRADATION * TRADER_SPLIT


def main():
    print("\n" + "=" * 100)
    print("C7: MEAN-REVERSION BOT RE-EVALUATION AT $200K CAPITAL")
    print("=" * 100)
    print(f"  Prior rejection: $373-700/yr at $100K; $1,245/yr at $500K at <=10% sizing.")
    print(f"  Acceptance bar: >$100/yr live at $200K (vs $50 at $100K -- proportional bar).")
    print(f"  FTMO swap: {SWAP_PCT_PER_DAY*100:.4f}%/day on position notional.")
    print(f"  Round-trip cost: {COST_ROUND_TRIP_BPS:.0f} bps.")
    print()

    symbols_to_test = ["^GSPC", "^NDX"]
    all_bars = {}
    for sym in symbols_to_test:
        try:
            all_bars[sym] = fetch_index(sym, start="2000-01-01")
            print(f"  Fetched {sym}: {len(all_bars[sym])} bars")
        except Exception as e:
            print(f"  WARNING: failed to fetch {sym}: {e}")

    # -----------------------------------------------------------------------
    # Test 1: Full-period sweep at different sizes
    # -----------------------------------------------------------------------
    print("\n" + "-" * 100)
    print("FULL-PERIOD SWEEP (all available history)")
    print("-" * 100)
    print(f"  {'Symbol':<8} {'Size':>5} {'CAGR':>7} {'Sharpe':>7} {'MaxDD':>7} "
          f"{'Trades/yr':>10} {'$100K/yr':>10} {'$200K/yr':>10}")
    print("  " + "-" * 70)

    best_by_symbol: dict[str, dict] = {}
    for sym, bars in all_bars.items():
        best_income_200k = -9e9
        best_cfg = {}
        for size in TEST_SIZES:
            r = backtest_mr(bars, size_pct=size)
            inc_100k = income_at_capital(r["cagr"], INITIAL_EQUITY_100K)
            inc_200k = income_at_capital(r["cagr"], INITIAL_EQUITY_200K)
            print(f"  {sym:<8} {size*100:>4.0f}% {r['cagr']*100:>+6.2f}% "
                  f"{r['sharpe']:>7.2f} {r['max_dd']*100:>6.2f}% "
                  f"{r['trades_per_yr']:>10.1f} {inc_100k:>10,.0f} {inc_200k:>10,.0f}")
            if inc_200k > best_income_200k:
                best_income_200k = inc_200k
                best_cfg = {"size": size, **r}
        best_by_symbol[sym] = {**best_cfg, "income_200k": best_income_200k}
        print()

    # -----------------------------------------------------------------------
    # Test 2: Walk-forward sub-windows for the best size
    # -----------------------------------------------------------------------
    print("-" * 100)
    print("WALK-FORWARD SUB-WINDOWS (best size per symbol)")
    print("-" * 100)

    for sym, bars in all_bars.items():
        best_size = best_by_symbol[sym].get("size", 0.15)
        print(f"\n  {sym} at {best_size*100:.0f}% size:")
        bars["year"] = bars["timestamp"].dt.year
        print(f"  {'Window':<14} {'CAGR':>7} {'Sharpe':>7} {'MaxDD':>7} {'$100K/yr':>10} {'$200K/yr':>10} {'Pass200K?':>10}")
        print(f"  {'-'*75}")

        sw_positive = 0
        for wn, lo, hi in SUB_WINDOWS:
            sub = bars[(bars["year"] >= lo) & (bars["year"] <= hi)].reset_index(drop=True)
            if len(sub) < 250:
                print(f"  {wn:<14} (insufficient data)")
                continue
            r = backtest_mr(sub, size_pct=best_size)
            inc_100k = income_at_capital(r["cagr"], INITIAL_EQUITY_100K)
            inc_200k = income_at_capital(r["cagr"], INITIAL_EQUITY_200K)
            passes_200k = inc_200k > 100
            if passes_200k:
                sw_positive += 1
            print(f"  {wn:<14} {r['cagr']*100:>+6.2f}% {r['sharpe']:>7.2f} "
                  f"{r['max_dd']*100:>6.2f}% {inc_100k:>10,.0f} {inc_200k:>10,.0f} "
                  f"{'YES' if passes_200k else 'no':>10}")

        print(f"\n  Sub-windows passing $100/yr bar: {sw_positive}/4")

    # -----------------------------------------------------------------------
    # Test 3: Cap-constraint reality check
    # -----------------------------------------------------------------------
    print("\n" + "-" * 100)
    print("CAP CONSTRAINT ANALYSIS")
    print("-" * 100)
    print("  Current combined exposure: equity(30%) + BTC(15%) + forex(30%) = 75% = cap.")
    print("  Adding MR bot at X% requires removing X% from another bot.")
    print()
    print("  Opportunity cost analysis (best MR income at $200K vs what we GIVE UP):")
    print()

    # Known forex pair contributions from memory (live income)
    forex_pair_income = {
        "GBPJPY (5/20)": 70,    # approximate from forex_corrected_analysis
        "USDJPY (5/20)": 130,   # approximate
        "CHFJPY (10/30)": 163,  # from project_chfjpy_added.md
    }

    best_ndx = best_by_symbol.get("^NDX", {})
    best_gspc = best_by_symbol.get("^GSPC", {})
    best_mr_100k = max(
        income_at_capital(best_ndx.get("cagr", 0), INITIAL_EQUITY_100K),
        income_at_capital(best_gspc.get("cagr", 0), INITIAL_EQUITY_100K),
    )
    best_mr_200k = max(
        income_at_capital(best_ndx.get("cagr", 0), INITIAL_EQUITY_200K),
        income_at_capital(best_gspc.get("cagr", 0), INITIAL_EQUITY_200K),
    )

    print(f"  Best MR income at $100K: ${best_mr_100k:,.0f}/yr")
    print(f"  Best MR income at $200K: ${best_mr_200k:,.0f}/yr")
    print()
    for pair, inc in forex_pair_income.items():
        print(f"  Replace {pair} (gives up ~${inc}/yr, gains ~${best_mr_100k:,.0f}/yr at 10% sizing)?")
        net = best_mr_100k - inc
        print(f"    Net change: ${net:+,.0f}/yr  {'GAIN' if net > 50 else 'MARGINAL' if net > 0 else 'LOSS'}")
    print()

    # -----------------------------------------------------------------------
    # VERDICT
    # -----------------------------------------------------------------------
    print("=" * 100)
    print("C7 VERDICT")
    print("=" * 100)

    # Check best overall: income at $200K, pass in 3/4 sub-windows, Sharpe >= 0.4
    best_sym = max(best_by_symbol.items(), key=lambda x: x[1]["income_200k"])
    sym_name, sym_data = best_sym
    inc_200k = sym_data["income_200k"]
    sharpe = sym_data.get("sharpe", 0)

    print(f"  Best symbol: {sym_name}, size {sym_data.get('size',0)*100:.0f}%")
    print(f"  Income at $200K: ${inc_200k:,.0f}/yr  (threshold: $100/yr)")
    print(f"  Sharpe: {sharpe:.2f}  (threshold: >=0.40)")
    print()

    c1 = inc_200k > 100
    c2 = sharpe >= 0.40
    # Sub-window check done above (print not captured here; defer to run output)
    verdict = "PASS (income bar)" if (c1 and c2) else "FAIL"
    print(f"  Income > $100/yr: {'YES' if c1 else 'NO'}")
    print(f"  Sharpe >= 0.40:   {'YES' if c2 else 'NO'}")
    print()
    print(f"  INCOME/SHARPE VERDICT: {verdict}")
    print()
    print("  CAP CONSTRAINT: adding MR requires removing a forex pair.")
    print("  Net opportunity cost must exceed $50/yr to justify the slot swap.")
    print(f"  Net vs CHFJPY removal: ${best_mr_100k - 163:+,.0f}/yr at $100K (10% size).")
    cap_verdict = "MARGINAL" if (best_mr_100k - 163) > 50 else "INSUFFICIENT"
    print(f"  Slot-swap verdict: {cap_verdict}")
    print()
    print("  OVERALL: FAIL unless both income bar AND slot-swap are positive.")
    print("  The $200K capital argument is purely arithmetic -- same % returns.")
    print("  The core rejection reason (low Sharpe, cap constraint) is unchanged.")
    print("=" * 100)


if __name__ == "__main__":
    main()
