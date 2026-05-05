"""Deeper mean-reversion analysis.

Three additional tests over the v1 backtest:

1. **FTMO swap modeling**: long index CFDs on FTMO charge overnight
   financing ~-0.012%/day on position notional, with triple swap
   Wednesday for weekend rollover. Properly modeled here.

2. **Multi-symbol portfolio**: instead of trading just GSPC or just NDX,
   trade dips on 4 uncorrelated-ish indices simultaneously (GSPC, NDX,
   DAX, FTSE). Each fires on its own RSI(2) signal. Income compounds
   linearly (with overlap on bad days).

3. **Walk-forward by era**: split 2000-2025 into three 8-year windows
   (2002-2009, 2010-2017, 2018-2025) to verify the edge isn't
   concentrated in 2008 / 2020 crisis vol.

Also adds pyramiding test: enter base size at RSI<15, double down at
RSI<5 if both fire on same dip.

Run: python -m scripts.mean_rev_deep
"""
from __future__ import annotations

import logging
import numpy as np
import pandas as pd
import yfinance as yf

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)

INITIAL_EQUITY = 100_000.0
LIVE_DEGRADATION = 0.60
TRADER_SPLIT = 0.80

# FTMO swap on long index CFD: ~-0.012%/day on position notional, with
# Wednesday triple swap (3x for weekend rollover). Effective daily swap:
# (4 * 0.012% + 3 * 0.012%) / 5 days = 0.0168%/day average.
SWAP_PCT_PER_DAY = 0.000168

COST_ROUND_TRIP_BPS = 5.0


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


def backtest_mr_with_swap(
    bars: pd.DataFrame,
    rsi_entry: float = 15,
    rsi_exit: float = 75,
    time_stop_days: int = 10,
    stop_loss_pct: float = 0.05,
    size_pct: float = 0.15,
    pyramid_threshold: float | None = None,  # e.g., 5 to add at RSI<5
    pyramid_add_pct: float = 0.075,
) -> dict:
    """Long-only mean-reversion with proper FTMO swap modeling.

    Returns daily returns + per-trade list. Each day a position is held,
    SWAP_PCT_PER_DAY * current_size is debited from daily return.
    """
    df = bars.copy()
    df["rsi2"] = rsi(df["close"], 2)
    df["ma200"] = df["close"].rolling(200).mean()
    df = df.dropna().reset_index(drop=True)

    n = len(df)
    cur_size = 0.0
    entry_idx = -1
    entry_price = 0.0
    pyramid_added = False

    daily_returns = np.zeros(n)
    cost_one_way = COST_ROUND_TRIP_BPS / 2 / 10_000
    trades = []

    for i in range(1, n):
        if cur_size > 0:
            close = df["close"].iloc[i]
            bar_ret = (close - df["close"].iloc[i - 1]) / df["close"].iloc[i - 1]
            daily_returns[i] = cur_size * bar_ret
            # Swap drag — pay every day held
            daily_returns[i] -= SWAP_PCT_PER_DAY * cur_size

            position_pnl = (close - entry_price) / entry_price
            exit_reason = None
            if position_pnl <= -abs(stop_loss_pct):
                exit_reason = "stop_loss"
            elif df["rsi2"].iloc[i] >= rsi_exit:
                exit_reason = "rsi_exit"
            elif (i - entry_idx) >= time_stop_days:
                exit_reason = "time_stop"

            # Pyramid: if we haven't added yet and RSI drops below pyramid threshold
            if (pyramid_threshold is not None
                    and not pyramid_added
                    and df["rsi2"].iloc[i] < pyramid_threshold
                    and exit_reason is None):
                # Add to position
                daily_returns[i] -= cost_one_way * pyramid_add_pct
                # Recompute average entry
                old_notional = cur_size * entry_price
                new_notional = pyramid_add_pct * close
                cur_size += pyramid_add_pct
                entry_price = (old_notional + new_notional) / cur_size
                pyramid_added = True

            if exit_reason:
                daily_returns[i] -= cost_one_way * cur_size
                trades.append({
                    "entry_idx": entry_idx,
                    "exit_idx": i,
                    "entry_price": entry_price,
                    "exit_price": close,
                    "size": cur_size,
                    "hold_days": i - entry_idx,
                    "pnl_pct": position_pnl,
                    "reason": exit_reason,
                })
                cur_size = 0.0
                pyramid_added = False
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

    if trades:
        wins = sum(1 for t in trades if t["pnl_pct"] > 0)
        win_rate = wins / len(trades)
        avg_hold = np.mean([t["hold_days"] for t in trades])
    else:
        win_rate = avg_hold = 0.0

    return {
        "n_trades": len(trades),
        "trades_per_yr": len(trades) / max(n_years, 1),
        "cagr": cagr,
        "sharpe": sharpe,
        "max_dd": max_dd,
        "win_rate": win_rate,
        "avg_hold_days": avg_hold,
        "rets": rets,
        "trades": trades,
    }


# ---------------------------------------------------------------------------
# Test 1: Single-symbol with swap properly modeled
# ---------------------------------------------------------------------------


def test_single_with_swap():
    print("\n" + "=" * 100)
    print("TEST 1: SINGLE-SYMBOL with PROPER FTMO SWAP DRAG")
    print("=" * 100)
    print(f"  Swap rate: {SWAP_PCT_PER_DAY*100:.4f}%/day on position notional")
    print(f"  Round-trip spread/slip: {COST_ROUND_TRIP_BPS:.0f} bps")
    print()

    rows = []
    for symbol in ["^GSPC", "^NDX"]:
        bars = fetch_index(symbol)
        for size in [0.10, 0.15, 0.20, 0.25]:
            r = backtest_mr_with_swap(bars, size_pct=size)
            annual_d = r["cagr"] * INITIAL_EQUITY * LIVE_DEGRADATION * TRADER_SPLIT
            rows.append({
                "symbol": symbol, "size": f"{size*100:.0f}%",
                "n_trades": r["n_trades"], "tpy": f"{r['trades_per_yr']:.1f}",
                "cagr": f"{r['cagr']*100:+.3f}%",
                "sharpe": f"{r['sharpe']:.2f}",
                "max_dd": f"{r['max_dd']*100:.2f}%",
                "win_rate": f"{r['win_rate']*100:.1f}%",
                "avg_hold": f"{r['avg_hold_days']:.1f}d",
                "annual_$": f"${annual_d:,.0f}",
            })
    df = pd.DataFrame(rows)
    print(df.to_string(index=False))


# ---------------------------------------------------------------------------
# Test 2: Multi-symbol portfolio
# ---------------------------------------------------------------------------


def test_multi_symbol_portfolio():
    print("\n" + "=" * 100)
    print("TEST 2: MULTI-SYMBOL MR PORTFOLIO (GSPC + NDX + DAX + FTSE)")
    print("=" * 100)
    print("  Each symbol fires its own RSI(2) signal independently.")
    print("  Combined daily return = sum of per-symbol returns.")
    print("  Per-symbol size: 10% (combined max if all fire simultaneously: 40%).")
    print()

    symbols = [("^GSPC", "GSPC"), ("^NDX", "NDX"), ("^GDAXI", "DAX"), ("^FTSE", "FTSE")]
    per_symbol_rets = {}
    for yf_sym, label in symbols:
        try:
            bars = fetch_index(yf_sym)
            r = backtest_mr_with_swap(bars, size_pct=0.10)
            per_symbol_rets[label] = r["rets"]
            print(f"  {label:6s}: {r['n_trades']:3d} trades, CAGR {r['cagr']*100:+.3f}%, "
                  f"Sharpe {r['sharpe']:.2f}, DD {r['max_dd']*100:.2f}%, WR {r['win_rate']*100:.1f}%")
        except Exception as e:
            print(f"  {label}: failed to fetch ({e})")

    # Sum daily returns across symbols
    if not per_symbol_rets:
        print("  No symbol data available — skipping portfolio aggregation")
        return

    idx = sorted(set().union(*[r.index for r in per_symbol_rets.values()]))
    aligned = pd.DataFrame({k: r.reindex(idx).fillna(0) for k, r in per_symbol_rets.items()})
    combined = aligned.sum(axis=1)
    eq = (1 + combined).cumprod()
    n_years = len(combined) / 252
    cagr = float(eq.iloc[-1]) ** (1 / max(n_years, 1e-9)) - 1
    sharpe = (combined.mean() / combined.std() * np.sqrt(252)) if combined.std() > 0 else 0.0
    peak = eq.cummax()
    max_dd = float(((peak - eq) / peak).max())
    annual_d = cagr * INITIAL_EQUITY * LIVE_DEGRADATION * TRADER_SPLIT

    print(f"\n  COMBINED PORTFOLIO ({len(per_symbol_rets)} symbols, 10% each):")
    print(f"    CAGR: {cagr*100:+.3f}%")
    print(f"    Sharpe: {sharpe:.2f}")
    print(f"    Max DD: {max_dd*100:.2f}%")
    print(f"    Annual income (live, 80%): ${annual_d:,.0f}")

    # Correlation matrix between MR strategies
    print(f"\n  Correlation between symbols (MR daily returns):")
    corr = aligned.corr()
    print(corr.round(2).to_string())


# ---------------------------------------------------------------------------
# Test 3: Walk-forward by era
# ---------------------------------------------------------------------------


def test_walk_forward(symbol: str = "^NDX"):
    print("\n" + "=" * 100)
    print(f"TEST 3: WALK-FORWARD BY ERA on {symbol}")
    print("=" * 100)
    print("  Verifies edge isn't concentrated in 2008/2020 crisis years.")
    print()

    bars = fetch_index(symbol, start="2002-01-01")
    bars["year"] = bars["timestamp"].dt.year

    eras = [
        ("2002-2009 (pre-Connors-popular + GFC)", (2002, 2009)),
        ("2010-2017 (post-Connors widely known)", (2010, 2017)),
        ("2018-2025 (post-decay regime)", (2018, 2025)),
    ]
    print(f"  {'Era':40s} | n_trades  CAGR     Sharpe   MaxDD   WinRate  $/yr_live")
    print(f"  {'-'*40} | --------------------------------------------------------")
    for label, (lo, hi) in eras:
        sub = bars[(bars["year"] >= lo) & (bars["year"] <= hi)].reset_index(drop=True)
        if len(sub) < 250:
            continue
        r = backtest_mr_with_swap(sub, size_pct=0.15)
        annual_d = r["cagr"] * INITIAL_EQUITY * LIVE_DEGRADATION * TRADER_SPLIT
        print(f"  {label:40s} | {r['n_trades']:>4d}      {r['cagr']*100:+6.2f}%  "
              f"{r['sharpe']:5.2f}   {r['max_dd']*100:4.1f}%   {r['win_rate']*100:4.1f}%   "
              f"${annual_d:>5,.0f}")


# ---------------------------------------------------------------------------
# Test 4: Pyramiding (add to position on deeper dips)
# ---------------------------------------------------------------------------


def test_pyramiding():
    print("\n" + "=" * 100)
    print("TEST 4: PYRAMIDING (base entry RSI<15, add 7.5% more at RSI<5)")
    print("=" * 100)

    for symbol in ["^GSPC", "^NDX"]:
        bars = fetch_index(symbol)
        # Without pyramiding
        r_base = backtest_mr_with_swap(bars, size_pct=0.15, pyramid_threshold=None)
        # With pyramiding
        r_pyr = backtest_mr_with_swap(bars, size_pct=0.15, pyramid_threshold=5, pyramid_add_pct=0.075)
        a_base = r_base["cagr"] * INITIAL_EQUITY * LIVE_DEGRADATION * TRADER_SPLIT
        a_pyr = r_pyr["cagr"] * INITIAL_EQUITY * LIVE_DEGRADATION * TRADER_SPLIT
        print(f"\n  {symbol}:")
        print(f"    Base (15% only):       CAGR {r_base['cagr']*100:+.3f}%, DD {r_base['max_dd']*100:.2f}%, ${a_base:,.0f}/yr live")
        print(f"    With pyramid (+7.5%):  CAGR {r_pyr['cagr']*100:+.3f}%, DD {r_pyr['max_dd']*100:.2f}%, ${a_pyr:,.0f}/yr live")
        print(f"    Income lift: ${a_pyr - a_base:+,.0f}/yr ({(a_pyr/a_base-1)*100:+.1f}% improvement)")


def main():
    test_single_with_swap()
    test_multi_symbol_portfolio()
    test_walk_forward(symbol="^NDX")
    test_walk_forward(symbol="^GSPC")
    test_pyramiding()


if __name__ == "__main__":
    main()
