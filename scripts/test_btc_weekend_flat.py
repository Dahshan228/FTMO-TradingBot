"""BTC weekend-flat vs hold-through backtest.

Question: does closing the BTC bot's position over weekends save enough
swap to justify the gap risk on Monday open? The FTMO CFD wrapper charges
swap on long crypto positions even though spot BTC trades 24/7 — weekend
hold = 3 days of financing (Fri/Sat/Sun). Closing Friday close, reopening
Monday open eliminates that 3-day accrual but introduces gap risk: BTC's
spot price drift over the weekend manifests as the Friday-close-to-
Monday-open price delta.

Note on data: yfinance "BTC-USD" gives 7-day-a-week bars. We simulate the
CFD (closed weekends) by skipping signal updates on Sat/Sun in
weekend_flat mode and using the Saturday OPEN as the Friday-close fill
proxy and the Monday CLOSE as the Monday-open fill proxy. The gap from
Fri close to Mon open is captured by going long at Saturday's bar then
re-establishing at Monday close.

Cleaner: in baseline mode, hold straight through Sat/Sun bars and accrue
swap. In weekend_flat mode, sell at Friday close, sit out Sat/Sun, buy
back at Monday close (Monday is the first available CFD fill); the gap
from Friday close to Monday close is the weekend-skip cost/benefit.

Run: python -m scripts.test_btc_weekend_flat
"""
from __future__ import annotations

import logging
import numpy as np
import pandas as pd
import yfinance as yf

from src.strategies.btc_trend import golden_cross_signals, _atr_pct

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)

INITIAL_EQUITY = 100_000.0
POSITION_SIZE_PCT = 0.15

# 30/150 is the optimized 2026-04-26 config
FAST_WINDOW = 30
SLOW_WINDOW = 150
ATR_STOP_MULT = 2.0

SWAP_PCT_PER_DAY = 0.00060
SWAP_WED_MULT = 3.0

COST_ROUND_TRIP_BPS = 10.0
SLIPPAGE_BPS_PER_SIDE = 5.0
WEEKLY_REENTRY_BPS = COST_ROUND_TRIP_BPS + 2 * SLIPPAGE_BPS_PER_SIDE


def fetch_btc(start: str = "2015-01-01") -> pd.DataFrame:
    df = yf.Ticker("BTC-USD").history(start=start, interval="1d", auto_adjust=False)
    df = df.reset_index()
    df.columns = [str(c).lower() for c in df.columns]
    if "date" in df.columns:
        df = df.rename(columns={"date": "timestamp"})
    elif "datetime" in df.columns:
        df = df.rename(columns={"datetime": "timestamp"})
    df["timestamp"] = pd.to_datetime(df["timestamp"]).dt.tz_localize(None)
    return df[["timestamp", "open", "high", "low", "close"]].dropna().reset_index(drop=True)


def _swap_for_weekday(weekday: int) -> float:
    if weekday == 2:  # Wed
        return SWAP_PCT_PER_DAY * SWAP_WED_MULT
    return SWAP_PCT_PER_DAY


def backtest(bars: pd.DataFrame, weekend_flat: bool) -> dict:
    bars = bars.reset_index(drop=True)
    n = len(bars)
    close = bars["close"].values
    low = bars["low"].values
    timestamps = pd.to_datetime(bars["timestamp"]).values
    weekdays = pd.to_datetime(bars["timestamp"]).dt.weekday.values
    atr = _atr_pct(bars["close"], bars["high"], bars["low"]).values
    sigs = golden_cross_signals(bars, FAST_WINDOW, SLOW_WINDOW).values

    cost_one_way = (COST_ROUND_TRIP_BPS / 2 + SLIPPAGE_BPS_PER_SIDE) / 1e4
    half_weekly_cost = (WEEKLY_REENTRY_BPS / 2) / 1e4  # one leg of weekly close+reopen

    pos = 0
    entry_price = 0.0
    entry_idx = 0
    equity = [1.0] * (SLOW_WINDOW + 1)
    swap_total_pct = 0.0
    weekly_close_cost_total = 0.0
    monday_gaps = []

    # Track Friday-close exit so we can record the Monday gap on re-entry
    pending_fri_close: float | None = None
    pending_fri_date: str | None = None

    for i in range(SLOW_WINDOW, n):
        new_sig = sigs[i] if not np.isnan(sigs[i]) else 0
        prev_close = close[i - 1]
        cur_close = close[i]
        cur_wd = int(weekdays[i])
        prev_wd = int(weekdays[i - 1])

        is_weekend_bar = cur_wd in (5, 6)  # Sat, Sun

        if pos == 0:
            equity.append(equity[-1])

            if weekend_flat and is_weekend_bar:
                # CFD closed — no entry on weekend
                continue

            if new_sig == 1:
                pos = 1
                entry_price = cur_close
                entry_idx = i

                # Re-entry after weekend flat (Monday after holding flat)
                if (
                    weekend_flat
                    and cur_wd == 0
                    and pending_fri_close is not None
                ):
                    gap_pct = (cur_close - pending_fri_close) / pending_fri_close
                    monday_gaps.append({
                        "date": str(pd.Timestamp(timestamps[i]).date()),
                        "fri_close": float(pending_fri_close),
                        "mon_close": float(cur_close),
                        "gap_pct": float(gap_pct),
                    })
                    # Pay second leg of weekly round-trip cost
                    equity[-1] *= (1 - half_weekly_cost * POSITION_SIZE_PCT)
                    weekly_close_cost_total += half_weekly_cost * POSITION_SIZE_PCT
                    pending_fri_close = None
                    pending_fri_date = None
                else:
                    # Standard entry cost
                    equity[-1] *= (1 - cost_one_way * POSITION_SIZE_PCT)
        else:
            stop_price = entry_price * (1 - ATR_STOP_MULT * atr[entry_idx])
            stopped = low[i] < stop_price

            wknd_exit = (
                weekend_flat
                and not stopped
                and cur_wd == 4  # Friday
                and new_sig == 1
            )

            # In weekend_flat we still book daily MTM on Sat/Sun bars even
            # though the CFD didn't trade — except we shouldn't, because the
            # position was closed Friday. Position would be flat. The block
            # above (pos==1) only runs when pos==1, so the Sat/Sun bars are
            # processed in the pos==0 branch where we skip.

            if stopped:
                marginal_ret = (stop_price - prev_close) / prev_close
                swap_drag = _swap_for_weekday(cur_wd)
                swap_total_pct += swap_drag * POSITION_SIZE_PCT
                eq_change = (
                    marginal_ret * POSITION_SIZE_PCT
                    - cost_one_way * POSITION_SIZE_PCT
                    - swap_drag * POSITION_SIZE_PCT
                )
                equity.append(equity[-1] * (1 + eq_change))
                pos = 0
            elif new_sig == 0:
                marginal_ret = (cur_close - prev_close) / prev_close
                swap_drag = _swap_for_weekday(cur_wd)
                swap_total_pct += swap_drag * POSITION_SIZE_PCT
                eq_change = (
                    marginal_ret * POSITION_SIZE_PCT
                    - cost_one_way * POSITION_SIZE_PCT
                    - swap_drag * POSITION_SIZE_PCT
                )
                equity.append(equity[-1] * (1 + eq_change))
                pos = 0
            elif wknd_exit:
                marginal_ret = (cur_close - prev_close) / prev_close
                # Friday accrues 1 day of swap (held Thu close -> Fri close)
                swap_drag = _swap_for_weekday(cur_wd)
                swap_total_pct += swap_drag * POSITION_SIZE_PCT
                # First leg of weekly close+reopen cost
                weekly_close_cost_total += half_weekly_cost * POSITION_SIZE_PCT
                eq_change = (
                    marginal_ret * POSITION_SIZE_PCT
                    - half_weekly_cost * POSITION_SIZE_PCT
                    - swap_drag * POSITION_SIZE_PCT
                )
                equity.append(equity[-1] * (1 + eq_change))
                pos = 0
                pending_fri_close = float(cur_close)
                pending_fri_date = str(pd.Timestamp(timestamps[i]).date())
            else:
                # Normal hold — daily MTM + 1 day swap (3x on Wed)
                daily_ret = (cur_close - prev_close) / prev_close
                swap_drag = _swap_for_weekday(cur_wd)
                swap_total_pct += swap_drag * POSITION_SIZE_PCT
                eq_change = (
                    daily_ret * POSITION_SIZE_PCT
                    - swap_drag * POSITION_SIZE_PCT
                )
                equity.append(equity[-1] * (1 + eq_change))

    eq = np.array(equity[SLOW_WINDOW:])
    n_days = len(eq)
    n_years = n_days / 365.25

    if eq[-1] <= 0 or n_years == 0:
        return {"cagr": 0.0, "sharpe": 0.0, "max_dd": 0.0,
                "swap_total_pct": 0.0, "monday_gaps": [], "equity": eq}

    cagr = eq[-1] ** (1 / n_years) - 1
    daily_returns = np.diff(eq) / eq[:-1]
    sharpe = (daily_returns.mean() / daily_returns.std() * np.sqrt(365.25)
              if daily_returns.std() > 0 else 0.0)
    peak = np.maximum.accumulate(eq)
    max_dd = float(((peak - eq) / peak).max())

    return {
        "cagr": float(cagr),
        "sharpe": float(sharpe),
        "max_dd": max_dd,
        "swap_total_pct": float(swap_total_pct),
        "weekly_close_cost_pct": float(weekly_close_cost_total),
        "monday_gaps": monday_gaps,
        "equity": eq,
        "n_years": float(n_years),
        "total_return_pct": float(eq[-1] - 1),
    }


def main() -> None:
    logger.info("Fetching BTC-USD daily history 2015-01-01..today")
    bars = fetch_btc(start="2015-01-01")
    logger.info("Fetched %d daily bars (%s -> %s)",
                len(bars),
                bars["timestamp"].iloc[0].date(),
                bars["timestamp"].iloc[-1].date())

    logger.info("Running baseline (hold through weekends)...")
    base = backtest(bars, weekend_flat=False)

    logger.info("Running weekend_flat (close Fri, reopen Mon)...")
    flat = backtest(bars, weekend_flat=True)

    base_live = base["cagr"] * INITIAL_EQUITY * 0.60 * 0.80
    flat_live = flat["cagr"] * INITIAL_EQUITY * 0.60 * 0.80

    base_swap_dollars = base["swap_total_pct"] * INITIAL_EQUITY
    flat_swap_dollars = flat["swap_total_pct"] * INITIAL_EQUITY
    swap_saved = base_swap_dollars - flat_swap_dollars

    flat_gaps = flat["monday_gaps"]
    cum_gap_pct = sum(g["gap_pct"] for g in flat_gaps) * POSITION_SIZE_PCT
    cum_gap_dollars = cum_gap_pct * INITIAL_EQUITY
    if flat_gaps:
        worst_gap = min(flat_gaps, key=lambda g: g["gap_pct"])
        best_gap = max(flat_gaps, key=lambda g: g["gap_pct"])
        avg_gap = float(np.mean([g["gap_pct"] for g in flat_gaps]))
        median_gap = float(np.median([g["gap_pct"] for g in flat_gaps]))
        std_gap = float(np.std([g["gap_pct"] for g in flat_gaps]))
        n_gaps = len(flat_gaps)
        n_neg = sum(1 for g in flat_gaps if g["gap_pct"] < 0)
        n_pos = sum(1 for g in flat_gaps if g["gap_pct"] > 0)
    else:
        worst_gap = best_gap = {"date": "n/a", "gap_pct": 0.0}
        avg_gap = median_gap = std_gap = 0.0
        n_gaps = n_neg = n_pos = 0

    weekly_close_dollars = flat["weekly_close_cost_pct"] * INITIAL_EQUITY

    print("")
    print("=" * 78)
    print("BTC WEEKEND-FLAT vs HOLD-THROUGH (sizing 0.15, MA 30/150, ATR 2.0)")
    print("=" * 78)
    print(f"Window:           {bars['timestamp'].iloc[0].date()} -> {bars['timestamp'].iloc[-1].date()}")
    print(f"Years:            {base['n_years']:.2f}")
    print(f"Swap rate:        -{SWAP_PCT_PER_DAY*100:.4f}%/day (Wed 3x = -{SWAP_PCT_PER_DAY*SWAP_WED_MULT*100:.4f}%)")
    print(f"Weekly cost:      {WEEKLY_REENTRY_BPS:.0f} bps round-trip on close+reopen")
    print("")
    print(f"{'Metric':<28} {'Baseline (Hold)':>18} {'Weekend Flat':>18}")
    print("-" * 78)
    print(f"{'CAGR (gross)':<28} {base['cagr']*100:>17.2f}% {flat['cagr']*100:>17.2f}%")
    print(f"{'Sharpe':<28} {base['sharpe']:>18.2f} {flat['sharpe']:>18.2f}")
    print(f"{'Max DD':<28} {base['max_dd']*100:>17.2f}% {flat['max_dd']*100:>17.2f}%")
    print(f"{'Total return':<28} {base['total_return_pct']*100:>17.1f}% {flat['total_return_pct']*100:>17.1f}%")
    print(f"{'Swap paid (total $)':<28} ${base_swap_dollars:>17,.0f} ${flat_swap_dollars:>17,.0f}")
    print(f"{'Swap paid (annualized $)':<28} ${base_swap_dollars/base['n_years']:>17,.0f} ${flat_swap_dollars/flat['n_years']:>17,.0f}")
    print(f"{'Weekly close costs ($)':<28} {'-':>18} ${weekly_close_dollars:>17,.0f}")
    print(f"{'Weekly close costs ($/yr)':<28} {'-':>18} ${weekly_close_dollars/flat['n_years']:>17,.0f}")
    print(f"{'Net live income ($/yr)':<28} ${base_live:>17,.0f} ${flat_live:>17,.0f}")
    print("-" * 78)
    print(f"Swap saved (total):       ${swap_saved:,.0f}  (${swap_saved/base['n_years']:,.0f}/yr)")
    print(f"Cumulative weekend gap pnl ($, sized): ${cum_gap_dollars:,.0f}")
    print(f"Live income lift ($/yr):  ${flat_live - base_live:+,.0f}")
    print("")
    print(f"Monday gap stats (Fri close -> Mon close, n={n_gaps}):")
    print(f"  Worst gap:        {worst_gap['gap_pct']*100:+.2f}% on {worst_gap['date']}")
    print(f"  Best gap:         {best_gap['gap_pct']*100:+.2f}% on {best_gap['date']}")
    print(f"  Average gap:      {avg_gap*100:+.3f}%")
    print(f"  Median gap:       {median_gap*100:+.3f}%")
    print(f"  Stdev gap:        {std_gap*100:.3f}%")
    print(f"  Negative gaps:    {n_neg} / {n_gaps} ({n_neg/max(n_gaps,1)*100:.1f}%)")
    print(f"  Positive gaps:    {n_pos} / {n_gaps} ({n_pos/max(n_gaps,1)*100:.1f}%)")
    print("=" * 78)


if __name__ == "__main__":
    main()
