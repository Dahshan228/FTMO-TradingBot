"""Wednesday-flat swap mitigation test on BTC.

Question: Wednesday gets a 3x swap charge (broker convention for weekend
rollover). If we close Tuesday close and reopen Thursday close, we skip
that 3x day. Trade-off: skip 1 day's MTM exposure per week.

Baseline (production today): hold through Wed, pay 3x swap that day.
Variant: exit Tuesday close (extra round-trip cost), sit flat Wednesday,
re-enter Thursday close (extra round-trip cost). No swap accrual on Wed.

Cost stack matches production:
  - Round-trip 10 bps + 2*5 slippage = 20 bps per round trip
  - Swap -0.072%/day base; Wednesday 3x convention baked into the
    -0.072% average so we apply 3x on Wed AND base on other days, then
    subtract the equivalent average swap charge to keep total accurate.

Actually cleaner: backtest applies a per-weekday swap multiplier:
  - Mon/Tue/Thu/Fri: 1x BASE_SWAP
  - Wed: 3x BASE_SWAP
  - Sat/Sun: forward-rolled into Wed (so no separate weekend charge)
where BASE_SWAP is calibrated so the average across a typical hold matches
the live measured -0.072%/day.

Includes B6 addon AND main BE lock (current production state).

Run: python -m scripts.test_btc_wednesday_flat
"""
from __future__ import annotations

import logging
from typing import Optional

import numpy as np
import pandas as pd
import yfinance as yf

logging.basicConfig(level=logging.WARNING, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)

FAST_MA = 5
SLOW_MA = 75
ATR_STOP_MULT = 2.0
ATR_WINDOW = 14
POSITION_SIZE_PCT = 0.15

INITIAL_EQUITY = 100_000.0
LIVE_DEGRADATION = 0.60
TRADER_SPLIT = 0.80

COST_ROUND_TRIP_BPS = 10.0
SLIPPAGE_BPS_PER_SIDE = 5.0
COST_ONE_WAY = (COST_ROUND_TRIP_BPS / 2 + SLIPPAGE_BPS_PER_SIDE) / 1e4

# Average measured swap (live 2026-05-08): -0.072%/day
# To produce -0.072%/day average across a 7-day week with Wed=3x:
#   (1+1+3+1+1+0+0) / 7 = 1.0  (Sat/Sun are zero since CFD closed; Wed picks up the extra)
# Actually the cleaner way: 5 weekdays of swap, Wed at 3x, weekends rolled into Wed.
# So weekly swap charge = (1+1+3+1+1) * BASE_SWAP = 7 * BASE_SWAP
# Per-day average = 7 * BASE_SWAP / 5 (only 5 trading days) = 1.4 * BASE_SWAP
# If measured average = -0.072%/day, then BASE_SWAP = 0.072% / 1.4 = -0.0514%/day
BASE_SWAP = 0.000514
SWAP_WED_MULT = 3.0

B6_TRIGGER_ATR = 1.0
B6_ADDON_FRAC = 0.5

DATA_START = "2010-01-01"
DATA_END = "2026-05-11"

SUB_WINDOWS = [
    ("2010-2014", 2010, 2014),
    ("2014-2018", 2014, 2018),
    ("2018-2022", 2018, 2022),
    ("2022-2026", 2022, 2026),
]


def fetch_btc(start: str = DATA_START, end: str = DATA_END) -> pd.DataFrame:
    df = yf.Ticker("BTC-USD").history(start=start, end=end, interval="1d", auto_adjust=False)
    df = df.reset_index()
    df.columns = [str(c).lower() for c in df.columns]
    if "date" in df.columns:
        df = df.rename(columns={"date": "timestamp"})
    df["timestamp"] = pd.to_datetime(df["timestamp"]).dt.tz_localize(None)
    return df[["timestamp", "open", "high", "low", "close"]].dropna().reset_index(drop=True)


def _atr_pct(close, high, low, window=ATR_WINDOW):
    prev_close = close.shift(1)
    tr = pd.concat([high - low, (high - prev_close).abs(),
                    (low - prev_close).abs()], axis=1).max(axis=1)
    return tr.rolling(window=window, min_periods=window).mean() / close


def _atr_price(close, high, low, window=ATR_WINDOW):
    prev_close = close.shift(1)
    tr = pd.concat([high - low, (high - prev_close).abs(),
                    (low - prev_close).abs()], axis=1).max(axis=1)
    return tr.rolling(window=window, min_periods=window).mean()


def _golden_cross(close, fast, slow):
    f = close.rolling(fast).mean()
    s = close.rolling(slow).mean()
    sig = (f > s).astype(float)
    sig.iloc[: slow - 1] = np.nan
    return sig


def _swap_for_weekday(weekday: int) -> float:
    """Swap rate for a given weekday (0=Mon, 2=Wed, 4=Fri, 5=Sat, 6=Sun).

    CFD is closed weekends, so Sat/Sun get 0 swap (forward-rolled into Wed).
    """
    if weekday == 5 or weekday == 6:
        return 0.0
    if weekday == 2:
        return BASE_SWAP * SWAP_WED_MULT
    return BASE_SWAP


def _backtest(
    bars: pd.DataFrame,
    wednesday_flat: bool = False,
    enable_b6: bool = True,
    enable_main_be: bool = True,
) -> dict:
    """Backtest with optional Wednesday-flat strategy + B6 + main BE."""
    df = bars.copy().reset_index(drop=True)
    close = df["close"].values
    low   = df["low"].values
    n = len(df)
    weekdays = pd.to_datetime(df["timestamp"]).dt.weekday.values

    atr_pct_s = _atr_pct(df["close"], df["high"], df["low"])
    atr_price_s = _atr_price(df["close"], df["high"], df["low"])
    sig = _golden_cross(df["close"], FAST_MA, SLOW_MA).values

    daily_net = np.zeros(n)

    in_position = False
    entry_bar = -1
    entry_price = 0.0
    entry_atr_pct_v = 0.0
    entry_atr_price_v = 0.0
    main_stop_price = 0.0
    main_be_fired = False
    b6_fired = False
    b6_entry_price = 0.0

    # Wed-flat state: True when we forcibly exited for Wednesday and want to
    # re-enter Thursday at close, regardless of crossover signal.
    wed_flat_active = False

    trades = []
    wed_flat_exits = 0

    start_i = max(SLOW_MA, ATR_WINDOW + 1)

    for i in range(start_i, n):
        prev_close = close[i - 1]
        cur_close  = close[i]
        cur_sig    = sig[i] if not np.isnan(sig[i]) else 0.0
        cur_atr_pct = float(atr_pct_s.iloc[i]) if not np.isnan(atr_pct_s.iloc[i]) else 0.0
        cur_atr_price = float(atr_price_s.iloc[i]) if not np.isnan(atr_price_s.iloc[i]) else 0.0
        cur_weekday = int(weekdays[i])
        is_wednesday = (cur_weekday == 2)
        is_tuesday = (cur_weekday == 1)
        is_thursday = (cur_weekday == 3)

        if not in_position:
            # Re-entry: prefer wed_flat_active (force reopen Thursday) over
            # standard golden cross.
            should_enter = (cur_sig == 1.0 and cur_atr_pct > 0)
            if wednesday_flat and wed_flat_active and is_thursday and should_enter:
                # Re-enter at Thursday's close
                in_position = True
                entry_bar = i
                entry_price = cur_close
                entry_atr_pct_v = cur_atr_pct
                entry_atr_price_v = cur_atr_price
                main_stop_price = entry_price * (1.0 - ATR_STOP_MULT * entry_atr_pct_v)
                main_be_fired = False
                b6_fired = False
                b6_entry_price = 0.0
                wed_flat_active = False
                daily_net[i] -= COST_ONE_WAY * POSITION_SIZE_PCT
            elif should_enter and not wed_flat_active:
                in_position = True
                entry_bar = i
                entry_price = cur_close
                entry_atr_pct_v = cur_atr_pct
                entry_atr_price_v = cur_atr_price
                main_stop_price = entry_price * (1.0 - ATR_STOP_MULT * entry_atr_pct_v)
                main_be_fired = False
                b6_fired = False
                b6_entry_price = 0.0
                daily_net[i] -= COST_ONE_WAY * POSITION_SIZE_PCT
            continue

        # In position: check exits
        exit_reason = None
        fill_price = cur_close
        marginal_ret = (cur_close - prev_close) / prev_close

        # Wednesday-flat: force exit Tuesday close (before Wed swap accrual)
        # The Tuesday bar is the LAST chance to exit before Wednesday's 3x swap.
        if wednesday_flat and is_tuesday:
            exit_reason = "wed_flat_exit"
            wed_flat_exits += 1
            wed_flat_active = True

        # Standard exit checks (these can override wed_flat_exit if stop fires)
        if low[i] < main_stop_price:
            exit_reason = "main_stop"
            fill_price = main_stop_price
            marginal_ret = (main_stop_price - prev_close) / prev_close
            wed_flat_active = False  # signal-driven exit overrides
        elif cur_sig == 0.0:
            exit_reason = "death_cross"
            wed_flat_active = False

        # Apply MTM + swap (weekday-aware)
        weekday_swap = _swap_for_weekday(cur_weekday)
        daily_net[i] += (
            marginal_ret * POSITION_SIZE_PCT
            - weekday_swap * POSITION_SIZE_PCT
        )

        # B6 addon layer
        addon_size = POSITION_SIZE_PCT * B6_ADDON_FRAC
        if enable_b6 and b6_fired:
            if exit_reason is not None:
                addon_fill = fill_price
                addon_raw_pnl = (addon_fill - b6_entry_price) / b6_entry_price
                addon_gross = max(addon_raw_pnl, 0.0) * addon_size
                daily_net[i] += addon_gross - weekday_swap * addon_size
                daily_net[i] -= COST_ONE_WAY * addon_size
            else:
                daily_net[i] += (
                    marginal_ret * addon_size - weekday_swap * addon_size
                )

        if exit_reason is not None:
            daily_net[i] -= COST_ONE_WAY * POSITION_SIZE_PCT
            trades.append({
                "entry_bar": entry_bar, "exit_bar": i,
                "entry_price": entry_price, "exit_price": fill_price,
                "pnl_pct": (fill_price - entry_price) / entry_price,
                "reason": exit_reason,
            })
            in_position = False
            entry_bar = -1
            entry_price = 0.0
            main_be_fired = False
            b6_fired = False
            b6_entry_price = 0.0
        else:
            # B6 fire check
            if enable_b6 and not b6_fired and entry_atr_price_v > 0:
                unrealized_atr = (cur_close - entry_price) / entry_atr_price_v
                if unrealized_atr >= B6_TRIGGER_ATR:
                    b6_fired = True
                    b6_entry_price = cur_close
                    daily_net[i] -= COST_ONE_WAY * addon_size
            # Main BE fire check
            if (enable_main_be and not main_be_fired
                    and entry_atr_price_v > 0):
                unrealized_atr = (cur_close - entry_price) / entry_atr_price_v
                if unrealized_atr >= B6_TRIGGER_ATR and main_stop_price < entry_price:
                    main_stop_price = entry_price
                    main_be_fired = True

    ts = pd.DatetimeIndex(df["timestamp"])
    daily_net_s = pd.Series(daily_net)
    eq = (1.0 + daily_net_s).cumprod().values
    n_years = n / 365.25
    cagr = float(eq[-1]) ** (1.0 / max(n_years, 1e-9)) - 1.0
    sharpe = (
        daily_net.mean() / daily_net.std() * np.sqrt(365.25)
        if daily_net.std() > 0 else 0.0
    )
    peak = np.maximum.accumulate(eq)
    max_dd = float(((peak - eq) / peak).max())
    live_income = cagr * INITIAL_EQUITY * LIVE_DEGRADATION * TRADER_SPLIT

    by_year = daily_net_s.groupby(ts.year)
    yearly_ret = by_year.apply(lambda r: float((1.0 + r).prod() - 1.0))

    return {
        "cagr": cagr, "sharpe": sharpe, "max_dd": max_dd,
        "live_income": live_income, "n_trades": len(trades),
        "wed_flat_exits": wed_flat_exits, "yearly_ret": yearly_ret,
    }


def _sub_window_live_income(yearly_ret, start_yr, end_yr):
    sub = yearly_ret[(yearly_ret.index >= start_yr) & (yearly_ret.index < end_yr)]
    if len(sub) == 0:
        return 0.0
    n_years = end_yr - start_yr
    cagr = float((1.0 + sub).prod()) ** (1.0 / max(n_years, 1)) - 1.0
    return cagr * INITIAL_EQUITY * LIVE_DEGRADATION * TRADER_SPLIT


def main():
    print("=" * 92)
    print("WEDNESDAY-FLAT SWAP MITIGATION ON BTC")
    print("=" * 92)
    print(f"  Base swap: {BASE_SWAP*100:.4f}%/day  Wed mult: {SWAP_WED_MULT}x")
    print(f"  Effective avg swap: {BASE_SWAP * (1+1+SWAP_WED_MULT+1+1) / 5 * 100:.4f}%/day")
    print(f"  Includes: B6 addon (enabled), main BE @ +1 ATR (enabled)")
    print()

    bars = fetch_btc()
    print(f"  Loaded {len(bars)} bars\n")

    # Baseline (no Wed-flat) — current production
    base = _backtest(bars, wednesday_flat=False)
    print(f"  PRODUCTION TODAY (hold-through, B6 + main BE on):")
    print(f"    live ${base['live_income']:,.0f}/yr  Sharpe {base['sharpe']:.3f}  "
          f"MaxDD {base['max_dd']:.2%}  trades {base['n_trades']}\n")

    # Wed-flat variant
    wf = _backtest(bars, wednesday_flat=True)
    delta = wf["live_income"] - base["live_income"]
    dd_delta = wf["max_dd"] - base["max_dd"]
    print(f"  WEDNESDAY-FLAT (exit Tue close, reopen Thu close):")
    print(f"    live ${wf['live_income']:,.0f}/yr  Sharpe {wf['sharpe']:.3f}  "
          f"MaxDD {wf['max_dd']:.2%}  trades {wf['n_trades']}  "
          f"wed_exits={wf['wed_flat_exits']}")
    print(f"    Delta: {delta:+,.0f}/yr @$100K ({delta*2:+,.0f} @$200K)  "
          f"DD {dd_delta:+.2%}")

    print()
    print(f"  Sub-window:")
    print(f"  {'Window':<14} {'Baseline':>10} {'Wed-flat':>10} {'Delta':>11}")
    print("  " + "-" * 50)
    base_sw = {n: _sub_window_live_income(base["yearly_ret"], s, e)
               for n, s, e in SUB_WINDOWS}
    wf_sw = {n: _sub_window_live_income(wf["yearly_ret"], s, e)
             for n, s, e in SUB_WINDOWS}
    sw_pos = 0
    for n, s, e in SUB_WINDOWS:
        b = base_sw[n]
        w = wf_sw[n]
        d = w - b
        ok = "yes" if d >= 0 else "NO"
        if d >= 0:
            sw_pos += 1
        print(f"  {n:<14} {b:>10,.0f} {w:>10,.0f} {d:>+11,.0f}")

    print()
    print("=" * 92)
    print("WEDNESDAY-FLAT PASS/FAIL")
    print("=" * 92)
    pass_income = delta > 50
    pass_subwins = sw_pos >= 3
    pass_dd = dd_delta <= 0.01
    verdict = "PASS" if (pass_income and pass_subwins and pass_dd) else "FAIL"
    print(f"  Delta $/yr @$100K:  {delta:+,.0f}    (need > +$50)  {'PASS' if pass_income else 'FAIL'}")
    print(f"  Sub-wins positive:  {sw_pos}/4         (need >= 3)    {'PASS' if pass_subwins else 'FAIL'}")
    print(f"  MaxDD delta:        {dd_delta:+.2%}      (need <= +1pp) {'PASS' if pass_dd else 'FAIL'}")
    print()
    print(f"  VERDICT: {verdict}")
    print("=" * 92)

    print()
    print("Year-by-year:")
    print(f"  {'Year':<6} {'Baseline':>10} {'Wed-flat':>10} {'Delta':>11}")
    print("  " + "-" * 42)
    all_years = sorted(set(base["yearly_ret"].index) | set(wf["yearly_ret"].index))
    for yr in all_years:
        b = base["yearly_ret"].get(yr, 0.0)
        w = wf["yearly_ret"].get(yr, 0.0)
        d = f"{w-b:+.2%}"
        print(f"  {yr:<6} {b:>10.2%} {w:>10.2%} {d:>11}")


if __name__ == "__main__":
    main()
