"""MFE-anchored ratchet on BTC bot: lock in profit on extended moves
without clipping the trend's right tail.

Problem this addresses: BTC moves +N ATR in our favor, then retraces to
break-even or worse. Static ATR stop never moves, so all unrealized
profit is given back. We want to lock in *some* of the move once it has
extended far enough, while still letting parabolic moves run.

Mechanism: track max favorable excursion (MFE) in ATR units since entry.
Once MFE >= K1 ATR, set a floor at:

    floor_price = entry_price + (MFE_atr_units - K2) * entry_atr_price

Floor only moves UP (never relaxes). Below the K1 activation threshold,
the original 2x ATR static stop applies (no change to small-move
dynamics — won't trigger on +1 ATR noise that B6 is already designed for).

Why this respects trend-following:
  - Parabolic trade (2017-style) clears K1 fast and floor rises with new
    MFE highs; we still capture the meat of the move.
  - Clip lands on failed extensions (went +3 ATR, never made new highs,
    retraced) — by definition not the big winners.
  - K2 tunes how much of the MFE we give back.

Distinction from prior failed tests:
  - Test #13 (pyramiding): stacked ATR stops on each add, accumulating
    drawdown. This is a single stop on the main position only.
  - This is NOT a trailing stop in the classic sense — classic trailing
    moves on every new close. The ratchet is one-shot activated at K1,
    then tracks MFE only.

Cost model identical to test_btc_b6.py:
  - Round-trip: 10 bps + 2*5 slippage = 20 bps
  - Swap: -0.072%/day (measured live 2026-05-08, +20% vs original model)

Walk-forward: 4 sub-windows 2010-2014, 2014-2018, 2018-2022, 2022-2026.

Run: python -m scripts.test_btc_mfe_ratchet
"""
from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Optional

import numpy as np
import pandas as pd
import yfinance as yf

logging.basicConfig(level=logging.WARNING, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)

# Production BTC params (from settings.yaml)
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

SWAP_PCT_PER_DAY = 0.00072  # measured live, matches test_btc_b6

DATA_START = "2010-01-01"
DATA_END = "2026-05-11"

SUB_WINDOWS = [
    ("2010-2014", 2010, 2014),
    ("2014-2018", 2014, 2018),
    ("2018-2022", 2018, 2022),
    ("2022-2026", 2022, 2026),
]

# (K1_activation_atr, K2_giveback_atr, label, allow_reentry_if_gc_up)
# K2=None means "break-even only" — one-shot move stop to entry, no ratcheting.
RATCHET_CONFIGS = [
    (3.0, 2.0, "K1=3.0 K2=2.0", False),
    (4.0, 2.0, "K1=4.0 K2=2.0", False),
    (5.0, 2.0, "K1=5.0 K2=2.0", False),
    (6.0, 3.0, "K1=6.0 K2=3.0", False),
    (8.0, 4.0, "K1=8.0 K2=4.0 (mega)", False),
    # Break-even only (K2 ignored, stop -> entry)
    (3.0, None, "K1=3.0 BE only", False),
    (5.0, None, "K1=5.0 BE only", False),
    (7.0, None, "K1=7.0 BE only", False),
    # With same-day re-entry on GC-still-up
    (3.0, 1.5, "K1=3.0 K2=1.5 +reentry", True),
    (4.0, 2.0, "K1=4.0 K2=2.0 +reentry", True),
    (5.0, 2.0, "K1=5.0 K2=2.0 +reentry", True),
]


def fetch_btc(start: str = DATA_START, end: str = DATA_END) -> pd.DataFrame:
    df = yf.Ticker("BTC-USD").history(
        start=start, end=end, interval="1d", auto_adjust=False,
    )
    df = df.reset_index()
    df.columns = [str(c).lower() for c in df.columns]
    if "date" in df.columns:
        df = df.rename(columns={"date": "timestamp"})
    df["timestamp"] = pd.to_datetime(df["timestamp"]).dt.tz_localize(None)
    return df[["timestamp", "open", "high", "low", "close"]].dropna().reset_index(drop=True)


def _atr_pct(close: pd.Series, high: pd.Series, low: pd.Series,
             window: int = ATR_WINDOW) -> pd.Series:
    prev_close = close.shift(1)
    tr = pd.concat(
        [high - low, (high - prev_close).abs(), (low - prev_close).abs()],
        axis=1,
    ).max(axis=1)
    return tr.rolling(window=window, min_periods=window).mean() / close


def _atr_price(close: pd.Series, high: pd.Series, low: pd.Series,
               window: int = ATR_WINDOW) -> pd.Series:
    prev_close = close.shift(1)
    tr = pd.concat(
        [high - low, (high - prev_close).abs(), (low - prev_close).abs()],
        axis=1,
    ).max(axis=1)
    return tr.rolling(window=window, min_periods=window).mean()


def _golden_cross(close: pd.Series, fast: int, slow: int) -> pd.Series:
    f = close.rolling(fast).mean()
    s = close.rolling(slow).mean()
    sig = (f > s).astype(float)
    sig.iloc[: slow - 1] = np.nan
    return sig


@dataclass
class TradeRecord:
    entry_bar: int
    exit_bar: int
    entry_price: float
    exit_price: float
    entry_atr_price: float
    pnl_pct: float
    reason: str
    mfe_atr_units: float       # peak MFE observed (close-based, ATR units from entry)
    ratchet_activated: bool


def _backtest(
    bars: pd.DataFrame,
    K1: Optional[float] = None,   # None = baseline
    K2: Optional[float] = None,   # None + K1 set = break-even only
    allow_reentry: bool = False,  # re-enter next bar if GC still up after ratchet exit
) -> dict:
    """Single-pass BTC backtest.

    Baseline (K1=None): static 2x ATR stop, exit on death cross.
    Ratchet (K1+K2 set): MFE-anchored ratchet stacked on top of static stop.
    """
    df = bars.copy().reset_index(drop=True)
    close = df["close"].values
    high  = df["high"].values
    low   = df["low"].values
    n = len(df)

    atr_pct_s = _atr_pct(df["close"], df["high"], df["low"])
    atr_price_s = _atr_price(df["close"], df["high"], df["low"])
    sig = _golden_cross(df["close"], FAST_MA, SLOW_MA).values

    daily_net = np.zeros(n)
    daily_size = np.zeros(n)

    in_position = False
    entry_bar = -1
    entry_price = 0.0
    entry_atr_pct_v = 0.0
    entry_atr_price_v = 0.0
    static_stop_price = 0.0
    mfe_atr_units = 0.0
    ratchet_active = False
    ratchet_floor_price = 0.0
    pending_reentry = False  # set after ratchet exit if GC still up
    trades: list[TradeRecord] = []
    n_reentries = 0

    start_i = max(SLOW_MA, ATR_WINDOW + 1)

    for i in range(start_i, n):
        prev_close = close[i - 1]
        cur_close  = close[i]
        cur_sig    = sig[i] if not np.isnan(sig[i]) else 0.0
        cur_atr_pct = float(atr_pct_s.iloc[i]) if not np.isnan(atr_pct_s.iloc[i]) else 0.0
        cur_atr_price = float(atr_price_s.iloc[i]) if not np.isnan(atr_price_s.iloc[i]) else 0.0

        if not in_position:
            # Re-entry takes precedence: if we ratchet-exited last bar and GC still up,
            # re-enter today at cur_close.
            should_enter = (cur_sig == 1.0 and cur_atr_pct > 0)
            is_reentry = False
            if pending_reentry and should_enter:
                is_reentry = True
                pending_reentry = False
            if should_enter:
                in_position = True
                entry_bar = i
                entry_price = cur_close
                entry_atr_pct_v = cur_atr_pct
                entry_atr_price_v = cur_atr_price
                static_stop_price = entry_price * (1.0 - ATR_STOP_MULT * entry_atr_pct_v)
                mfe_atr_units = 0.0
                ratchet_active = False
                ratchet_floor_price = 0.0
                daily_net[i] -= COST_ONE_WAY * POSITION_SIZE_PCT
                if is_reentry:
                    n_reentries += 1
            else:
                # GC went down before we could re-enter — cancel the pending flag.
                pending_reentry = False
            daily_size[i] = POSITION_SIZE_PCT if in_position else 0.0
            continue

        # In position: determine effective stop for THIS bar.
        # Floor was set by yesterday's close MFE — we react at today's low.
        effective_stop = static_stop_price
        if K1 is not None and ratchet_active:
            effective_stop = max(static_stop_price, ratchet_floor_price)

        exit_reason = None
        fill_price = cur_close
        marginal_ret = (cur_close - prev_close) / prev_close

        if low[i] < effective_stop:
            # Stop fired. Reason depends on which stop was active.
            if K1 is not None and ratchet_active and effective_stop == ratchet_floor_price:
                exit_reason = "ratchet"
            else:
                exit_reason = "atr_stop"
            fill_price = effective_stop
            marginal_ret = (effective_stop - prev_close) / prev_close
        elif cur_sig == 0.0:
            exit_reason = "death_cross"

        # Book P&L for the bar
        daily_net[i] += (
            marginal_ret * POSITION_SIZE_PCT
            - SWAP_PCT_PER_DAY * POSITION_SIZE_PCT
        )

        if exit_reason is not None:
            daily_net[i] -= COST_ONE_WAY * POSITION_SIZE_PCT
            trades.append(TradeRecord(
                entry_bar=entry_bar,
                exit_bar=i,
                entry_price=entry_price,
                exit_price=fill_price,
                entry_atr_price=entry_atr_price_v,
                pnl_pct=(fill_price - entry_price) / entry_price,
                reason=exit_reason,
                mfe_atr_units=mfe_atr_units,
                ratchet_activated=ratchet_active,
            ))
            # Same-day re-entry: only if ratchet caused the exit AND GC still up.
            if allow_reentry and exit_reason == "ratchet" and cur_sig == 1.0:
                pending_reentry = True
            in_position = False
            entry_bar = -1
            entry_price = 0.0
            mfe_atr_units = 0.0
            ratchet_active = False
            ratchet_floor_price = 0.0
        else:
            # Update MFE based on today's close, possibly activate / raise ratchet/BE.
            if entry_atr_price_v > 0:
                cur_unrealized_atr = (cur_close - entry_price) / entry_atr_price_v
                if cur_unrealized_atr > mfe_atr_units:
                    mfe_atr_units = cur_unrealized_atr
                    if K1 is not None and mfe_atr_units >= K1:
                        ratchet_active = True
                        if K2 is None:
                            # BE-only: move stop to entry, never further.
                            new_floor = entry_price
                        else:
                            new_floor = entry_price + (mfe_atr_units - K2) * entry_atr_price_v
                        if new_floor > ratchet_floor_price:
                            ratchet_floor_price = new_floor

        daily_size[i] = POSITION_SIZE_PCT if in_position else 0.0

    ts = pd.DatetimeIndex(df["timestamp"])
    daily_net_s = pd.Series(daily_net)
    eq = (1.0 + daily_net_s).cumprod().values
    n_years = n / 365.25
    cagr = float(eq[-1]) ** (1.0 / max(n_years, 1e-9)) - 1.0

    sharpe = (
        daily_net.mean() / daily_net.std() * np.sqrt(365.25)
        if daily_net.std() > 0
        else 0.0
    )
    peak = np.maximum.accumulate(eq)
    max_dd = float(((peak - eq) / peak).max())

    live_income = cagr * INITIAL_EQUITY * LIVE_DEGRADATION * TRADER_SPLIT

    by_year = daily_net_s.groupby(ts.year)
    yearly_ret = by_year.apply(lambda r: float((1.0 + r).prod() - 1.0))

    # MFE-capture analysis on winning trades
    n_big_winners = 0       # MFE >= 5 ATR
    big_winner_mfe_sum = 0.0
    big_winner_captured_sum = 0.0
    ratchet_exits = sum(1 for t in trades if t.reason == "ratchet")
    n_giveback_trades = 0   # trades that gave back > 50% of MFE
    total_giveback_atr = 0.0
    for t in trades:
        captured_atr = (t.exit_price - t.entry_price) / t.entry_atr_price if t.entry_atr_price > 0 else 0.0
        if t.mfe_atr_units >= 5.0:
            n_big_winners += 1
            big_winner_mfe_sum += t.mfe_atr_units
            big_winner_captured_sum += max(captured_atr, 0.0)
        if t.mfe_atr_units >= 1.0:
            giveback = t.mfe_atr_units - captured_atr
            if giveback > 0.5 * t.mfe_atr_units:
                n_giveback_trades += 1
            total_giveback_atr += max(giveback, 0.0)

    big_winner_capture_ratio = (
        big_winner_captured_sum / big_winner_mfe_sum if big_winner_mfe_sum > 0 else 0.0
    )
    avg_giveback_atr = total_giveback_atr / max(len(trades), 1)

    return {
        "cagr": cagr,
        "sharpe": sharpe,
        "max_dd": max_dd,
        "live_income": live_income,
        "n_trades": len(trades),
        "yearly_ret": yearly_ret,
        "daily_net": daily_net,
        "trades": trades,
        "ratchet_exits": ratchet_exits,
        "n_big_winners": n_big_winners,
        "big_winner_capture_ratio": big_winner_capture_ratio,
        "n_giveback_trades": n_giveback_trades,
        "avg_giveback_atr": avg_giveback_atr,
        "n_reentries": n_reentries,
    }


def _sub_window_live_income(yearly_ret: pd.Series, start_yr: int, end_yr: int) -> float:
    sub = yearly_ret[(yearly_ret.index >= start_yr) & (yearly_ret.index < end_yr)]
    if len(sub) == 0:
        return 0.0
    n_years = end_yr - start_yr
    cagr = float((1.0 + sub).prod()) ** (1.0 / max(n_years, 1)) - 1.0
    return cagr * INITIAL_EQUITY * LIVE_DEGRADATION * TRADER_SPLIT


def main():
    print("=" * 92)
    print("MFE-ANCHORED RATCHET ON BTC BOT")
    print("=" * 92)
    print(f"  Base params: {FAST_MA}/{SLOW_MA} MA, {ATR_STOP_MULT}x ATR static stop, "
          f"{POSITION_SIZE_PCT*100:.0f}% size")
    print(f"  Swap: {SWAP_PCT_PER_DAY*100:.4f}%/day  Cost: {COST_ROUND_TRIP_BPS}+{SLIPPAGE_BPS_PER_SIDE*2}bps RT")
    print(f"  Ratchet activates at +K1 ATR MFE; floor = entry + (MFE - K2) * ATR_entry")
    print()

    print("Fetching BTC-USD from yfinance...")
    bars = fetch_btc()
    print(f"  Loaded {len(bars)} bars: {bars['timestamp'].iloc[0].date()} -> {bars['timestamp'].iloc[-1].date()}")
    print()

    print("Running baseline (no ratchet)...")
    baseline = _backtest(bars, K1=None)
    print(f"  Baseline: CAGR {baseline['cagr']:.2%}  Sharpe {baseline['sharpe']:.3f}  "
          f"MaxDD {baseline['max_dd']:.2%}  live ${baseline['live_income']:,.0f}/yr  "
          f"trades {baseline['n_trades']}")
    print(f"  Baseline big winners (MFE>=5 ATR): {baseline['n_big_winners']}  "
          f"capture {baseline['big_winner_capture_ratio']:.1%}  "
          f"avg giveback {baseline['avg_giveback_atr']:.2f} ATR")
    print()

    base_sw = {
        name: _sub_window_live_income(baseline["yearly_ret"], s, e)
        for name, s, e in SUB_WINDOWS
    }

    print("Running ratchet variants...")
    print()
    header = (f"  {'Config':<26} {'live$/yr':>9} {'delta':>8} {'Sharpe':>7} "
              f"{'MaxDD':>6} {'big%':>5} {'rExit':>6} {'rEntry':>7} {'gvAtr':>6}")
    print(header)
    print("  " + "-" * 82)

    results: dict[str, dict] = {}
    for K1, K2, label, allow_re in RATCHET_CONFIGS:
        r = _backtest(bars, K1=K1, K2=K2, allow_reentry=allow_re)
        delta = r["live_income"] - baseline["live_income"]
        d_str = f"{delta:+,.0f}"
        big_pct = f"{r['big_winner_capture_ratio']:.0%}"
        print(f"  {label:<26} {r['live_income']:>9,.0f} {d_str:>8} {r['sharpe']:>7.3f} "
              f"{r['max_dd']:>6.1%} {big_pct:>5} {r['ratchet_exits']:>6} "
              f"{r['n_reentries']:>7} {r['avg_giveback_atr']:>6.2f}")
        results[label] = r

    # Best by live income
    best_label = max(results, key=lambda lb: results[lb]["live_income"])
    best = results[best_label]
    delta_best = best["live_income"] - baseline["live_income"]
    dd_delta = best["max_dd"] - baseline["max_dd"]
    capture_loss = baseline["big_winner_capture_ratio"] - best["big_winner_capture_ratio"]

    print()
    print(f"  Best by live income: {best_label}")
    print()
    print("  Sub-window live $/yr comparison (baseline vs best):")
    print(f"  {'Window':<14} {'Baseline':>10} {'Best':>10} {'Delta':>11} {'Pass?':>6}")
    print("  " + "-" * 55)
    sw_positive = 0
    for name, s, e in SUB_WINDOWS:
        base_inc = base_sw[name]
        best_inc = _sub_window_live_income(best["yearly_ret"], s, e)
        d = best_inc - base_inc
        ok = "yes" if d >= 0 else "NO"
        if d >= 0:
            sw_positive += 1
        d_str = f"{d:+,.0f}"
        print(f"  {name:<14} {base_inc:>10,.0f} {best_inc:>10,.0f} {d_str:>11} {ok:>6}")

    print()
    print("=" * 92)
    print("MFE RATCHET PASS/FAIL VERDICT (best variant)")
    print("=" * 92)
    pass_income = delta_best > 100              # > +$100/yr at $100K
    pass_subwins = sw_positive >= 3             # >= 3/4 sub-windows positive
    pass_dd = dd_delta <= 0.01                  # max DD doesn't worsen by > 1pp
    pass_right_tail = capture_loss <= 0.10      # big-winner capture loss <= 10pp

    verdict = "PASS" if (pass_income and pass_subwins and pass_dd and pass_right_tail) else "FAIL"
    print(f"  Best config:        {best_label}")
    print(f"  delta $/yr @$100K:  {delta_best:+,.0f}    (need > +$100)  {'PASS' if pass_income else 'FAIL'}")
    print(f"  delta $/yr @$200K:  {delta_best*2:+,.0f}    (informational)")
    print(f"  Sub-wins positive:  {sw_positive}/4           (need >= 3)    {'PASS' if pass_subwins else 'FAIL'}")
    print(f"  MaxDD delta:        {dd_delta:+.2%}          (need <= +1pp) {'PASS' if pass_dd else 'FAIL'}")
    print(f"  Big-winner capture: {best['big_winner_capture_ratio']:.0%} (baseline {baseline['big_winner_capture_ratio']:.0%})  "
          f"loss {capture_loss:+.0%}  (need <= +10pp)  {'PASS' if pass_right_tail else 'FAIL'}")
    print(f"  Avg giveback ATR:   {best['avg_giveback_atr']:.2f} (baseline {baseline['avg_giveback_atr']:.2f})")
    print(f"  Ratchet exits:      {best['ratchet_exits']} of {best['n_trades']} trades")
    print()
    print(f"  VERDICT: {verdict}")
    print()
    print("  Pass criteria rationale:")
    print("    income > $100/yr   — must move the needle vs $5,750/yr base BTC")
    print("    >=3/4 sub-windows  — not a regime-specific fluke")
    print("    DD <= +1pp         — doesn't worsen tail risk")
    print("    capture loss <=10pp — preserves right-tail upside")
    print("=" * 92)

    print()
    print("Year-by-year BTC net return: baseline vs best ratchet")
    print(f"  {'Year':<6} {'Baseline':>10} {'Best':>10} {'Delta':>11}")
    print("  " + "-" * 40)
    all_years = sorted(set(baseline["yearly_ret"].index) | set(best["yearly_ret"].index))
    for yr in all_years:
        b = baseline["yearly_ret"].get(yr, 0.0)
        x = best["yearly_ret"].get(yr, 0.0)
        delta_yr = f"{x-b:+.2%}"
        print(f"  {yr:<6} {b:>10.2%} {x:>10.2%} {delta_yr:>11}")

    return verdict, best_label, delta_best


if __name__ == "__main__":
    main()
