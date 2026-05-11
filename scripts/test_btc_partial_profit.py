"""Partial profit-taking on BTC bot: close X% at +N ATR, let remainder ride.

Different from MFE ratchet (which fully exits and creates whipsaw): partial
profit reduces position size but keeps the remainder participating in the
trend. The remainder rides the original 2x ATR static stop.

Mechanism:
  - Track unrealized profit in ATR units.
  - Once profit >= +N ATR, close X% of position at current price.
  - Remaining (1-X) of position keeps original static stop and continues until
    death cross or static stop fires.
  - Only ONE partial close per trade (no second skim).

Hypothesis: by NOT exiting fully, we avoid the whipsaw cost that killed the
ratchet test, while still locking in concrete profit on the part we close.

Run: python -m scripts.test_btc_partial_profit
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
SWAP_PCT_PER_DAY = 0.00072

DATA_START = "2010-01-01"
DATA_END = "2026-05-11"

SUB_WINDOWS = [
    ("2010-2014", 2010, 2014),
    ("2014-2018", 2014, 2018),
    ("2018-2022", 2018, 2022),
    ("2022-2026", 2022, 2026),
]

# (profit_threshold_atr, close_fraction, label)
PP_CONFIGS = [
    (2.0, 0.25, "N=2 close 25%"),
    (2.0, 0.50, "N=2 close 50%"),
    (3.0, 0.25, "N=3 close 25%"),
    (3.0, 0.50, "N=3 close 50%"),
    (3.0, 0.75, "N=3 close 75%"),
    (5.0, 0.25, "N=5 close 25%"),
    (5.0, 0.50, "N=5 close 50%"),
    (5.0, 0.75, "N=5 close 75%"),
    (7.0, 0.50, "N=7 close 50%"),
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
    pnl_pct: float
    reason: str
    partial_fired: bool
    partial_price: float
    partial_atr_at_fire: float


def _backtest(
    bars: pd.DataFrame,
    profit_thr_atr: Optional[float] = None,
    close_frac: float = 0.0,
) -> dict:
    """Single-pass BTC backtest with optional partial profit-taking.

    profit_thr_atr=None → baseline.
    profit_thr_atr=N, close_frac=X → close X% at +N ATR, keep rest on static stop.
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
    cur_size_pct = 0.0
    partial_fired = False
    partial_price = 0.0
    partial_atr = 0.0
    trades: list[TradeRecord] = []
    n_partials = 0

    start_i = max(SLOW_MA, ATR_WINDOW + 1)

    for i in range(start_i, n):
        prev_close = close[i - 1]
        cur_close  = close[i]
        cur_sig    = sig[i] if not np.isnan(sig[i]) else 0.0
        cur_atr_pct = float(atr_pct_s.iloc[i]) if not np.isnan(atr_pct_s.iloc[i]) else 0.0
        cur_atr_price = float(atr_price_s.iloc[i]) if not np.isnan(atr_price_s.iloc[i]) else 0.0

        if not in_position:
            if cur_sig == 1.0 and cur_atr_pct > 0:
                in_position = True
                entry_bar = i
                entry_price = cur_close
                entry_atr_pct_v = cur_atr_pct
                entry_atr_price_v = cur_atr_price
                static_stop_price = entry_price * (1.0 - ATR_STOP_MULT * entry_atr_pct_v)
                cur_size_pct = POSITION_SIZE_PCT
                partial_fired = False
                partial_price = 0.0
                partial_atr = 0.0
                daily_net[i] -= COST_ONE_WAY * cur_size_pct
            daily_size[i] = cur_size_pct if in_position else 0.0
            continue

        # In position
        exit_reason = None
        fill_price = cur_close
        marginal_ret = (cur_close - prev_close) / prev_close

        if low[i] < static_stop_price:
            exit_reason = "atr_stop"
            fill_price = static_stop_price
            marginal_ret = (static_stop_price - prev_close) / prev_close
        elif cur_sig == 0.0:
            exit_reason = "death_cross"

        # Book bar P&L on current size (post-partial-close size)
        daily_net[i] += (
            marginal_ret * cur_size_pct
            - SWAP_PCT_PER_DAY * cur_size_pct
        )

        if exit_reason is not None:
            # Exit cost on remaining size
            daily_net[i] -= COST_ONE_WAY * cur_size_pct
            trades.append(TradeRecord(
                entry_bar=entry_bar,
                exit_bar=i,
                entry_price=entry_price,
                exit_price=fill_price,
                pnl_pct=(fill_price - entry_price) / entry_price,
                reason=exit_reason,
                partial_fired=partial_fired,
                partial_price=partial_price if partial_fired else 0.0,
                partial_atr_at_fire=partial_atr if partial_fired else 0.0,
            ))
            in_position = False
            entry_bar = -1
            entry_price = 0.0
            cur_size_pct = 0.0
            partial_fired = False
            partial_price = 0.0
            partial_atr = 0.0
            daily_size[i] = 0.0
            continue

        # Check partial profit trigger AFTER static/cross exits.
        # Triggers off close-based unrealized.
        if (profit_thr_atr is not None and not partial_fired
                and entry_atr_price_v > 0):
            unrealized_atr = (cur_close - entry_price) / entry_atr_price_v
            if unrealized_atr >= profit_thr_atr:
                partial_fired = True
                partial_price = cur_close
                partial_atr = unrealized_atr
                n_partials += 1
                # The partial closes at cur_close. cur_size_pct is reduced.
                # The PnL on the closed portion is already booked in today's MTM
                # via the marginal_ret line above (it was open going into today).
                # We just pay the exit cost on the closed fraction.
                closed_size = cur_size_pct * close_frac
                daily_net[i] -= COST_ONE_WAY * closed_size
                cur_size_pct -= closed_size

        daily_size[i] = cur_size_pct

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
        "cagr": cagr,
        "sharpe": sharpe,
        "max_dd": max_dd,
        "live_income": live_income,
        "n_trades": len(trades),
        "n_partials": n_partials,
        "yearly_ret": yearly_ret,
        "trades": trades,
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
    print("PARTIAL PROFIT-TAKING ON BTC BOT")
    print("=" * 92)
    print(f"  Base: {FAST_MA}/{SLOW_MA} MA, {ATR_STOP_MULT}x ATR static, {POSITION_SIZE_PCT*100:.0f}% size")
    print(f"  Mechanism: at +N ATR profit, close X% of position. Remainder rides static stop.")
    print()

    print("Fetching BTC-USD...")
    bars = fetch_btc()
    print(f"  Loaded {len(bars)} bars: {bars['timestamp'].iloc[0].date()} -> {bars['timestamp'].iloc[-1].date()}")
    print()

    print("Baseline (no partial)...")
    baseline = _backtest(bars, profit_thr_atr=None)
    print(f"  CAGR {baseline['cagr']:.2%}  Sharpe {baseline['sharpe']:.3f}  "
          f"MaxDD {baseline['max_dd']:.2%}  live ${baseline['live_income']:,.0f}/yr  "
          f"trades {baseline['n_trades']}")
    print()

    base_sw = {
        name: _sub_window_live_income(baseline["yearly_ret"], s, e)
        for name, s, e in SUB_WINDOWS
    }

    print("Variants...")
    print()
    header = (f"  {'Config':<22} {'live$/yr':>9} {'delta':>8} {'Sharpe':>7} "
              f"{'MaxDD':>6} {'partls':>7}")
    print(header)
    print("  " + "-" * 62)

    results: dict[str, dict] = {}
    for thr, frac, label in PP_CONFIGS:
        r = _backtest(bars, profit_thr_atr=thr, close_frac=frac)
        delta = r["live_income"] - baseline["live_income"]
        d_str = f"{delta:+,.0f}"
        print(f"  {label:<22} {r['live_income']:>9,.0f} {d_str:>8} {r['sharpe']:>7.3f} "
              f"{r['max_dd']:>6.1%} {r['n_partials']:>7}")
        results[label] = r

    best_label = max(results, key=lambda lb: results[lb]["live_income"])
    best = results[best_label]
    delta_best = best["live_income"] - baseline["live_income"]
    dd_delta = best["max_dd"] - baseline["max_dd"]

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
    print("PARTIAL PROFIT PASS/FAIL VERDICT (best variant)")
    print("=" * 92)
    pass_income = delta_best > 100
    pass_subwins = sw_positive >= 3
    pass_dd = dd_delta <= 0.01

    verdict = "PASS" if (pass_income and pass_subwins and pass_dd) else "FAIL"
    print(f"  Best config:        {best_label}")
    print(f"  delta $/yr @$100K:  {delta_best:+,.0f}    (need > +$100)  {'PASS' if pass_income else 'FAIL'}")
    print(f"  delta $/yr @$200K:  {delta_best*2:+,.0f}    (informational)")
    print(f"  Sub-wins positive:  {sw_positive}/4           (need >= 3)    {'PASS' if pass_subwins else 'FAIL'}")
    print(f"  MaxDD delta:        {dd_delta:+.2%}          (need <= +1pp) {'PASS' if pass_dd else 'FAIL'}")
    print(f"  Partial fires:      {best['n_partials']} across {best['n_trades']} trades")
    print()
    print(f"  VERDICT: {verdict}")
    print("=" * 92)

    print()
    print("Year-by-year: baseline vs best")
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
