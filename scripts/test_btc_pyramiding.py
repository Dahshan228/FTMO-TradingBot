"""BTC pyramiding analysis.

Tests whether adding to winning BTC trend positions lifts annual income
without breaking the FTMO drawdown profile.

Production BTC bot is rule-based golden cross (long-only). The user
brief specifies the test should run at 30/150 MA, 15% base size, 4x
ATR stop. (Current settings.yaml uses 5/75 MA, 2x ATR — see caveats
in report. The brief's params are honoured here so the comparison
matches the requested experimental config.)

Modes:
  1. baseline                  - single entry, no pyramid
  2. add_on_breakout           - add 7.5% on 20-day high while in position
  3. add_on_deeper_cross       - add 7.5% on 10/30 fast cross while in position
  4. scale_in                  - 7.5% base on golden cross, +7.5% after 20 days held

Cost model (matches production btc_trend.py):
  - cost_round_trip_bps: 10
  - slippage_bps_per_side: 5  (so cost_one_way = 5 + 5 = 10 bps per side)
  - Round-trip cost paid on each ADD as if separate entry
  - FTMO swap: -0.060%/day on long position notional, triple Wednesday
    Effective avg = (4*0.060 + 3*0.060)/5 = 0.084%/day = 0.00084

Run: python -m scripts.test_btc_pyramiding
"""
from __future__ import annotations

import logging
from dataclasses import dataclass

import numpy as np
import pandas as pd
import yfinance as yf

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)

INITIAL_EQUITY = 100_000.0
LIVE_DEGRADATION = 0.60
TRADER_SPLIT = 0.80

FAST_MA = 30
SLOW_MA = 150
BASE_SIZE = 0.15
PYRAMID_ADD = 0.075
ATR_STOP_MULT = 4.0
ATR_WINDOW = 14

COST_ROUND_TRIP_BPS = 10.0
SLIPPAGE_BPS_PER_SIDE = 5.0

# Per-side cost: half of round-trip + slippage = 5 + 5 = 10 bps per side
COST_ONE_WAY = (COST_ROUND_TRIP_BPS / 2 + SLIPPAGE_BPS_PER_SIDE) / 1e4

# FTMO BTC swap drag (long-only). Crypto CFDs at FTMO are ~-0.060%/day,
# triple Wednesday. (4*0.06 + 3*0.06)/5 = 0.084%/day weekly average.
SWAP_PCT_PER_DAY = 0.00084

START = "2015-01-01"
END = "2026-05-07"

FAST_PYRAMID_FAST = 10
FAST_PYRAMID_SLOW = 30
BREAKOUT_LOOKBACK = 20
SCALE_IN_DAYS = 20

COMBINED_CAP = 0.75
EQUITY_BOT_EXPOSURE = 0.30
FOREX_EXPOSURE = 0.20


@dataclass
class ModeResult:
    name: str
    trades: list
    daily_returns_gross: np.ndarray
    daily_returns_net: np.ndarray
    daily_size: np.ndarray
    timestamps: pd.DatetimeIndex
    n_adds: int


def fetch_btc(start: str = START, end: str = END) -> pd.DataFrame:
    df = yf.Ticker("BTC-USD").history(start=start, end=end, interval="1d", auto_adjust=False)
    df = df.reset_index()
    df.columns = [str(c).lower() for c in df.columns]
    if "date" in df.columns:
        df = df.rename(columns={"date": "timestamp"})
    df["timestamp"] = pd.to_datetime(df["timestamp"]).dt.tz_localize(None)
    return df[["timestamp", "open", "high", "low", "close"]].dropna().reset_index(drop=True)


def atr_pct(close: pd.Series, high: pd.Series, low: pd.Series, window: int = ATR_WINDOW) -> pd.Series:
    prev_close = close.shift(1)
    tr = pd.concat(
        [high - low, (high - prev_close).abs(), (low - prev_close).abs()],
        axis=1,
    ).max(axis=1)
    return tr.rolling(window=window, min_periods=window).mean() / close


def golden_cross(close: pd.Series, fast: int, slow: int) -> pd.Series:
    f = close.rolling(fast).mean()
    s = close.rolling(slow).mean()
    sig = (f > s).astype(float)
    sig.iloc[: slow - 1] = np.nan
    return sig


def _backtest(
    bars: pd.DataFrame,
    mode: str,
) -> ModeResult:
    df = bars.copy().reset_index(drop=True)
    close = df["close"].values
    high = df["high"].values
    low = df["low"].values
    n = len(df)

    a = atr_pct(df["close"], df["high"], df["low"]).values
    sig_main = golden_cross(df["close"], FAST_MA, SLOW_MA).values
    sig_fast = golden_cross(df["close"], FAST_PYRAMID_FAST, FAST_PYRAMID_SLOW).values
    rolling_high = df["close"].rolling(BREAKOUT_LOOKBACK).max().shift(1).values

    cur_size = 0.0
    base_size = 0.0
    entry_idx = -1
    entry_price = 0.0
    stop_price = 0.0
    pyramid_added = False
    n_adds = 0

    daily_gross = np.zeros(n)
    daily_net = np.zeros(n)
    daily_size = np.zeros(n)
    trades: list = []

    start_i = max(SLOW_MA, ATR_WINDOW + 1)

    for i in range(start_i, n):
        prev_close = close[i - 1]
        cur_close = close[i]
        new_sig = sig_main[i] if not np.isnan(sig_main[i]) else 0.0

        if cur_size == 0.0:
            if new_sig == 1.0 and not np.isnan(a[i]):
                if mode == "scale_in":
                    base_size = PYRAMID_ADD
                else:
                    base_size = BASE_SIZE
                cur_size = base_size
                entry_idx = i
                entry_price = cur_close
                stop_price = entry_price * (1 - ATR_STOP_MULT * a[i])
                daily_net[i] -= COST_ONE_WAY * cur_size
                pyramid_added = False
            daily_size[i] = cur_size
            continue

        bar_ret = (cur_close - prev_close) / prev_close
        daily_gross[i] = bar_ret * cur_size
        daily_net[i] += bar_ret * cur_size - SWAP_PCT_PER_DAY * cur_size

        exit_reason = None
        exit_price = cur_close

        if low[i] < stop_price:
            exit_reason = "stop"
            exit_price = stop_price
            marginal_ret = (stop_price - prev_close) / prev_close
            daily_gross[i] = marginal_ret * cur_size
            daily_net[i] = marginal_ret * cur_size - SWAP_PCT_PER_DAY * cur_size
        elif new_sig == 0.0:
            exit_reason = "death_cross"

        if exit_reason is None and not pyramid_added:
            add = False
            if mode == "add_on_breakout" and not np.isnan(rolling_high[i]):
                if cur_close > rolling_high[i]:
                    add = True
            elif mode == "add_on_deeper_cross":
                fast_now = sig_fast[i] if not np.isnan(sig_fast[i]) else 0.0
                fast_prev = sig_fast[i - 1] if not np.isnan(sig_fast[i - 1]) else 0.0
                if fast_now == 1.0 and fast_prev == 0.0:
                    add = True
            elif mode == "scale_in":
                if (i - entry_idx) >= SCALE_IN_DAYS:
                    add = True

            if add:
                add_size = PYRAMID_ADD
                old_notional = cur_size * entry_price
                new_notional = add_size * cur_close
                cur_size += add_size
                entry_price = (old_notional + new_notional) / cur_size
                daily_net[i] -= COST_ONE_WAY * add_size
                pyramid_added = True
                n_adds += 1

        if exit_reason:
            daily_net[i] -= COST_ONE_WAY * cur_size
            trades.append({
                "entry_idx": entry_idx,
                "exit_idx": i,
                "entry_price": entry_price,
                "exit_price": exit_price,
                "size_at_exit": cur_size,
                "pnl_pct_avg": (exit_price - entry_price) / entry_price,
                "reason": exit_reason,
                "pyramid_added": pyramid_added,
            })
            cur_size = 0.0
            base_size = 0.0
            entry_idx = -1
            entry_price = 0.0
            pyramid_added = False
        daily_size[i] = cur_size

    ts = pd.DatetimeIndex(df["timestamp"])
    return ModeResult(
        name=mode,
        trades=trades,
        daily_returns_gross=daily_gross,
        daily_returns_net=daily_net,
        daily_size=daily_size,
        timestamps=ts,
        n_adds=n_adds,
    )


def _metrics(res: ModeResult) -> dict:
    rets = res.daily_returns_net
    ts = res.timestamps
    eq = (1 + rets).cumprod()
    n_years = len(rets) / 365.25
    cagr_net = float(eq[-1]) ** (1 / max(n_years, 1e-9)) - 1

    eq_gross = (1 + res.daily_returns_gross).cumprod()
    cagr_gross = float(eq_gross[-1]) ** (1 / max(n_years, 1e-9)) - 1

    sharpe = (rets.mean() / rets.std() * np.sqrt(365.25)) if rets.std() > 0 else 0.0
    peak = np.maximum.accumulate(eq)
    max_dd = float(((peak - eq) / peak).max())
    worst_day = float(rets.min()) if len(rets) else 0.0

    by_year = pd.Series(rets, index=ts).groupby(ts.year)
    yearly_ret = by_year.apply(lambda r: float((1 + r).prod() - 1))
    yearly_dd = by_year.apply(_year_max_dd)
    worst_year_ret = float(yearly_ret.min())
    worst_year_dd = float(yearly_dd.max())

    avg_size = float(res.daily_size[res.daily_size > 0].mean()) if (res.daily_size > 0).any() else 0.0
    pyramid_trade_count = sum(1 for t in res.trades if t.get("pyramid_added"))

    btc_max_size = float(res.daily_size.max())
    combined_max = EQUITY_BOT_EXPOSURE + btc_max_size + FOREX_EXPOSURE
    combined_breach_days = int(np.sum(res.daily_size > 0.15 + 1e-9) if BASE_SIZE == 0.15 else 0)

    daily_combined = EQUITY_BOT_EXPOSURE + res.daily_size + FOREX_EXPOSURE
    breach_days = int(np.sum(daily_combined > COMBINED_CAP + 1e-9))
    breach_pct = breach_days / len(daily_combined) * 100

    live_income = cagr_net * INITIAL_EQUITY * LIVE_DEGRADATION * TRADER_SPLIT

    return {
        "n_trades": len(res.trades),
        "n_adds": res.n_adds,
        "pyramid_trades": pyramid_trade_count,
        "avg_size": avg_size,
        "max_size": btc_max_size,
        "cagr_gross": cagr_gross,
        "cagr_net": cagr_net,
        "sharpe": sharpe,
        "max_dd": max_dd,
        "worst_day": worst_day,
        "worst_year_ret": worst_year_ret,
        "worst_year_dd": worst_year_dd,
        "yearly_ret": yearly_ret,
        "yearly_dd": yearly_dd,
        "live_income": live_income,
        "combined_max": combined_max,
        "breach_days": breach_days,
        "breach_pct": breach_pct,
    }


def _year_max_dd(year_returns: pd.Series) -> float:
    if len(year_returns) == 0:
        return 0.0
    eq = (1 + year_returns).cumprod()
    peak = eq.cummax()
    return float(((peak - eq) / peak).max())


def _print_summary(results: dict):
    print("\n" + "=" * 110)
    print("SUMMARY: BTC PYRAMIDING MODES (30/150 MA, 4x ATR stop, base 15%, +7.5% pyramid add)")
    print("=" * 110)
    print(f"  Window: {START} -> {END}  |  Swap: {SWAP_PCT_PER_DAY*100:.4f}%/day  |  Round-trip: {COST_ROUND_TRIP_BPS}+{SLIPPAGE_BPS_PER_SIDE*2} bps total\n")

    rows = []
    for name, m in results.items():
        rows.append({
            "mode": name,
            "trades": m["n_trades"],
            "adds": m["n_adds"],
            "avg_sz": f"{m['avg_size']*100:.1f}%",
            "max_sz": f"{m['max_size']*100:.1f}%",
            "CAGR_g": f"{m['cagr_gross']*100:+.2f}%",
            "CAGR_n": f"{m['cagr_net']*100:+.2f}%",
            "Sharpe": f"{m['sharpe']:.2f}",
            "MaxDD": f"{m['max_dd']*100:.1f}%",
            "WorstYr": f"{m['worst_year_ret']*100:+.1f}%",
            "WorstDay": f"{m['worst_day']*100:+.2f}%",
            "$/yr live": f"${m['live_income']:,.0f}",
            "cap_brch": f"{m['breach_days']}d ({m['breach_pct']:.1f}%)",
        })
    print(pd.DataFrame(rows).to_string(index=False))


def _print_year_breakdown(results: dict):
    print("\n" + "=" * 110)
    print("YEARLY RETURNS PER MODE (gross of swap drag in 'WorstDay' but net everywhere else)")
    print("=" * 110)
    years = sorted(set().union(*[set(m["yearly_ret"].index) for m in results.values()]))
    header = f"  {'Year':<6} | " + " | ".join(f"{n:>20s}" for n in results.keys())
    print(header)
    print("  " + "-" * (len(header) - 2))
    for y in years:
        cells = []
        for n, m in results.items():
            ret = m["yearly_ret"].get(y, np.nan)
            dd = m["yearly_dd"].get(y, np.nan)
            cells.append(f"{ret*100:+6.1f}% (DD {dd*100:4.1f}%)")
        print(f"  {y:<6} | " + " | ".join(f"{c:>20s}" for c in cells))


def _ftmo_check(results: dict):
    print("\n" + "=" * 110)
    print("FTMO COMPLIANCE: WORST YEAR (FTMO -10% trailing) + WORST DAY (FTMO -5% daily)")
    print("=" * 110)
    print(f"  {'Mode':<22s} | WorstYearRet | WorstYearDD | WorstDay  | -5% breach? | -10% breach?")
    print(f"  {'-'*22} | ------------ | ----------- | --------- | ----------- | ------------")
    for name, m in results.items():
        breach_5 = "YES" if m["worst_day"] <= -0.05 else "no"
        breach_10 = "YES" if m["worst_year_dd"] >= 0.10 else "no"
        print(f"  {name:<22s} | {m['worst_year_ret']*100:+11.2f}% | {m['worst_year_dd']*100:9.2f}%   | "
              f"{m['worst_day']*100:+7.2f}%   | {breach_5:<11s} | {breach_10}")


def _bull_bear_zoom(results: dict):
    print("\n" + "=" * 110)
    print("BULL YEARS (2017, 2020, 2023) vs CHOP/BEAR (2018, 2022) - INCOME PER MODE")
    print("=" * 110)
    bull_years = [2017, 2020, 2023]
    bear_years = [2018, 2022]

    def income_for_years(yearly: pd.Series, years: list) -> float:
        sub = yearly[yearly.index.isin(years)]
        if len(sub) == 0:
            return 0.0
        avg_cagr = (1 + sub).prod() ** (1 / len(sub)) - 1
        return float(avg_cagr * INITIAL_EQUITY * LIVE_DEGRADATION * TRADER_SPLIT)

    print(f"  {'Mode':<22s} | Bull avg/yr live | Bear avg/yr live | Bull lift vs baseline")
    print(f"  {'-'*22} | ---------------- | ---------------- | ---------------------")
    base = results["baseline"]
    base_bull = income_for_years(base["yearly_ret"], bull_years)
    base_bear = income_for_years(base["yearly_ret"], bear_years)
    for name, m in results.items():
        bull = income_for_years(m["yearly_ret"], bull_years)
        bear = income_for_years(m["yearly_ret"], bear_years)
        lift = bull - base_bull if name != "baseline" else 0.0
        print(f"  {name:<22s} | ${bull:>14,.0f} | ${bear:>14,.0f} | ${lift:+,.0f}")


def main():
    print("\n" + "=" * 110)
    print("BTC PYRAMIDING TEST")
    print("=" * 110)
    bars = fetch_btc()
    print(f"  Loaded {len(bars)} BTC daily bars: {bars['timestamp'].iloc[0].date()} -> {bars['timestamp'].iloc[-1].date()}")

    modes = ["baseline", "add_on_breakout", "add_on_deeper_cross", "scale_in"]
    raw = {m: _backtest(bars, m) for m in modes}
    results = {m: _metrics(raw[m]) for m in modes}

    _print_summary(results)
    _print_year_breakdown(results)
    _ftmo_check(results)
    _bull_bear_zoom(results)

    print("\n" + "=" * 110)
    print("VERDICT vs baseline")
    print("=" * 110)
    base = results["baseline"]
    for name, m in results.items():
        if name == "baseline":
            continue
        lift = m["live_income"] - base["live_income"]
        worse_worst_year = m["worst_year_ret"] < base["worst_year_ret"] - 1e-9
        worse_worst_dd = m["worst_year_dd"] > base["worst_year_dd"] + 1e-9
        verdict = "PASS" if (lift >= 1000 and not worse_worst_year and not worse_worst_dd) else "REJECT"
        print(f"  {name:<22s}: lift {lift:+,.0f}/yr | "
              f"worst-yr-ret {'WORSE' if worse_worst_year else 'ok'} | "
              f"worst-yr-dd {'WORSE' if worse_worst_dd else 'ok'} | "
              f"verdict: {verdict}")


if __name__ == "__main__":
    main()
