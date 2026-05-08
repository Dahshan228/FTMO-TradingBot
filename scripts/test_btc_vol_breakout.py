"""BTC volatility-breakout vs MA-cross architecture test.

Tests whether replacing the production BTC bot's MA-cross signal with a
volatility-breakout architecture improves performance.

Production behaviour: golden cross 30/150 + 4x ATR stop at 15% sizing.
The brief asks for that as the baseline (settings.yaml currently uses
5/75 / 2x ATR for live; we honour the brief's 30/150 / 4x to compare on
the same terms used in the pyramiding study).

Architectures tested:
  1. baseline_ma_cross    - golden cross 30/150, exit on death cross
  2. donchian_20          - long on 20d high break, exit on 20d low
  3. donchian_55          - 55d Donchian (Turtle-style)
  4. vol_filtered_breakout- 20d high break only when ATR > 14d-avg ATR

All four also enforce a 4x ATR stop (configurable in sweep) and use
LONG-ONLY 15% sizing per FX_DBL_BTC15.

Cost model: round-trip 10 bps + 5 bps slip/side, swap -0.060%/day with
Wed triple = 0.084%/day weekly average.

Run: python -m scripts.test_btc_vol_breakout
"""
from __future__ import annotations

import logging
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
import yfinance as yf

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)

INITIAL_EQUITY = 100_000.0
LIVE_DEGRADATION = 0.60
TRADER_SPLIT = 0.80

POSITION_SIZE = 0.15
ATR_WINDOW = 14

COST_ROUND_TRIP_BPS = 10.0
SLIPPAGE_BPS_PER_SIDE = 5.0
COST_ONE_WAY = (COST_ROUND_TRIP_BPS / 2 + SLIPPAGE_BPS_PER_SIDE) / 1e4

# Crypto CFD swap at FTMO is ~-0.060%/day; Wed is triple.
# Weekly average = (4 * 0.06 + 3 * 0.06) / 5 = 0.084%/day = 0.00084
SWAP_PCT_PER_DAY = 0.00084

START = "2015-01-01"
END = "2026-05-07"

# Baseline production-equivalent params (from the brief)
BASE_FAST = 30
BASE_SLOW = 150
BASE_ATR_MULT = 4.0


@dataclass
class BacktestResult:
    name: str
    trades: list = field(default_factory=list)
    daily_returns_gross: np.ndarray = field(default=None)
    daily_returns_net: np.ndarray = field(default=None)
    daily_size: np.ndarray = field(default=None)
    timestamps: pd.DatetimeIndex = field(default=None)


def fetch_btc(start: str = START, end: str = END) -> pd.DataFrame:
    df = yf.Ticker("BTC-USD").history(
        start=start, end=end, interval="1d", auto_adjust=False
    )
    df = df.reset_index()
    df.columns = [str(c).lower() for c in df.columns]
    if "date" in df.columns:
        df = df.rename(columns={"date": "timestamp"})
    df["timestamp"] = pd.to_datetime(df["timestamp"]).dt.tz_localize(None)
    return df[["timestamp", "open", "high", "low", "close"]].dropna().reset_index(drop=True)


def atr_pct(close: pd.Series, high: pd.Series, low: pd.Series,
            window: int = ATR_WINDOW) -> pd.Series:
    prev_close = close.shift(1)
    tr = pd.concat(
        [high - low, (high - prev_close).abs(), (low - prev_close).abs()],
        axis=1,
    ).max(axis=1)
    return tr.rolling(window=window, min_periods=window).mean() / close


def golden_cross_state(close: pd.Series, fast: int, slow: int) -> pd.Series:
    f = close.rolling(fast).mean()
    s = close.rolling(slow).mean()
    sig = (f > s).astype(float)
    sig.iloc[: slow - 1] = np.nan
    return sig


def _backtest_loop(
    bars: pd.DataFrame,
    name: str,
    in_signal: np.ndarray,         # True if we WANT to be long today (entry trigger)
    out_signal: np.ndarray,        # True if we WANT to exit today (signal-based exit)
    atr_arr: np.ndarray,
    atr_stop_mult: float,
    start_i: int,
) -> BacktestResult:
    """Generic long-only backtester with ATR stop.

    Entry: in_signal True AND not currently in position.
    Exit: ATR stop hit OR out_signal True.
    Marginal-MTM accounting matches production btc_trend.py to avoid
    double-counting unrealised PnL on exit days.
    """
    df = bars.reset_index(drop=True)
    close = df["close"].values
    high = df["high"].values
    low = df["low"].values
    n = len(df)

    cur_size = 0.0
    entry_idx = -1
    entry_price = 0.0
    stop_price = 0.0

    daily_gross = np.zeros(n)
    daily_net = np.zeros(n)
    daily_size = np.zeros(n)
    trades: list = []

    for i in range(start_i, n):
        prev_close = close[i - 1]
        cur_close = close[i]

        if cur_size == 0.0:
            if bool(in_signal[i]) and not np.isnan(atr_arr[i]):
                cur_size = POSITION_SIZE
                entry_idx = i
                entry_price = cur_close
                stop_price = entry_price * (1 - atr_stop_mult * atr_arr[i])
                daily_net[i] -= COST_ONE_WAY * cur_size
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
        elif bool(out_signal[i]):
            exit_reason = "signal_exit"

        if exit_reason:
            daily_net[i] -= COST_ONE_WAY * cur_size
            trades.append({
                "entry_idx": entry_idx,
                "exit_idx": i,
                "entry_price": entry_price,
                "exit_price": exit_price,
                "size": cur_size,
                "pnl_pct": (exit_price - entry_price) / entry_price,
                "reason": exit_reason,
                "hold_days": i - entry_idx,
            })
            cur_size = 0.0
            entry_idx = -1
            entry_price = 0.0
        daily_size[i] = cur_size

    return BacktestResult(
        name=name,
        trades=trades,
        daily_returns_gross=daily_gross,
        daily_returns_net=daily_net,
        daily_size=daily_size,
        timestamps=pd.DatetimeIndex(df["timestamp"]),
    )


def run_ma_cross(bars: pd.DataFrame, fast: int, slow: int,
                 atr_mult: float, name: str | None = None) -> BacktestResult:
    df = bars.reset_index(drop=True)
    a = atr_pct(df["close"], df["high"], df["low"]).values
    sig_state = golden_cross_state(df["close"], fast, slow).values

    n = len(df)
    in_sig = np.zeros(n, dtype=bool)
    out_sig = np.zeros(n, dtype=bool)
    # Cross-up edge: state 0 -> 1. Cross-down edge: 1 -> 0.
    for i in range(slow, n):
        if np.isnan(sig_state[i]) or np.isnan(sig_state[i - 1]):
            continue
        if sig_state[i] == 1.0 and sig_state[i - 1] == 0.0:
            in_sig[i] = True
        if sig_state[i] == 0.0:
            # Stay-out as long as fast<slow. Exit-fires only on transition,
            # but the loop only ever evaluates exit while in position so
            # firing the flag on the cross-down bar is enough.
            if sig_state[i - 1] == 1.0:
                out_sig[i] = True
    start_i = max(slow, ATR_WINDOW + 1)
    nm = name or f"ma_{fast}_{slow}_atr{atr_mult:g}"
    return _backtest_loop(df, nm, in_sig, out_sig, a, atr_mult, start_i)


def run_donchian(bars: pd.DataFrame, lookback: int, atr_mult: float,
                 name: str | None = None) -> BacktestResult:
    df = bars.reset_index(drop=True)
    a = atr_pct(df["close"], df["high"], df["low"]).values
    # Channel evaluated on bar i uses bars [i-lookback, i-1] (exclude today).
    high_chan = df["high"].rolling(lookback).max().shift(1).values
    low_chan = df["low"].rolling(lookback).min().shift(1).values

    n = len(df)
    in_sig = np.zeros(n, dtype=bool)
    out_sig = np.zeros(n, dtype=bool)
    for i in range(lookback, n):
        if not np.isnan(high_chan[i]) and df["close"].iloc[i] > high_chan[i]:
            in_sig[i] = True
        if not np.isnan(low_chan[i]) and df["close"].iloc[i] < low_chan[i]:
            out_sig[i] = True
    start_i = max(lookback + 1, ATR_WINDOW + 1)
    nm = name or f"donch_{lookback}_atr{atr_mult:g}"
    return _backtest_loop(df, nm, in_sig, out_sig, a, atr_mult, start_i)


def run_vol_filtered(bars: pd.DataFrame, lookback: int, atr_mult: float,
                     vol_window: int = 14,
                     name: str | None = None) -> BacktestResult:
    """Donchian breakout filtered by vol-expansion: only enter when current
    ATR > rolling avg ATR (size of last vol_window days)."""
    df = bars.reset_index(drop=True)
    a = atr_pct(df["close"], df["high"], df["low"]).values
    # Rolling-avg ATR window over the LAST vol_window days, excluding today
    # so the filter only uses information available at i.
    a_series = pd.Series(a)
    a_avg = a_series.rolling(vol_window).mean().shift(1).values
    high_chan = df["high"].rolling(lookback).max().shift(1).values
    low_chan = df["low"].rolling(lookback).min().shift(1).values

    n = len(df)
    in_sig = np.zeros(n, dtype=bool)
    out_sig = np.zeros(n, dtype=bool)
    for i in range(lookback, n):
        if (not np.isnan(high_chan[i]) and df["close"].iloc[i] > high_chan[i]
                and not np.isnan(a[i]) and not np.isnan(a_avg[i])
                and a[i] > a_avg[i]):
            in_sig[i] = True
        if not np.isnan(low_chan[i]) and df["close"].iloc[i] < low_chan[i]:
            out_sig[i] = True
    start_i = max(lookback + 1, ATR_WINDOW + 1, vol_window + 1)
    nm = name or f"volflt_{lookback}_atr{atr_mult:g}"
    return _backtest_loop(df, nm, in_sig, out_sig, a, atr_mult, start_i)


def _year_max_dd(year_returns: pd.Series) -> float:
    if len(year_returns) == 0:
        return 0.0
    eq = (1 + year_returns).cumprod()
    peak = eq.cummax()
    return float(((peak - eq) / peak).max())


def metrics(res: BacktestResult) -> dict:
    rets = res.daily_returns_net
    ts = res.timestamps
    eq = (1 + rets).cumprod()
    n_years = len(rets) / 365.25
    cagr_net = float(eq[-1]) ** (1 / max(n_years, 1e-9)) - 1
    eq_g = (1 + res.daily_returns_gross).cumprod()
    cagr_gross = float(eq_g[-1]) ** (1 / max(n_years, 1e-9)) - 1
    sharpe = (rets.mean() / rets.std() * np.sqrt(365.25)) if rets.std() > 0 else 0.0
    peak = np.maximum.accumulate(eq)
    max_dd = float(((peak - eq) / peak).max())
    worst_day = float(rets.min()) if len(rets) else 0.0

    by_year = pd.Series(rets, index=ts).groupby(ts.year)
    yearly_ret = by_year.apply(lambda r: float((1 + r).prod() - 1))
    yearly_dd = by_year.apply(_year_max_dd)
    worst_year_ret = float(yearly_ret.min()) if len(yearly_ret) else 0.0
    worst_year_dd = float(yearly_dd.max()) if len(yearly_dd) else 0.0

    n_tr = len(res.trades)
    wins = sum(1 for t in res.trades if t["pnl_pct"] > 0)
    win_rate = wins / n_tr if n_tr else 0.0
    avg_hold = float(np.mean([t["hold_days"] for t in res.trades])) if n_tr else 0.0

    live_income = cagr_net * INITIAL_EQUITY * LIVE_DEGRADATION * TRADER_SPLIT
    return {
        "name": res.name,
        "n_trades": n_tr,
        "win_rate": win_rate,
        "avg_hold": avg_hold,
        "cagr_gross": cagr_gross,
        "cagr_net": cagr_net,
        "sharpe": sharpe,
        "max_dd": max_dd,
        "worst_day": worst_day,
        "yearly_ret": yearly_ret,
        "yearly_dd": yearly_dd,
        "worst_year_ret": worst_year_ret,
        "worst_year_dd": worst_year_dd,
        "live_income": live_income,
    }


def sweep_ma_cross(bars: pd.DataFrame) -> tuple[BacktestResult, dict, list]:
    # Brief: lookback windows of 10/20/30/55, ATR mults 2/3/4. For MA cross,
    # interpret "lookback" as the fast leg and pair with a slow leg = 5x.
    fast_options = [10, 20, 30, 55]
    atr_mults = [2.0, 3.0, 4.0]
    results = []
    best = None
    best_m = None
    best_res = None
    for fast in fast_options:
        slow = fast * 5
        for atr_m in atr_mults:
            r = run_ma_cross(bars, fast, slow, atr_m,
                             name=f"ma_{fast}/{slow}_atr{atr_m:g}")
            m = metrics(r)
            results.append(m)
            if best_m is None or m["live_income"] > best_m["live_income"]:
                best_m = m
                best_res = r
                best = (fast, slow, atr_m)
    return best_res, best_m, results


def sweep_donchian(bars: pd.DataFrame) -> tuple[BacktestResult, dict, list]:
    lookbacks = [10, 20, 30, 55]
    atr_mults = [2.0, 3.0, 4.0]
    results = []
    best_m = None
    best_res = None
    for lb in lookbacks:
        for atr_m in atr_mults:
            r = run_donchian(bars, lb, atr_m,
                             name=f"donch_{lb}_atr{atr_m:g}")
            m = metrics(r)
            results.append(m)
            if best_m is None or m["live_income"] > best_m["live_income"]:
                best_m = m
                best_res = r
    return best_res, best_m, results


def sweep_vol_filtered(bars: pd.DataFrame) -> tuple[BacktestResult, dict, list]:
    lookbacks = [10, 20, 30, 55]
    atr_mults = [2.0, 3.0, 4.0]
    results = []
    best_m = None
    best_res = None
    for lb in lookbacks:
        for atr_m in atr_mults:
            r = run_vol_filtered(bars, lb, atr_m, vol_window=14,
                                 name=f"volflt_{lb}_atr{atr_m:g}")
            m = metrics(r)
            results.append(m)
            if best_m is None or m["live_income"] > best_m["live_income"]:
                best_m = m
                best_res = r
    return best_res, best_m, results


def _print_arch_sweep(label: str, sweep_results: list, best: dict):
    print(f"\n{label} sweep ({len(sweep_results)} configs):")
    rows = []
    for m in sweep_results:
        rows.append({
            "config": m["name"],
            "n_tr": m["n_trades"],
            "win%": f"{m['win_rate']*100:.1f}",
            "hold": f"{m['avg_hold']:.0f}",
            "CAGR_n": f"{m['cagr_net']*100:+.2f}%",
            "Sharpe": f"{m['sharpe']:.2f}",
            "MaxDD": f"{m['max_dd']*100:.1f}%",
            "$/yr": f"${m['live_income']:,.0f}",
        })
    print(pd.DataFrame(rows).to_string(index=False))
    print(f"  -> BEST: {best['name']}  (${best['live_income']:,.0f}/yr live)")


def _print_winners_table(winners: dict):
    print("\n" + "=" * 110)
    print("ARCHITECTURE WINNERS COMPARISON")
    print("=" * 110)
    rows = []
    for arch, m in winners.items():
        rows.append({
            "arch": arch,
            "config": m["name"],
            "n_tr": m["n_trades"],
            "win%": f"{m['win_rate']*100:.1f}",
            "hold_d": f"{m['avg_hold']:.0f}",
            "CAGR_g": f"{m['cagr_gross']*100:+.2f}%",
            "CAGR_n": f"{m['cagr_net']*100:+.2f}%",
            "Sharpe": f"{m['sharpe']:.2f}",
            "MaxDD": f"{m['max_dd']*100:.1f}%",
            "WorstYr": f"{m['worst_year_ret']*100:+.1f}%",
            "WorstDay": f"{m['worst_day']*100:+.2f}%",
            "$/yr live": f"${m['live_income']:,.0f}",
        })
    print(pd.DataFrame(rows).to_string(index=False))


def _print_year_breakdown(label: str, m: dict):
    print(f"\nPER-YEAR breakdown for {label} ({m['name']})")
    print("  Year |   Ret    |   DD")
    print("  ---- | -------- | -------")
    for y in sorted(m["yearly_ret"].index):
        r = m["yearly_ret"][y]
        d = m["yearly_dd"][y]
        print(f"  {y} | {r*100:+7.2f}% | {d*100:5.2f}%")


def _print_bull_bear(winners: dict):
    print("\n" + "=" * 110)
    print("BULL (2017/2020/2023) vs BEAR/CHOP (2018/2022) - LIVE INCOME PER ARCH")
    print("=" * 110)
    bulls = [2017, 2020, 2023]
    bears = [2018, 2022]

    def income_for(yearly: pd.Series, years: list) -> float:
        sub = yearly[yearly.index.isin(years)]
        if len(sub) == 0:
            return 0.0
        avg = (1 + sub).prod() ** (1 / len(sub)) - 1
        return float(avg * INITIAL_EQUITY * LIVE_DEGRADATION * TRADER_SPLIT)

    print(f"  {'arch':<22s} | {'2017':>9s} | {'2018':>9s} | {'2020':>9s} | {'2022':>9s} | {'2023':>9s} | "
          f"Bull avg/yr | Bear avg/yr")
    print(f"  {'-'*22} | {'-'*9} | {'-'*9} | {'-'*9} | {'-'*9} | {'-'*9} | ----------- | -----------")
    for arch, m in winners.items():
        yr = m["yearly_ret"]
        cells = []
        for y in [2017, 2018, 2020, 2022, 2023]:
            v = yr.get(y, np.nan)
            cells.append(f"{v*100:+7.1f}%" if not np.isnan(v) else "    -   ")
        b_inc = income_for(yr, bulls)
        be_inc = income_for(yr, bears)
        print(f"  {arch:<22s} | {cells[0]:>9s} | {cells[1]:>9s} | {cells[2]:>9s} | {cells[3]:>9s} | "
              f"{cells[4]:>9s} | ${b_inc:>9,.0f} | ${be_inc:>9,.0f}")


def main() -> None:
    print("=" * 110)
    print("BTC VOLATILITY-BREAKOUT vs MA-CROSS ARCHITECTURE TEST")
    print("=" * 110)
    print(f"  Window: {START} -> {END}")
    print(f"  Sizing: {POSITION_SIZE*100:.0f}% per trade  |  Cost: {COST_ROUND_TRIP_BPS}+{SLIPPAGE_BPS_PER_SIDE*2:g} bps  |  "
          f"Swap: {SWAP_PCT_PER_DAY*100:.4f}%/day")

    bars = fetch_btc()
    print(f"  Bars: {len(bars):,} from {bars['timestamp'].iloc[0].date()} to {bars['timestamp'].iloc[-1].date()}")

    # 1. Production-equivalent baseline (30/150 + 4x ATR), reported as-is.
    base_res = run_ma_cross(bars, BASE_FAST, BASE_SLOW, BASE_ATR_MULT,
                            name=f"ma_{BASE_FAST}/{BASE_SLOW}_atr{BASE_ATR_MULT:g}")
    base_m = metrics(base_res)
    print(f"\nProduction-equivalent baseline ({base_m['name']}): "
          f"${base_m['live_income']:,.0f}/yr live  |  CAGR_n {base_m['cagr_net']*100:+.2f}%  |  "
          f"MaxDD {base_m['max_dd']*100:.1f}%  |  trades {base_m['n_trades']}")

    # 2. Sweeps
    ma_best_res, ma_best, ma_all = sweep_ma_cross(bars)
    don_best_res, don_best, don_all = sweep_donchian(bars)
    vol_best_res, vol_best, vol_all = sweep_vol_filtered(bars)

    _print_arch_sweep("baseline_ma_cross", ma_all, ma_best)
    _print_arch_sweep("donchian", don_all, don_best)
    _print_arch_sweep("vol_filtered_breakout", vol_all, vol_best)

    # 3. Donchian sub-architectures: report best 20 vs best 55 separately
    donch_20_best = max((m for m in don_all if "donch_20_" in m["name"]),
                        key=lambda x: x["live_income"])
    donch_55_best = max((m for m in don_all if "donch_55_" in m["name"]),
                        key=lambda x: x["live_income"])

    winners = {
        "baseline_ma_cross": base_m,
        "ma_sweep_best": ma_best,
        "donchian_20": donch_20_best,
        "donchian_55": donch_55_best,
        "vol_filtered_breakout": vol_best,
    }
    _print_winners_table(winners)
    _print_bull_bear(winners)

    # 4. Most promising alternative = highest live_income among non-baseline
    alts = [(k, v) for k, v in winners.items() if k != "baseline_ma_cross"]
    alts.sort(key=lambda kv: kv[1]["live_income"], reverse=True)
    top_label, top_m = alts[0]
    _print_year_breakdown(top_label, top_m)

    # 5. Verdict
    print("\n" + "=" * 110)
    print("VERDICT")
    print("=" * 110)
    base_inc = base_m["live_income"]
    base_dd = base_m["max_dd"]
    threshold = 1000.0
    candidates = []
    for k, v in winners.items():
        if k == "baseline_ma_cross":
            continue
        delta = v["live_income"] - base_inc
        dd_ok = v["max_dd"] <= base_dd * 1.10  # allow 10% looser DD
        candidates.append((k, v, delta, dd_ok))
    print(f"  Baseline live: ${base_inc:,.0f}/yr  |  baseline MaxDD: {base_dd*100:.1f}%")
    print(f"  Threshold for win: > ${threshold:,.0f}/yr lift AND MaxDD <= baseline*1.10")
    print()
    winners_pass = []
    for k, v, delta, dd_ok in candidates:
        ok = delta > threshold and dd_ok
        flag = "PASS" if ok else "fail"
        print(f"  {k:<22s} {v['name']:<30s}  delta=${delta:+,.0f}  "
              f"DD={v['max_dd']*100:.1f}%  -> {flag}")
        if ok:
            winners_pass.append((k, v, delta))
    print()
    if winners_pass:
        winners_pass.sort(key=lambda x: x[2], reverse=True)
        k, v, delta = winners_pass[0]
        print(f"  WINNER: {k} ({v['name']})")
        print(f"    +${delta:,.0f}/yr live vs baseline at MaxDD {v['max_dd']*100:.1f}%")
    else:
        # Identify closest miss
        candidates.sort(key=lambda c: c[2], reverse=True)
        k, v, delta, dd_ok = candidates[0]
        print(f"  No vol-breakout config beats baseline by >${threshold:,.0f}/yr at safe DD.")
        print(f"  Closest miss: {k} ({v['name']}) delta=${delta:+,.0f}/yr  "
              f"DD={v['max_dd']*100:.1f}%  dd_ok={dd_ok}")


if __name__ == "__main__":
    main()
