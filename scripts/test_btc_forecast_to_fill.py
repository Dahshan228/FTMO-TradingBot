"""Friction-Adjusted Kelly Forecast-to-Fill (5-layer) test on BTC bot.

Adapts the architecture from arxiv 2511.08571 (Nov 2025), which reported
Sharpe 2.88 on gold, to the BTC bot's binary 5/75 cross signal. The
production BTC bot enters at full size on a cross-up and stays fully
exposed until cross-down or ATR stop, with no notion of confidence.

Layers tested (paper terminology):
  L1 - EWMA smoothing of the raw signal (3-day EWMA on MA delta)
  L2 - Confidence map: piecewise-linear ramp from delta to [0, 1]
  L3 - Vol target scaling (target 80% annualised, capped 1.5x)
  L4 - Friction-adjusted Kelly (15% base * confidence * vol_mult)
  L5 - ATR / time / signal-flip exits

Configs:
  baseline  - production binary 5/75 + 4x ATR @ 15% (user-specified
              comparison baseline; current settings.yaml uses 2x ATR but
              the brief asks for 4x as the baseline)
  f2f_basic - L1-L4 only, keep 4x ATR exit
  f2f_full  - all 5 layers (adds 90-day time stop + confidence-flip exit
              on confidence < 0.2)

Cost model: 10 bps RT + 5 bps slip/side, FTMO swap -0.072%/day on long
(matches live divergence finding 2026-05-08 of -0.072%/day actual vs
-0.060% modeled), Wed 3x.

Run: python -m scripts.test_btc_forecast_to_fill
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

# Production sizing (15% per trade for binary baseline; same base for f2f
# with confidence/vol scaling on top).
BASE_SIZE = 0.15
ATR_WINDOW = 14

# Cost model
COST_ROUND_TRIP_BPS = 10.0
SLIPPAGE_BPS_PER_SIDE = 5.0
COST_ONE_WAY = (COST_ROUND_TRIP_BPS / 2 + SLIPPAGE_BPS_PER_SIDE) / 1e4

# Live divergence 2026-05-08: actual swap drag -0.072%/day vs -0.060%
# modeled. Use the higher actual rate. With Wed 3x:
#   weekly avg = (4 * 0.072 + 3 * 0.072) / 5 = 0.1008%/day
SWAP_PCT_PER_DAY = 0.001008

# Window per brief
START = "2015-01-01"
END = "2026-05-08"

# Production / brief baseline (binary 5/75 + 4x ATR)
BASE_FAST = 5
BASE_SLOW = 75
BASE_ATR_MULT = 4.0

# F2F params
EWMA_SPAN = 3                  # L1: 3-day EWMA on raw delta
CONFIDENCE_RAMP_HI = 0.05      # L2: delta >= 5% saturates confidence to 1
CONFIDENCE_FLIP = 0.20         # L5: exit when smoothed confidence drops below this
VOL_TARGET = 0.80              # L3: target 80% annualised
VOL_MULT_CAP = 1.5             # L3: cap multiplier at 1.5x
VOL_WINDOW = 30                # L3: 30-day realised vol
TIME_STOP_DAYS = 90            # L5: BTC trends rarely persist >3 months at same conviction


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


def realised_vol_annualised(close: pd.Series, window: int = VOL_WINDOW) -> pd.Series:
    """Rolling annualised log-return vol (daily compounded * sqrt(365))."""
    log_ret = np.log(close / close.shift(1))
    return log_ret.rolling(window).std() * np.sqrt(365.25)


def build_baseline_signal(close: pd.Series, fast: int, slow: int) -> pd.Series:
    """Binary {0, 1} state: 1 if fast > slow, else 0. NaN for warmup."""
    f = close.rolling(fast).mean()
    s = close.rolling(slow).mean()
    sig = (f > s).astype(float)
    sig.iloc[: slow - 1] = np.nan
    return sig


def build_f2f_inputs(
    close: pd.Series,
    fast: int = BASE_FAST,
    slow: int = BASE_SLOW,
) -> tuple[pd.Series, pd.Series, pd.Series]:
    """Returns (smoothed_delta, confidence, vol_multiplier).

    L1 - delta = (fast_MA - slow_MA) / slow_MA, then 3-day EWMA.
    L2 - confidence: piecewise linear ramp delta in [0, 0.05] -> [0, 1].
         Long-only: any delta < 0 is forced to confidence 0.
    L3 - vol multiplier: clip(VOL_TARGET / realised_vol, 0, VOL_MULT_CAP).
    """
    f = close.rolling(fast).mean()
    s = close.rolling(slow).mean()
    delta_raw = (f - s) / s
    delta_smooth = delta_raw.ewm(span=EWMA_SPAN, adjust=False).mean()
    # Mask warmup: confidence is undefined until slow MA exists.
    delta_smooth.iloc[: slow - 1] = np.nan

    # L2 confidence map
    conf = (delta_smooth.clip(lower=0) / CONFIDENCE_RAMP_HI).clip(upper=1.0)

    # L3 vol multiplier (uses realised vol from same close series)
    rv = realised_vol_annualised(close, VOL_WINDOW)
    vol_mult = (VOL_TARGET / rv).clip(lower=0, upper=VOL_MULT_CAP)

    return delta_smooth, conf, vol_mult


def run_baseline(bars: pd.DataFrame) -> BacktestResult:
    """Production binary cross + ATR stop @ fixed BASE_SIZE.

    Marginal-MTM accounting matches src/strategies/btc_trend.py.
    """
    df = bars.reset_index(drop=True)
    close = df["close"].values
    high = df["high"].values
    low = df["low"].values
    n = len(df)
    a = atr_pct(df["close"], df["high"], df["low"]).values
    state = build_baseline_signal(df["close"], BASE_FAST, BASE_SLOW).values

    cur_size = 0.0
    entry_idx = -1
    entry_price = 0.0
    stop_price = 0.0

    daily_gross = np.zeros(n)
    daily_net = np.zeros(n)
    daily_size = np.zeros(n)
    trades: list = []

    start_i = max(BASE_SLOW, ATR_WINDOW + 1)
    for i in range(start_i, n):
        prev_close = close[i - 1]
        cur_close = close[i]

        if cur_size == 0.0:
            # Enter on cross-up edge (state went 0 -> 1 today) when ATR is valid.
            if (not np.isnan(state[i]) and not np.isnan(state[i - 1])
                    and state[i] == 1.0 and state[i - 1] == 0.0
                    and not np.isnan(a[i])):
                cur_size = BASE_SIZE
                entry_idx = i
                entry_price = cur_close
                stop_price = entry_price * (1 - BASE_ATR_MULT * a[i])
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
        elif (not np.isnan(state[i]) and not np.isnan(state[i - 1])
              and state[i] == 0.0 and state[i - 1] == 1.0):
            exit_reason = "death_cross"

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
        name=f"baseline_{BASE_FAST}/{BASE_SLOW}_atr{BASE_ATR_MULT:g}",
        trades=trades,
        daily_returns_gross=daily_gross,
        daily_returns_net=daily_net,
        daily_size=daily_size,
        timestamps=pd.DatetimeIndex(df["timestamp"]),
    )


def run_f2f(bars: pd.DataFrame, name: str, *,
            use_time_stop: bool, use_confidence_flip: bool) -> BacktestResult:
    """Friction-adjusted Kelly Forecast-to-Fill backtest.

    use_time_stop / use_confidence_flip toggle Layer 5 components so
    f2f_basic vs f2f_full can be run from the same loop.

    Position sizing on entry (and on every bar — size is held fixed for the
    life of the trade to match production behaviour; we don't pyramid or
    dynamically resize. This is a deliberate choice: the paper allows
    dynamic resize but BTC trades have rebalancing cost we model only on
    entry/exit). At entry, target_size = BASE * confidence * vol_mult.
    """
    df = bars.reset_index(drop=True)
    close = df["close"].values
    high = df["high"].values
    low = df["low"].values
    n = len(df)
    a = atr_pct(df["close"], df["high"], df["low"]).values
    delta_smooth, conf, vol_mult = build_f2f_inputs(df["close"])
    delta_arr = delta_smooth.values
    conf_arr = conf.values
    vol_arr = vol_mult.values

    cur_size = 0.0
    entry_idx = -1
    entry_price = 0.0
    stop_price = 0.0

    daily_gross = np.zeros(n)
    daily_net = np.zeros(n)
    daily_size = np.zeros(n)
    trades: list = []

    # Need at least slow MA + ATR + vol window.
    start_i = max(BASE_SLOW, ATR_WINDOW + 1, VOL_WINDOW + 1)
    for i in range(start_i, n):
        prev_close = close[i - 1]
        cur_close = close[i]

        if cur_size == 0.0:
            ready = (not np.isnan(conf_arr[i]) and not np.isnan(vol_arr[i])
                     and not np.isnan(a[i]))
            if ready and conf_arr[i] >= 0.5:
                # 0.5 entry threshold mirrors the brief: low-confidence
                # entries get auto-skipped via the linear ramp + this gate.
                target = BASE_SIZE * conf_arr[i] * vol_arr[i]
                # No additional Kelly shrinkage; the linear ramp + vol
                # multiplier already do the work. Cap at 30% as a hard
                # safety (can't exceed equity bot's max_position_pct
                # under the combined-exposure cap.)
                cur_size = float(min(max(target, 0.0), 0.30))
                entry_idx = i
                entry_price = cur_close
                stop_price = entry_price * (1 - BASE_ATR_MULT * a[i])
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
        elif use_time_stop and (i - entry_idx) >= TIME_STOP_DAYS:
            exit_reason = "time_stop"
        elif (use_confidence_flip and not np.isnan(conf_arr[i])
              and conf_arr[i] < CONFIDENCE_FLIP):
            exit_reason = "confidence_flip"
        elif (not use_confidence_flip and not np.isnan(delta_arr[i])
              and delta_arr[i] <= 0.0):
            # f2f_basic uses the underlying cross flipping negative as the
            # signal-based exit (analogous to baseline's death-cross). This
            # is logically the same exit fence as conf <= 0 with our ramp.
            exit_reason = "delta_flip"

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
    avg_size = float(np.mean([t["size"] for t in res.trades])) if n_tr else 0.0

    live_income = cagr_net * INITIAL_EQUITY * LIVE_DEGRADATION * TRADER_SPLIT
    return {
        "name": res.name,
        "n_trades": n_tr,
        "win_rate": win_rate,
        "avg_hold": avg_hold,
        "avg_size": avg_size,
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


def signal_correlation(bars: pd.DataFrame) -> float:
    """Daily Pearson correlation between baseline binary state and the f2f
    confidence series. Excludes warmup NaNs from both sides.

    Sanity check: if > 0.95 the new architecture is essentially the same
    trade with extra noise.
    """
    df = bars.reset_index(drop=True)
    base_state = build_baseline_signal(df["close"], BASE_FAST, BASE_SLOW)
    _, conf, _ = build_f2f_inputs(df["close"])
    aligned = pd.concat([base_state.rename("base"), conf.rename("conf")], axis=1).dropna()
    if len(aligned) < 30:
        return float("nan")
    return float(aligned["base"].corr(aligned["conf"]))


def _print_table(rows: list[dict]) -> None:
    print(pd.DataFrame(rows).to_string(index=False))


def _print_year_breakdown(label: str, m: dict) -> None:
    print(f"\nPER-YEAR breakdown for {label} ({m['name']})")
    print("  Year |   Ret    |   DD")
    print("  ---- | -------- | -------")
    for y in sorted(m["yearly_ret"].index):
        r = m["yearly_ret"][y]
        d = m["yearly_dd"][y]
        print(f"  {y} | {r*100:+7.2f}% | {d*100:5.2f}%")


def _print_target_years(name: str, m: dict) -> None:
    """Brief asks for 2017 bull, 2018 chop, 2020 bull, 2022 bear."""
    targets = [2017, 2018, 2020, 2022]
    print(f"\n  {name:<12s}", end="")
    for y in targets:
        r = m["yearly_ret"].get(y, np.nan)
        if np.isnan(r):
            print(f"  {y}: {'-':>8s}", end="")
        else:
            inc = r * INITIAL_EQUITY * LIVE_DEGRADATION * TRADER_SPLIT
            print(f"  {y}: {r*100:+6.1f}% (${inc:+,.0f})", end="")
    print()


def main() -> None:
    print("=" * 110)
    print("BTC FRICTION-ADJUSTED KELLY FORECAST-TO-FILL TEST (5-LAYER)")
    print("=" * 110)
    print(f"  Window: {START} -> {END}")
    print(f"  Base size: {BASE_SIZE*100:.0f}%  |  Cost: {COST_ROUND_TRIP_BPS}+{SLIPPAGE_BPS_PER_SIDE*2:g} bps  |  "
          f"Swap: {SWAP_PCT_PER_DAY*100:.4f}%/day weekly avg (live -0.072%/d)")
    print(f"  EWMA span: {EWMA_SPAN}d  |  Conf ramp: 0->{CONFIDENCE_RAMP_HI*100:.0f}%  |  "
          f"Vol target: {VOL_TARGET*100:.0f}%  |  Vol mult cap: {VOL_MULT_CAP}x  |  "
          f"Time stop: {TIME_STOP_DAYS}d")

    bars = fetch_btc()
    print(f"  Bars: {len(bars):,} from {bars['timestamp'].iloc[0].date()} to {bars['timestamp'].iloc[-1].date()}")

    # Run three configs
    base_res = run_baseline(bars)
    f2f_basic_res = run_f2f(bars, "f2f_basic_4xATR",
                            use_time_stop=False, use_confidence_flip=False)
    f2f_full_res = run_f2f(bars, "f2f_full_4xATR_90d_flip",
                           use_time_stop=True, use_confidence_flip=True)

    base_m = metrics(base_res)
    basic_m = metrics(f2f_basic_res)
    full_m = metrics(f2f_full_res)

    # 3-config comparison table
    print("\n" + "=" * 110)
    print("3-CONFIG COMPARISON")
    print("=" * 110)
    rows = []
    for m in [base_m, basic_m, full_m]:
        rows.append({
            "config": m["name"],
            "n_tr": m["n_trades"],
            "win%": f"{m['win_rate']*100:.1f}",
            "hold_d": f"{m['avg_hold']:.0f}",
            "avg_sz": f"{m['avg_size']*100:.1f}%",
            "CAGR_g": f"{m['cagr_gross']*100:+.2f}%",
            "CAGR_n": f"{m['cagr_net']*100:+.2f}%",
            "Sharpe": f"{m['sharpe']:.2f}",
            "MaxDD": f"{m['max_dd']*100:.1f}%",
            "WorstYr": f"{m['worst_year_ret']*100:+.1f}%",
            "WorstDay": f"{m['worst_day']*100:+.2f}%",
            "$/yr live": f"${m['live_income']:,.0f}",
        })
    _print_table(rows)

    # Target-year contribution snapshot
    print("\nTARGET-YEAR CONTRIBUTIONS (2017 bull / 2018 chop / 2020 bull / 2022 bear):")
    _print_target_years("baseline", base_m)
    _print_target_years("f2f_basic", basic_m)
    _print_target_years("f2f_full", full_m)

    # Signal correlation sanity check
    corr = signal_correlation(bars)
    print(f"\nSIGNAL CORRELATION (baseline binary state vs f2f confidence): {corr:.3f}")
    if corr > 0.95:
        print("  WARNING: correlation > 0.95 - the f2f architecture is essentially the same "
              "trade. Any lift will be marginal.")
    else:
        print("  Correlation is moderate - the f2f signal differs enough from baseline that "
              "improvement is plausible.")

    # Most promising = highest live income among non-baseline
    promising = max([basic_m, full_m], key=lambda x: x["live_income"])
    _print_year_breakdown("most promising", promising)

    # Verdict per brief criteria
    print("\n" + "=" * 110)
    print("VERDICT")
    print("=" * 110)
    base_inc = base_m["live_income"]
    base_dd = base_m["max_dd"]
    base_worst_yr = base_m["worst_year_ret"]
    threshold = 1000.0
    print(f"  Baseline live: ${base_inc:,.0f}/yr  |  MaxDD: {base_dd*100:.1f}%  |  "
          f"WorstYr: {base_worst_yr*100:+.1f}%")
    print(f"  Pass criteria: delta >= ${threshold:,.0f}/yr  AND  "
          f"MaxDD <= baseline + 1pp ({base_dd*100 + 1:.1f}%)  AND  "
          f"WorstYr >= baseline ({base_worst_yr*100:+.1f}%)")
    print()

    pass_results = []
    for m in [basic_m, full_m]:
        delta = m["live_income"] - base_inc
        dd_ok = m["max_dd"] <= base_dd + 0.01
        wy_ok = m["worst_year_ret"] >= base_worst_yr
        delta_ok = delta >= threshold
        ok = delta_ok and dd_ok and wy_ok
        flag = "PASS" if ok else "fail"
        print(f"  {m['name']:<26s}  delta=${delta:+,.0f}  "
              f"DD={m['max_dd']*100:.1f}%  WorstYr={m['worst_year_ret']*100:+.1f}%  "
              f"-> {flag}")
        print(f"    delta_ok={delta_ok}  dd_ok={dd_ok}  worstyr_ok={wy_ok}")
        if ok:
            pass_results.append((m, delta))
    print()
    if pass_results:
        pass_results.sort(key=lambda kv: kv[1], reverse=True)
        m, delta = pass_results[0]
        print(f"  WINNER: {m['name']}  (+${delta:,.0f}/yr live vs baseline)")
        print(f"  Implementation effort estimate: MEDIUM. Refactor btc_trend.py to add "
              f"smoothed-delta -> confidence -> vol-mult sizing layer (~80 LOC), wire "
              f"into btc_runner, add tests, run live in shadow mode for 2 weeks before "
              f"resizing live position.")
    else:
        print("  FAIL: no f2f config clears the bar.")


if __name__ == "__main__":
    main()
