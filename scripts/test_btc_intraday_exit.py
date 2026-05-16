"""BTC intraday-exit backtest (G1 from the swap-mitigation brainstorm).

Hypothesis: The current daily-bar exit fills at NEXT day's open after a death-cross
signal. Detecting and exiting on the signal earlier (intraday) saves up to 1 day
of swap per losing trade. Worth $200-500/yr at $200K if average savings ~1 day.

Risk: intraday whipsaws. False exits on noise spikes that recover by end of day
kill the trend's right tail.

Three intraday-exit variants tested against baseline daily exit:

  V0 baseline       : production behavior. Exit on daily death cross, fill at
                      next day's first 1h open (same-day open used as proxy).
  V1 rolling-daily  : compute "today's daily MA" each 1h using today's running
                      close. If running daily death cross fires, exit at current
                      1h close. Otherwise wait for daily close.
  V2 1h-MA cross    : exit on a fast intraday MA cross (72/1200 hourly = 3/50
                      daily-equivalent). Most aggressive — high false-exit risk.
  V3 4h-MA cross    : exit on a 4h MA cross (18/300 4h-equiv = 3/50 daily).
                      Middle ground between V1 and V2.

Backtest period: 2019-04-18 → 2026-05-15 (limited by CryptoCompare 1h history).
Data: data/btc_1h.csv (run scripts/fetch_btc_intraday.py first to populate).

Run: python -m scripts.test_btc_intraday_exit
"""
from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import pandas as pd

logging.basicConfig(level=logging.WARNING, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)

# Production stack
DAILY_FAST_MA = 3
DAILY_SLOW_MA = 50
ATR_STOP_MULT = 1.5
ATR_WINDOW = 14
POSITION_SIZE_PCT = 0.15

INITIAL_EQUITY = 100_000.0
LIVE_DEGRADATION = 0.60
TRADER_SPLIT = 0.80

COST_ROUND_TRIP_BPS = 10.0
SLIPPAGE_BPS_PER_SIDE = 5.0
COST_ONE_WAY = (COST_ROUND_TRIP_BPS / 2 + SLIPPAGE_BPS_PER_SIDE) / 1e4
SWAP_PCT_PER_DAY = 0.00072
SWAP_PCT_PER_HOUR = SWAP_PCT_PER_DAY / 24.0  # uniform-distribute across hours

B6_TRIGGER_ATR = 1.0
B6_ADDON_FRAC = 0.5

INTRADAY_CACHE = Path("data/btc_1h.csv")


def load_intraday() -> pd.DataFrame:
    if not INTRADAY_CACHE.exists():
        raise FileNotFoundError(
            f"{INTRADAY_CACHE} not found. Run: python -m scripts.fetch_btc_intraday"
        )
    df = pd.read_csv(INTRADAY_CACHE, parse_dates=["timestamp"])
    df = df.sort_values("timestamp").drop_duplicates("timestamp").reset_index(drop=True)
    return df


def resample_to_daily(df_1h: pd.DataFrame) -> pd.DataFrame:
    """Resample 1h to daily bars (UTC). Daily close = last 1h close in the day."""
    df = df_1h.set_index("timestamp").copy()
    daily = pd.DataFrame({
        "open":   df["open"].resample("1D").first(),
        "high":   df["high"].resample("1D").max(),
        "low":    df["low"].resample("1D").min(),
        "close":  df["close"].resample("1D").last(),
        "volume": df["volume"].resample("1D").sum(),
    })
    daily = daily.dropna()
    daily = daily.reset_index()
    return daily


def resample_to_4h(df_1h: pd.DataFrame) -> pd.DataFrame:
    df = df_1h.set_index("timestamp").copy()
    h4 = pd.DataFrame({
        "open":   df["open"].resample("4h").first(),
        "high":   df["high"].resample("4h").max(),
        "low":    df["low"].resample("4h").min(),
        "close":  df["close"].resample("4h").last(),
    }).dropna().reset_index()
    return h4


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


def precompute_intraday_signals(df_1h: pd.DataFrame, daily: pd.DataFrame) -> dict:
    """Build the various intraday signal series indexed by 1h timestamp."""
    sig_series = {}

    # V1: rolling-daily MA computed each 1h using today's running close.
    # Approach: for each 1h bar, take the daily close history up through
    # yesterday's daily close, plus today's running close (current 1h close)
    # and compute the 3/50 MA. If MA cross is below, signal exit.
    # Vectorized version: for each 1h bar at time t, today_running = close_1h[t].
    # The daily-rolling-3 = (daily_close[-2] + daily_close[-1] + today_running) / 3
    # The daily-rolling-50 = (daily_close[-49] + ... + daily_close[-1] + today_running) / 50
    # i.e. the running 3-day MA includes today's running close + last 2 completed daily closes
    daily_indexed = daily.set_index("timestamp")["close"]
    intraday_indexed = df_1h.set_index("timestamp").copy()

    # Map each 1h bar to its date and to the prior completed daily-close history
    intraday_indexed["date"] = intraday_indexed.index.normalize()
    daily_closes = daily_indexed.copy()

    # Build running daily 3/50 MAs using completed prior daily closes + today's running 1h close
    # Pre-build sum_3_prior and sum_50_prior for each date (sum of prior N-1 completed daily closes)
    daily_dates = daily_closes.index
    prior_close_2_sum = daily_closes.shift(1).rolling(2).sum()  # sum of last 2 completed prior daily closes
    prior_close_49_sum = daily_closes.shift(1).rolling(49).sum()  # last 49 completed prior daily closes

    prior_2 = prior_close_2_sum.reindex(daily_dates).to_dict()
    prior_49 = prior_close_49_sum.reindex(daily_dates).to_dict()

    fast3_running = []
    slow50_running = []
    valid = []
    for ts, row in intraday_indexed.iterrows():
        date = row["date"]
        if date not in prior_2 or pd.isna(prior_2[date]) or pd.isna(prior_49[date]):
            fast3_running.append(np.nan)
            slow50_running.append(np.nan)
            valid.append(False)
            continue
        running_close = row["close"]
        f3 = (prior_2[date] + running_close) / 3.0
        s50 = (prior_49[date] + running_close) / 50.0
        fast3_running.append(f3)
        slow50_running.append(s50)
        valid.append(True)

    intraday_indexed["v1_fast"] = fast3_running
    intraday_indexed["v1_slow"] = slow50_running
    intraday_indexed["v1_sig"] = (intraday_indexed["v1_fast"] > intraday_indexed["v1_slow"]).astype(float)
    intraday_indexed.loc[~np.array(valid), "v1_sig"] = np.nan

    # V2: 1h MA cross with 72/1200 windows (3/50 daily-equivalent in hours)
    sig_v2 = _golden_cross(df_1h["close"], 72, 1200)
    sig_v2.index = df_1h["timestamp"]
    intraday_indexed["v2_sig"] = sig_v2.reindex(intraday_indexed.index).values

    # V3: 4h MA cross with 18/300 (3/50 in 4h-equivalent)
    h4 = resample_to_4h(df_1h)
    sig_v3 = _golden_cross(h4["close"], 18, 300)
    sig_v3.index = h4["timestamp"]
    sig_v3_reindexed = sig_v3.reindex(intraday_indexed.index, method="ffill")
    intraday_indexed["v3_sig"] = sig_v3_reindexed.values

    return {
        "intraday": intraday_indexed.reset_index(),
        "daily": daily,
    }


def _backtest(daily: pd.DataFrame, intraday: pd.DataFrame, exit_variant: str) -> dict:
    """Backtest with daily entry + parameterized exit.

    exit_variant:
       'V0_daily'         : exit at next daily open after death cross
       'V1_running_daily' : exit at first 1h where running daily MA flips to death cross
       'V2_1h_cross'      : exit at first 1h where 72/1200 1h MA flips down
       'V3_4h_cross'      : exit at first 4h where 18/300 4h MA flips down
    """
    daily = daily.copy().reset_index(drop=True)
    close = daily["close"].values
    low = daily["low"].values
    n = len(daily)
    if n < DAILY_SLOW_MA + ATR_WINDOW + 10:
        return None

    atr_pct_s = _atr_pct(daily["close"], daily["high"], daily["low"])
    atr_price_s = _atr_price(daily["close"], daily["high"], daily["low"])
    daily_sig = _golden_cross(daily["close"], DAILY_FAST_MA, DAILY_SLOW_MA).values

    # Index intraday by date for quick lookup
    intraday = intraday.copy()
    intraday["date"] = intraday["timestamp"].dt.normalize()
    intraday_by_date = {date: g.reset_index(drop=True)
                        for date, g in intraday.groupby("date")}

    daily_dates = pd.DatetimeIndex(daily["timestamp"]).normalize()

    daily_net = np.zeros(n)
    in_position = False
    entry_bar = -1
    entry_price = 0.0
    entry_atr_price_v = 0.0
    main_stop_price = 0.0
    main_be_fired = False
    b6_fired = False
    b6_entry_price = 0.0
    trades = []
    intraday_exits = 0
    daily_exits = 0
    swap_days_accrued = 0.0

    start_i = max(DAILY_SLOW_MA, ATR_WINDOW + 1)

    for i in range(start_i, n):
        prev_close = close[i - 1]
        cur_close = close[i]
        cur_sig = daily_sig[i] if not np.isnan(daily_sig[i]) else 0.0
        cur_atr_pct = float(atr_pct_s.iloc[i]) if not np.isnan(atr_pct_s.iloc[i]) else 0.0
        cur_atr_price = float(atr_price_s.iloc[i]) if not np.isnan(atr_price_s.iloc[i]) else 0.0

        if not in_position:
            if cur_sig == 1.0 and cur_atr_pct > 0:
                in_position = True
                entry_bar = i
                entry_price = cur_close
                entry_atr_price_v = cur_atr_price
                main_stop_price = entry_price * (1.0 - ATR_STOP_MULT * cur_atr_pct)
                main_be_fired = False
                b6_fired = False
                b6_entry_price = 0.0
                daily_net[i] -= COST_ONE_WAY * POSITION_SIZE_PCT
            continue

        # Default daily MTM
        exit_reason = None
        fill_price = cur_close
        marginal_ret = (cur_close - prev_close) / prev_close
        # Track effective swap days used for this day (1.0 default for full-day hold)
        swap_day_frac = 1.0

        # Daily-level checks
        # 1. Stop hit (intraday on daily low) — always wins over death-cross signal
        if low[i] < main_stop_price:
            exit_reason = "main_stop"
            fill_price = main_stop_price
            marginal_ret = (main_stop_price - prev_close) / prev_close
            daily_exits += 1
            # Stop is a hard intra-bar trigger — assume same-day fill at stop price
            swap_day_frac = 0.5  # average half-day swap accrual (intra-bar)

        if exit_reason is None:
            # 2. Intraday MA-flip exit check (depends on variant)
            cur_date = daily_dates[i]
            if cur_date in intraday_by_date and exit_variant != "V0_daily":
                intraday_today = intraday_by_date[cur_date]
                col_map = {
                    "V1_running_daily": "v1_sig",
                    "V2_1h_cross": "v2_sig",
                    "V3_4h_cross": "v3_sig",
                }
                sig_col = col_map.get(exit_variant)
                if sig_col is not None and sig_col in intraday_today.columns:
                    sigs_today = intraday_today[sig_col].values
                    # Find the first 1h bar in today where the signal flips to 0 (death cross)
                    flipped = None
                    for idx, s in enumerate(sigs_today):
                        if not np.isnan(s) and s == 0.0:
                            flipped = idx
                            break
                    if flipped is not None:
                        flip_close = float(intraday_today["close"].iloc[flipped])
                        exit_reason = f"intraday_{exit_variant}"
                        fill_price = flip_close
                        marginal_ret = (flip_close - prev_close) / prev_close
                        # Fraction of day held = hours_until_flip / 24
                        hour_of_day = intraday_today["timestamp"].iloc[flipped].hour
                        swap_day_frac = (hour_of_day + 1) / 24.0
                        intraday_exits += 1

            # 3. Daily death-cross (if no intraday flip caught it)
            if exit_reason is None and cur_sig == 0.0:
                exit_reason = "daily_death_cross"
                daily_exits += 1

        # MTM with possibly-reduced swap day fraction
        daily_net[i] += (
            marginal_ret * POSITION_SIZE_PCT
            - SWAP_PCT_PER_DAY * POSITION_SIZE_PCT * swap_day_frac
        )
        swap_days_accrued += swap_day_frac

        addon_size = POSITION_SIZE_PCT * B6_ADDON_FRAC
        if b6_fired:
            if exit_reason is not None:
                addon_fill = fill_price
                addon_raw_pnl = (addon_fill - b6_entry_price) / b6_entry_price
                addon_gross = max(addon_raw_pnl, 0.0) * addon_size
                daily_net[i] += addon_gross - SWAP_PCT_PER_DAY * addon_size * swap_day_frac
                daily_net[i] -= COST_ONE_WAY * addon_size
            else:
                daily_net[i] += (
                    marginal_ret * addon_size - SWAP_PCT_PER_DAY * addon_size * swap_day_frac
                )

        if exit_reason is not None:
            daily_net[i] -= COST_ONE_WAY * POSITION_SIZE_PCT
            trades.append({
                "entry_bar": entry_bar, "exit_bar": i,
                "pnl_pct": (fill_price - entry_price) / entry_price,
                "reason": exit_reason,
                "days_held": i - entry_bar,
                "swap_day_frac_final": swap_day_frac,
            })
            in_position = False
            entry_bar = -1
            entry_price = 0.0
            main_be_fired = False
            b6_fired = False
        else:
            if not b6_fired and entry_atr_price_v > 0:
                unrealized_atr = (cur_close - entry_price) / entry_atr_price_v
                if unrealized_atr >= B6_TRIGGER_ATR:
                    b6_fired = True
                    b6_entry_price = cur_close
                    daily_net[i] -= COST_ONE_WAY * addon_size
            if not main_be_fired and entry_atr_price_v > 0:
                unrealized_atr = (cur_close - entry_price) / entry_atr_price_v
                if unrealized_atr >= B6_TRIGGER_ATR and main_stop_price < entry_price:
                    main_stop_price = entry_price
                    main_be_fired = True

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
    avg_days_held = float(np.mean([t["days_held"] for t in trades])) if trades else 0.0
    swap_total_pct = swap_days_accrued * SWAP_PCT_PER_DAY * POSITION_SIZE_PCT * 100

    return {
        "cagr": cagr, "sharpe": sharpe, "max_dd": max_dd,
        "live_income": live_income, "n_trades": len(trades),
        "intraday_exits": intraday_exits,
        "daily_exits": daily_exits,
        "avg_days_held": avg_days_held,
        "swap_total_pct": swap_total_pct,
    }


def slice_daily_intraday(daily: pd.DataFrame, intraday: pd.DataFrame,
                         start: str, end: str):
    d_mask = (daily["timestamp"] >= start) & (daily["timestamp"] <= end)
    i_mask = (intraday["timestamp"] >= start) & (intraday["timestamp"] <= end)
    return daily[d_mask].reset_index(drop=True), intraday[i_mask].reset_index(drop=True)


def main():
    print("=" * 100)
    print("BTC INTRADAY-EXIT BACKTEST (G1) — exit early on intraday signal flip")
    print("=" * 100)
    print(f"  Production stack: {DAILY_FAST_MA}/{DAILY_SLOW_MA} daily MA, ATR={ATR_STOP_MULT}x, "
          f"B6 enabled, main BE, swap -{SWAP_PCT_PER_DAY*100:.3f}%/day")
    print()

    print("  Loading 1h BTC cache + resampling to daily...")
    df_1h = load_intraday()
    daily = resample_to_daily(df_1h)
    print(f"    1h bars:   {len(df_1h):,}  ({df_1h['timestamp'].min().date()} -> {df_1h['timestamp'].max().date()})")
    print(f"    Daily bars: {len(daily):,}  ({daily['timestamp'].min().date()} -> {daily['timestamp'].max().date()})")

    print("  Precomputing intraday signals (V1/V2/V3)...")
    signals = precompute_intraday_signals(df_1h, daily)
    intraday = signals["intraday"]

    print()
    print("=" * 100)
    print("PHASE 1 — FULL PERIOD")
    print("=" * 100)

    full_start = daily["timestamp"].min().strftime("%Y-%m-%d")
    full_end = daily["timestamp"].max().strftime("%Y-%m-%d")
    print(f"  Period: {full_start} to {full_end}\n")

    variants = ["V0_daily", "V1_running_daily", "V2_1h_cross", "V3_4h_cross"]
    print(f"  {'Variant':<22} {'live$/yr':>10} {'delta':>10} {'Sharpe':>7} {'MaxDD':>7} "
          f"{'#trd':>5} {'avgD':>5} {'intraEX':>8} {'dayEX':>6} {'swap%':>7}")
    print("  " + "-" * 100)

    results = {}
    baseline_r = None
    for v in variants:
        r = _backtest(daily, intraday, v)
        if r is None:
            continue
        results[v] = r
        if v == "V0_daily":
            baseline_r = r
        delta = r["live_income"] - baseline_r["live_income"] if baseline_r else 0
        marker = " <-- baseline" if v == "V0_daily" else ""
        print(f"  {v:<22} {r['live_income']:>10,.0f} {delta:>+10,.0f} "
              f"{r['sharpe']:>7.3f} {r['max_dd']:>6.1%} {r['n_trades']:>5} "
              f"{r['avg_days_held']:>5.1f} {r['intraday_exits']:>8} "
              f"{r['daily_exits']:>6} {r['swap_total_pct']:>6.1f}%{marker}")

    # =====================================================================
    # PHASE 2: Per-window stability (3 sub-windows: 2019-2021, 2021-2023, 2023-2026)
    # =====================================================================
    print()
    print("=" * 100)
    print("PHASE 2 — PER-WINDOW STABILITY")
    print("=" * 100)

    windows = [
        ("2019-2021", "2019-04-18", "2021-04-17"),
        ("2021-2023", "2021-04-18", "2023-04-17"),
        ("2023-2026", "2023-04-18", "2026-05-15"),
    ]

    print(f"  {'Variant':<22} " + "  ".join(f"{n:>11}" for n, _, _ in windows) + f"  {'wins':>5}")
    print("  " + "-" * 80)

    # Baseline per window
    base_per_window = []
    for wname, start, end in windows:
        d_slice, i_slice = slice_daily_intraday(daily, intraday, start, end)
        r = _backtest(d_slice, i_slice, "V0_daily")
        base_per_window.append(r["live_income"] if r else 0.0)

    # Show baseline first
    print(f"  {'V0_daily (baseline)':<22} " +
          "  ".join(f"{b:>+11,.0f}" for b in base_per_window) + f"  {'-':>5}")

    for v in ["V1_running_daily", "V2_1h_cross", "V3_4h_cross"]:
        per_window_delta = []
        for i, (wname, start, end) in enumerate(windows):
            d_slice, i_slice = slice_daily_intraday(daily, intraday, start, end)
            r = _backtest(d_slice, i_slice, v)
            inc = r["live_income"] if r else 0.0
            per_window_delta.append(inc - base_per_window[i])
        wins = sum(1 for d in per_window_delta if d > 0)
        delta_strs = "  ".join(f"{d:>+11,.0f}" for d in per_window_delta)
        print(f"  {v:<22} {delta_strs}  {wins}/3")

    # =====================================================================
    # PHASE 3: Verdict
    # =====================================================================
    print()
    print("=" * 100)
    print("VERDICT")
    print("=" * 100)
    positives = [
        (v, r["live_income"] - baseline_r["live_income"])
        for v, r in results.items()
        if v != "V0_daily" and r["live_income"] > baseline_r["live_income"]
    ]
    if not positives:
        print("  No intraday-exit variant improves on production. ")
        print("  Either the savings from earlier exit are too small to overcome")
        print("  intraday whipsaw noise, OR the data window is too narrow to see edge.")
    else:
        positives.sort(key=lambda x: -x[1])
        best_v, best_delta = positives[0]
        best_r = results[best_v]
        print(f"  BEST: {best_v}")
        print(f"    Full-period lift: ${best_delta:+,.0f}/yr @$100K  (${best_delta*2:+,.0f} @$200K)")
        print(f"    Sharpe: {best_r['sharpe']:.3f}  (baseline {baseline_r['sharpe']:.3f})")
        print(f"    MaxDD:  {best_r['max_dd']:.2%}  (baseline {baseline_r['max_dd']:.2%})")
        print(f"    Intraday exits: {best_r['intraday_exits']} / "
              f"{best_r['intraday_exits'] + best_r['daily_exits']} total exits")
        print(f"    Swap drag : {best_r['swap_total_pct']:.1f}% "
              f"(baseline {baseline_r['swap_total_pct']:.1f}%)")
        print()
        if best_delta > 200 and best_r["sharpe"] >= baseline_r["sharpe"] * 0.95:
            print("  Promising — recommend walk-forward validation before deployment.")
        else:
            print("  Marginal — not strong enough to justify architectural complexity.")

    print()
    print("=" * 100)


if __name__ == "__main__":
    main()
