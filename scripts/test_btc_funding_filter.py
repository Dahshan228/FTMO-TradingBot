"""BTC funding-rate entry filter (C4 from the swap-mitigation brainstorm).

Hypothesis: BTC perpetual-futures funding rate is a real-time mania gauge.
High positive funding = longs paying shorts = overcrowded long positioning =
late-cycle. Blocking new entries during mania conditions might filter out the
weakest late-cycle trends that historically eat swap without delivering alpha.

Data source: Deribit BTC-PERPETUAL funding rate history (free public API,
not US-IP-blocked). Returns 8-hour 'interest_8h' values from ~2018-08 forward.
Aggregated to daily mean, then compared against rolling percentile baseline.

Filters tested (all on production 3/50 + B6 + main BE + ATR=1.5 stack):
  - baseline                       : no filter (production)
  - funding < median(60d)          : enter only when current funding below
                                     trailing 60-day median
  - funding < pct(60d, 75)         : enter only below 75th percentile
  - funding < pct(60d, 90)         : enter only below 90th percentile (loose)
  - funding < pct(60d, 50)         : enter only below 50th percentile (tight)
  - funding < pct(120d, 75)        : same as 75th but longer baseline

Run: python -m scripts.test_btc_funding_filter
"""
from __future__ import annotations

import json
import logging
import time
import urllib.request
from datetime import datetime
from typing import Callable

import numpy as np
import pandas as pd
import yfinance as yf

logging.basicConfig(level=logging.WARNING, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)

# Production stack
FAST_MA = 3
SLOW_MA = 50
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

B6_TRIGGER_ATR = 1.0
B6_ADDON_FRAC = 0.5

DERIBIT_FUNDING_URL = (
    "https://www.deribit.com/api/v2/public/get_funding_rate_history"
    "?instrument_name=BTC-PERPETUAL"
    "&start_timestamp={start}&end_timestamp={end}"
)


def fetch_deribit_funding(start_ts_ms: int, end_ts_ms: int,
                          chunk_days: int = 30) -> pd.DataFrame:
    """Pull funding history in chunked windows. Deribit caps response size,
    so we paginate ~30-day windows."""
    chunk_ms = chunk_days * 24 * 3600 * 1000
    rows = []
    cur_start = start_ts_ms
    while cur_start < end_ts_ms:
        cur_end = min(cur_start + chunk_ms, end_ts_ms)
        url = DERIBIT_FUNDING_URL.format(start=cur_start, end=cur_end)
        req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
        try:
            with urllib.request.urlopen(req, timeout=20) as resp:
                data = json.loads(resp.read())
        except Exception as exc:
            logger.warning("Deribit fetch failed for window %s-%s: %s",
                           cur_start, cur_end, exc)
            cur_start = cur_end
            time.sleep(0.5)
            continue
        if "result" not in data or not data["result"]:
            cur_start = cur_end
            time.sleep(0.5)
            continue
        rows.extend(data["result"])
        cur_start = cur_end
        time.sleep(0.3)  # be polite

    if not rows:
        return pd.DataFrame(columns=["timestamp", "interest_8h"])
    df = pd.DataFrame(rows)
    df["timestamp"] = pd.to_datetime(df["timestamp"], unit="ms")
    return df[["timestamp", "interest_8h"]].sort_values("timestamp").reset_index(drop=True)


def fetch_btc() -> pd.DataFrame:
    df = yf.Ticker("BTC-USD").history(
        start="2010-01-01", end="2026-05-15", interval="1d", auto_adjust=False,
    )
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


def _backtest(bars: pd.DataFrame, allow_entry_fn: Callable[[int], bool]) -> dict:
    """Backtest with entry-only filter as a closure over the bar index."""
    df = bars.copy().reset_index(drop=True)
    close = df["close"].values
    low = df["low"].values
    n = len(df)
    if n < SLOW_MA + ATR_WINDOW + 10:
        return None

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
    trades = []
    entries_blocked = 0

    start_i = max(SLOW_MA, ATR_WINDOW + 1)

    for i in range(start_i, n):
        prev_close = close[i - 1]
        cur_close = close[i]
        cur_sig = sig[i] if not np.isnan(sig[i]) else 0.0
        cur_atr_pct = float(atr_pct_s.iloc[i]) if not np.isnan(atr_pct_s.iloc[i]) else 0.0
        cur_atr_price = float(atr_price_s.iloc[i]) if not np.isnan(atr_price_s.iloc[i]) else 0.0

        if not in_position:
            if cur_sig == 1.0 and cur_atr_pct > 0:
                if allow_entry_fn(i):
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
                else:
                    entries_blocked += 1
            continue

        exit_reason = None
        fill_price = cur_close
        marginal_ret = (cur_close - prev_close) / prev_close

        if low[i] < main_stop_price:
            exit_reason = "main_stop"
            fill_price = main_stop_price
            marginal_ret = (main_stop_price - prev_close) / prev_close
        elif cur_sig == 0.0:
            exit_reason = "death_cross"

        daily_net[i] += (
            marginal_ret * POSITION_SIZE_PCT
            - SWAP_PCT_PER_DAY * POSITION_SIZE_PCT
        )

        addon_size = POSITION_SIZE_PCT * B6_ADDON_FRAC
        if b6_fired:
            if exit_reason is not None:
                addon_fill = fill_price
                addon_raw_pnl = (addon_fill - b6_entry_price) / b6_entry_price
                addon_gross = max(addon_raw_pnl, 0.0) * addon_size
                daily_net[i] += addon_gross - SWAP_PCT_PER_DAY * addon_size
                daily_net[i] -= COST_ONE_WAY * addon_size
            else:
                daily_net[i] += (
                    marginal_ret * addon_size - SWAP_PCT_PER_DAY * addon_size
                )

        if exit_reason is not None:
            daily_net[i] -= COST_ONE_WAY * POSITION_SIZE_PCT
            trades.append({
                "entry_bar": entry_bar, "exit_bar": i,
                "pnl_pct": (fill_price - entry_price) / entry_price,
                "reason": exit_reason,
                "days_held": i - entry_bar,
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

    return {
        "cagr": cagr, "sharpe": sharpe, "max_dd": max_dd,
        "live_income": live_income, "n_trades": len(trades),
        "entries_blocked": entries_blocked,
        "avg_days_held": avg_days_held,
    }


def slice_bars(bars: pd.DataFrame, start: str, end: str) -> pd.DataFrame:
    mask = (bars["timestamp"] >= start) & (bars["timestamp"] <= end)
    return bars[mask].reset_index(drop=True)


def main():
    print("=" * 100)
    print("BTC FUNDING-RATE ENTRY FILTER (C4) — perpetual-futures mania gauge")
    print("=" * 100)
    print(f"  Production stack: {FAST_MA}/{SLOW_MA} MA, ATR={ATR_STOP_MULT}x, "
          f"B6 enabled, main BE @+1 ATR, swap -{SWAP_PCT_PER_DAY*100:.3f}%/day")
    print()

    # Fetch BTC bars (full history, but we'll only test 2019+ where funding data exists)
    bars = fetch_btc()
    print(f"  Loaded {len(bars)} BTC bars")

    # Fetch funding-rate history from Deribit (BTC-PERPETUAL launched ~2018-08)
    print(f"  Fetching Deribit BTC-PERPETUAL funding history (2018-08 -> 2026-05)...")
    start_ts = int(datetime(2018, 8, 1).timestamp() * 1000)
    end_ts = int(datetime(2026, 5, 15).timestamp() * 1000)
    funding = fetch_deribit_funding(start_ts, end_ts, chunk_days=30)
    if funding.empty:
        print("  ERROR: no funding data retrieved. Test cannot proceed.")
        return
    print(f"  Loaded {len(funding)} funding records "
          f"({funding['timestamp'].min().date()} -> {funding['timestamp'].max().date()})")

    # Aggregate funding to daily mean. interest_8h is the 8-hour interest rate;
    # daily equivalent = 3 * mean (since there are 3 8-hour periods per day).
    funding["date"] = funding["timestamp"].dt.normalize()
    daily_funding = funding.groupby("date")["interest_8h"].mean().reset_index()
    daily_funding["funding_daily"] = daily_funding["interest_8h"] * 3.0  # rough daily-equivalent
    daily_funding = daily_funding.rename(columns={"date": "timestamp"})
    daily_funding["timestamp"] = pd.to_datetime(daily_funding["timestamp"]).dt.tz_localize(None)
    print(f"  Aggregated to {len(daily_funding)} daily funding observations")
    print(f"  Funding stats: median={daily_funding['funding_daily'].median()*100:.4f}%/day  "
          f"p90={daily_funding['funding_daily'].quantile(0.9)*100:.4f}%/day  "
          f"max={daily_funding['funding_daily'].max()*100:.4f}%/day")
    print()

    # Align funding to BTC bar timestamps
    funding_indexed = daily_funding.set_index("timestamp")["funding_daily"]
    btc_index = pd.DatetimeIndex(bars["timestamp"])
    funding_aligned = funding_indexed.reindex(btc_index).ffill(limit=3)

    # Compute rolling percentiles
    def rolling_pct(series, window, q):
        return series.rolling(window=window, min_periods=max(20, window // 2)).quantile(q)

    funding_med_60 = rolling_pct(funding_aligned, 60, 0.5)
    funding_p25_60 = rolling_pct(funding_aligned, 60, 0.25)
    funding_p50_60 = funding_med_60
    funding_p75_60 = rolling_pct(funding_aligned, 60, 0.75)
    funding_p90_60 = rolling_pct(funding_aligned, 60, 0.9)
    funding_p75_120 = rolling_pct(funding_aligned, 120, 0.75)

    def make_filter(threshold_series):
        thresh_arr = threshold_series.values
        funding_arr = funding_aligned.values
        def f(i: int) -> bool:
            if i >= len(funding_arr) or np.isnan(funding_arr[i]):
                return True  # missing data = no filter
            if i >= len(thresh_arr) or np.isnan(thresh_arr[i]):
                return True
            return funding_arr[i] <= thresh_arr[i]
        return f

    def always_true(i: int) -> bool:
        return True

    filters = [
        ("baseline (no filter)", always_true),
        ("funding <= p50 (median 60d)", make_filter(funding_p50_60)),
        ("funding <= p75 60d", make_filter(funding_p75_60)),
        ("funding <= p90 60d (loose)", make_filter(funding_p90_60)),
        ("funding <= p25 60d (tight)", make_filter(funding_p25_60)),
        ("funding <= p75 120d", make_filter(funding_p75_120)),
    ]

    # =====================================================================
    # PHASE 1: 2019-2026 sweep (funding data starts 2018-08, give 6mo warmup)
    # =====================================================================
    test_bars = slice_bars(bars, "2019-01-01", "2026-05-15")
    # IMPORTANT: filters index into funding_aligned by BTC bar index. The bar
    # indices in test_bars are 0..len(test_bars)-1 BUT funding_aligned is indexed
    # by full-bar position. We need to slice funding_aligned to match.
    test_index_start = bars[bars["timestamp"] >= "2019-01-01"].index[0]
    funding_aligned_test = funding_aligned.iloc[test_index_start:].reset_index(drop=True)
    funding_p50_test = funding_p50_60.iloc[test_index_start:].reset_index(drop=True)
    funding_p75_test = funding_p75_60.iloc[test_index_start:].reset_index(drop=True)
    funding_p90_test = funding_p90_60.iloc[test_index_start:].reset_index(drop=True)
    funding_p25_test = funding_p25_60.iloc[test_index_start:].reset_index(drop=True)
    funding_p75_120_test = funding_p75_120.iloc[test_index_start:].reset_index(drop=True)

    # Rebuild filters against the test-window indexing
    def make_test_filter(threshold_series):
        thresh_arr = threshold_series.values
        funding_arr = funding_aligned_test.values
        def f(i: int) -> bool:
            if i >= len(funding_arr) or np.isnan(funding_arr[i]):
                return True
            if i >= len(thresh_arr) or np.isnan(thresh_arr[i]):
                return True
            return funding_arr[i] <= thresh_arr[i]
        return f

    filters = [
        ("baseline (no filter)", always_true),
        ("funding <= p50 60d", make_test_filter(funding_p50_test)),
        ("funding <= p75 60d", make_test_filter(funding_p75_test)),
        ("funding <= p90 60d", make_test_filter(funding_p90_test)),
        ("funding <= p25 60d", make_test_filter(funding_p25_test)),
        ("funding <= p75 120d", make_test_filter(funding_p75_120_test)),
    ]

    print("=" * 100)
    print("PHASE 1 — 2019-2026 SWEEP")
    print("=" * 100)
    print(f"  Test window: 2019-01-01 to 2026-05-15  ({len(test_bars)} bars)")
    print()

    baseline_r = None
    print(f"  {'Filter':<35} {'live$/yr':>10} {'delta':>10} {'Sharpe':>7} {'MaxDD':>7} {'#trd':>5} {'avgD':>5} {'blocked':>8}")
    print("  " + "-" * 100)
    results = {}
    for name, f in filters:
        r = _backtest(test_bars, f)
        if r is None:
            continue
        results[name] = r
        if baseline_r is None:
            baseline_r = r
        delta = r["live_income"] - baseline_r["live_income"]
        print(f"  {name:<35} {r['live_income']:>10,.0f} {delta:>+10,.0f} "
              f"{r['sharpe']:>7.3f} {r['max_dd']:>6.1%} {r['n_trades']:>5} "
              f"{r['avg_days_held']:>5.1f} {r['entries_blocked']:>8}")

    print()
    print("=" * 100)
    print("VERDICT")
    print("=" * 100)
    positives = [
        (name, r["live_income"] - baseline_r["live_income"])
        for name, r in results.items()
        if name != "baseline (no filter)" and r["live_income"] > baseline_r["live_income"]
    ]
    if not positives:
        print("  No funding-rate filter improves on production. Mania gauge fails")
        print("  as an entry signal for the fast-MA trend system.")
    else:
        positives.sort(key=lambda x: -x[1])
        best = positives[0]
        print(f"  BEST: {best[0]}  ${best[1]:+,.0f}/yr lift")
        print(f"  Needs walk-forward validation before deployment recommendation.")


if __name__ == "__main__":
    main()
