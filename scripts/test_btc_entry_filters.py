"""BTC entry-filter sweep — swap mitigation through smarter entries.

Tests entry-side filters that reduce swap exposure WITHOUT exiting or shrinking
positions (which prior research shows clips the right tail). All filters share
the production stack: 3/50 MA, ATR=1.5x, B6 addon enabled, main BE @ +1 ATR,
measured swap -0.072%/day.

Filters tested (categories C1, C2, C3, C5 from the swap brainstorm):
  - C1 pre_wed   : skip entries on Mon/Tue (defer until Thu past triple-swap)
  - C2 confirm_N : require N consecutive cross-up days before entering
  - C3 carry_X   : require MA gap (fast-slow)/close > X% (signal-strength gate)
  - C5 dxy       : block entry when DXY 20d momentum > 0 (USD rallying)
  - Stacks       : confirm_2+dxy, confirm_2+carry_1, etc.

Outputs:
  - 2014-2026 full-period income vs production
  - Per-window (4 regime windows) wins/losses
  - Trade count vs production (entries skipped is the swap-mitigation channel)

Run: python -m scripts.test_btc_entry_filters
"""
from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Callable

import numpy as np
import pandas as pd
import yfinance as yf

logging.basicConfig(level=logging.WARNING, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)

# Production stack (matches settings.yaml as of 2026-05-15)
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

DATA_START = "2010-01-01"
DATA_END = "2026-05-15"

REGIME_WINDOWS = [
    ("2014-2016", "2014-01-01", "2016-12-31"),
    ("2017-2019", "2017-01-01", "2019-12-31"),
    ("2020-2022", "2020-01-01", "2022-12-31"),
    ("2023-2026", "2023-01-01", "2026-05-15"),
]


def fetch_btc() -> pd.DataFrame:
    df = yf.Ticker("BTC-USD").history(
        start=DATA_START, end=DATA_END, interval="1d", auto_adjust=False,
    )
    df = df.reset_index()
    df.columns = [str(c).lower() for c in df.columns]
    if "date" in df.columns:
        df = df.rename(columns={"date": "timestamp"})
    df["timestamp"] = pd.to_datetime(df["timestamp"]).dt.tz_localize(None)
    return df[["timestamp", "open", "high", "low", "close"]].dropna().reset_index(drop=True)


def fetch_dxy() -> pd.DataFrame:
    """DXY index from yfinance. Used by the C5 filter."""
    df = yf.Ticker("DX-Y.NYB").history(
        start=DATA_START, end=DATA_END, interval="1d", auto_adjust=False,
    )
    df = df.reset_index()
    df.columns = [str(c).lower() for c in df.columns]
    if "date" in df.columns:
        df = df.rename(columns={"date": "timestamp"})
    df["timestamp"] = pd.to_datetime(df["timestamp"]).dt.tz_localize(None)
    return df[["timestamp", "close"]].dropna().reset_index(drop=True)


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


def _ma_gap_pct(close, fast, slow):
    """(fast_MA - slow_MA) / close — signed, positive when fast above slow."""
    f = close.rolling(fast).mean()
    s = close.rolling(slow).mean()
    return (f - s) / close


def _dxy_mom20(dxy_close):
    return dxy_close.pct_change(20)


@dataclass
class FilterContext:
    """Per-bar info available to an entry filter."""
    timestamp: pd.Timestamp
    sig: float
    prev_sig_block: list[float]  # last N signals (most recent first)
    ma_gap: float                # (fast-slow)/close
    dxy_mom20: float             # NaN if DXY unavailable

    @property
    def weekday(self) -> int:
        return self.timestamp.weekday()  # 0=Mon, 6=Sun


# Filter callable: returns True if entry is allowed on this bar
EntryFilter = Callable[[FilterContext], bool]


def filter_baseline(ctx: FilterContext) -> bool:
    return True


def filter_pre_wed_skip(ctx: FilterContext) -> bool:
    """C1: skip Mon (0) and Tue (1) entries — defer to Wed/Thu past the
    triple-swap charge. Wed (2) entries already absorb the triple swap if
    they last only a day, but at least they're entering AT the worst day
    rather than carrying through it."""
    return ctx.weekday >= 2


def make_confirm_n(n: int) -> EntryFilter:
    """C2: require N consecutive cross-up days before allowing entry."""
    def f(ctx: FilterContext) -> bool:
        if ctx.sig != 1.0:
            return False
        recent = ctx.prev_sig_block[: n - 1]
        return all(s == 1.0 for s in recent) and len(recent) == n - 1
    return f


def make_carry_gate(threshold_pct: float) -> EntryFilter:
    """C3: require MA gap > threshold% — only enter when fast MA is decisively
    above slow MA. Targets the 'barely a signal' entries that often whipsaw."""
    def f(ctx: FilterContext) -> bool:
        return not np.isnan(ctx.ma_gap) and ctx.ma_gap >= threshold_pct / 100.0
    return f


def filter_dxy(ctx: FilterContext) -> bool:
    """C5: block entry when DXY 20-day momentum is positive (USD rallying).
    BTC tends to fail in strong-USD regimes."""
    if np.isnan(ctx.dxy_mom20):
        return True  # no DXY data = no filter
    return ctx.dxy_mom20 <= 0


def compose_and(*filters: EntryFilter) -> EntryFilter:
    """Stack multiple filters with AND logic."""
    def f(ctx: FilterContext) -> bool:
        return all(g(ctx) for g in filters)
    return f


def _backtest(bars: pd.DataFrame, dxy_aligned: pd.Series,
              entry_filter: EntryFilter) -> dict:
    """Full production-stack backtest with parameterized entry filter."""
    df = bars.copy().reset_index(drop=True)
    close = df["close"].values
    low = df["low"].values
    n = len(df)
    if n < SLOW_MA + ATR_WINDOW + 10:
        return None

    atr_pct_s = _atr_pct(df["close"], df["high"], df["low"])
    atr_price_s = _atr_price(df["close"], df["high"], df["low"])
    sig = _golden_cross(df["close"], FAST_MA, SLOW_MA).values
    ma_gap = _ma_gap_pct(df["close"], FAST_MA, SLOW_MA).values
    dxy_mom = dxy_aligned.values if dxy_aligned is not None else np.full(n, np.nan)
    timestamps = pd.DatetimeIndex(df["timestamp"])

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
    entries_taken = 0

    start_i = max(SLOW_MA, ATR_WINDOW + 1)

    for i in range(start_i, n):
        prev_close = close[i - 1]
        cur_close = close[i]
        cur_sig = sig[i] if not np.isnan(sig[i]) else 0.0
        cur_atr_pct = float(atr_pct_s.iloc[i]) if not np.isnan(atr_pct_s.iloc[i]) else 0.0
        cur_atr_price = float(atr_price_s.iloc[i]) if not np.isnan(atr_price_s.iloc[i]) else 0.0
        cur_ma_gap = float(ma_gap[i]) if not np.isnan(ma_gap[i]) else float("nan")
        cur_dxy_mom = float(dxy_mom[i]) if i < len(dxy_mom) else float("nan")

        if not in_position:
            if cur_sig == 1.0 and cur_atr_pct > 0:
                prev_sigs = [
                    sig[i - k] if (i - k) >= 0 and not np.isnan(sig[i - k]) else 0.0
                    for k in range(1, 6)
                ]
                ctx = FilterContext(
                    timestamp=timestamps[i],
                    sig=cur_sig,
                    prev_sig_block=prev_sigs,
                    ma_gap=cur_ma_gap,
                    dxy_mom20=cur_dxy_mom,
                )
                if entry_filter(ctx):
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
                    entries_taken += 1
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
        "n_years": n_years,
        "entries_blocked": entries_blocked,
        "entries_taken": entries_taken,
        "avg_days_held": avg_days_held,
    }


def slice_bars(bars: pd.DataFrame, start: str, end: str) -> pd.DataFrame:
    mask = (bars["timestamp"] >= start) & (bars["timestamp"] <= end)
    return bars[mask].reset_index(drop=True)


def main():
    print("=" * 100)
    print("BTC ENTRY-FILTER SWEEP — swap-mitigation candidates")
    print("=" * 100)
    print(f"  Production stack: {FAST_MA}/{SLOW_MA} MA, ATR={ATR_STOP_MULT}x, "
          f"B6 enabled, main BE @+1 ATR, swap -{SWAP_PCT_PER_DAY*100:.3f}%/day")
    print()

    bars = fetch_btc()
    dxy = fetch_dxy()
    print(f"  Loaded {len(bars)} BTC bars, {len(dxy)} DXY bars")

    # Align DXY to BTC calendar via forward-fill (CFD vs futures calendar mismatch)
    dxy_indexed = dxy.set_index("timestamp")["close"]
    btc_index = pd.DatetimeIndex(bars["timestamp"])
    dxy_aligned_full = dxy_indexed.reindex(btc_index).ffill(limit=5)
    dxy_mom_full = dxy_aligned_full.pct_change(20)
    print(f"  DXY aligned, {dxy_mom_full.notna().sum()} bars with valid 20d momentum\n")

    # Define the filter test grid
    filters = [
        ("baseline (3/50 prod)", filter_baseline),
        ("C1: pre-Wed skip (Mon/Tue defer)", filter_pre_wed_skip),
        ("C2: confirm 2 days", make_confirm_n(2)),
        ("C2: confirm 3 days", make_confirm_n(3)),
        ("C2: confirm 5 days", make_confirm_n(5)),
        ("C3: carry gate 0.5%", make_carry_gate(0.5)),
        ("C3: carry gate 1.0%", make_carry_gate(1.0)),
        ("C3: carry gate 2.0%", make_carry_gate(2.0)),
        ("C3: carry gate 3.0%", make_carry_gate(3.0)),
        ("C5: DXY filter", filter_dxy),
        ("Stack: confirm_2 + carry_1", compose_and(make_confirm_n(2), make_carry_gate(1.0))),
        ("Stack: confirm_2 + DXY", compose_and(make_confirm_n(2), filter_dxy)),
        ("Stack: carry_1 + DXY", compose_and(make_carry_gate(1.0), filter_dxy)),
        ("Stack: all 3 (confirm_2 + carry_1 + DXY)",
         compose_and(make_confirm_n(2), make_carry_gate(1.0), filter_dxy)),
    ]

    # =====================================================================
    # PHASE 1: Full-period 2014-2026 sweep
    # =====================================================================
    print("=" * 100)
    print("PHASE 1 — FULL PERIOD 2014-2026")
    print("=" * 100)

    full_bars = slice_bars(bars, "2014-01-01", DATA_END)
    full_dxy = dxy_mom_full.reindex(pd.DatetimeIndex(full_bars["timestamp"]))

    baseline_r = None
    print(f"  {'Filter':<42} {'live$/yr':>10} {'delta':>10} {'Sharpe':>7} {'MaxDD':>7} {'#trd':>5} {'avgD':>5} {'blocked':>8}")
    print("  " + "-" * 100)

    results = {}
    for name, f in filters:
        r = _backtest(full_bars, full_dxy, f)
        if r is None:
            continue
        results[name] = r
        if baseline_r is None:
            baseline_r = r
        delta = r["live_income"] - baseline_r["live_income"]
        marker = " <-- baseline" if name == "baseline (3/50 prod)" else ""
        print(f"  {name:<42} {r['live_income']:>10,.0f} {delta:>+10,.0f} "
              f"{r['sharpe']:>7.3f} {r['max_dd']:>6.1%} {r['n_trades']:>5} "
              f"{r['avg_days_held']:>5.1f} {r['entries_blocked']:>8}{marker}")

    # =====================================================================
    # PHASE 2: Per-regime-window stability for any positive finding
    # =====================================================================
    print()
    print("=" * 100)
    print("PHASE 2 — PER-WINDOW STABILITY")
    print("=" * 100)

    # Identify positive candidates from Phase 1
    positives = [
        (name, r["live_income"] - baseline_r["live_income"])
        for name, r in results.items()
        if name != "baseline (3/50 prod)"
        and r["live_income"] > baseline_r["live_income"]
    ]
    if not positives:
        print("  No filter beat baseline at full-period level. Skipping per-window check.")
        print()
        print("=" * 100)
        print("VERDICT")
        print("=" * 100)
        print("  No entry-side filter improves on production. Swap drag is structural.")
        return

    positives.sort(key=lambda x: -x[1])
    top_filters = positives[:5]
    print(f"  Testing top {len(top_filters)} candidates across 4 regime windows:")
    for name, delta in top_filters:
        print(f"    {name}  (full-period: ${delta:+,.0f}/yr)")
    print()

    # Get baseline per window first
    print(f"  Baseline live$/yr by window:")
    baseline_per_window = []
    for wname, start, end in REGIME_WINDOWS:
        wbars = slice_bars(bars, start, end)
        wdxy = dxy_mom_full.reindex(pd.DatetimeIndex(wbars["timestamp"]))
        r = _backtest(wbars, wdxy, filter_baseline)
        baseline_per_window.append(r["live_income"] if r else 0.0)
        print(f"    {wname}  ${r['live_income']:>+10,.0f}/yr  (Sharpe {r['sharpe']:.3f}, DD {r['max_dd']:.1%})")
    print()

    print(f"  {'Filter':<42} " + "  ".join(f"{n:>11}" for n, _, _ in REGIME_WINDOWS) + f"  {'wins':>5}")
    print("  " + "-" * 100)
    for name, _ in top_filters:
        f = next(g for n, g in filters if n == name)
        per_window_delta = []
        for i, (wname, start, end) in enumerate(REGIME_WINDOWS):
            wbars = slice_bars(bars, start, end)
            wdxy = dxy_mom_full.reindex(pd.DatetimeIndex(wbars["timestamp"]))
            r = _backtest(wbars, wdxy, f)
            inc = r["live_income"] if r else 0.0
            per_window_delta.append(inc - baseline_per_window[i])
        wins = sum(1 for d in per_window_delta if d > 0)
        delta_strs = "  ".join(f"{d:>+11,.0f}" for d in per_window_delta)
        print(f"  {name:<42} {delta_strs}  {wins}/4")

    # =====================================================================
    # PHASE 3: Verdict
    # =====================================================================
    print()
    print("=" * 100)
    print("VERDICT")
    print("=" * 100)
    best_name, best_delta = top_filters[0]
    best_r = results[best_name]
    print(f"  Best candidate: {best_name}")
    print(f"    Full-period lift: ${best_delta:+,.0f}/yr @$100K  (${best_delta*2:+,.0f} @$200K)")
    print(f"    Sharpe: {best_r['sharpe']:.3f}  (baseline {baseline_r['sharpe']:.3f})")
    print(f"    MaxDD : {best_r['max_dd']:.2%}  (baseline {baseline_r['max_dd']:.2%})")
    print(f"    Trades: {best_r['n_trades']}  (baseline {baseline_r['n_trades']}, "
          f"blocked {best_r['entries_blocked']} entries)")
    print(f"    Avg days held: {best_r['avg_days_held']:.1f}  (baseline {baseline_r['avg_days_held']:.1f})")
    print()
    print("  Pass criteria for shipping:")
    print("    Full-period lift > +$500/yr @$100K")
    print("    Sharpe >= baseline Sharpe")
    print("    Per-window wins >= 3 of 4")
    print()

    c1 = best_delta > 500
    c2 = best_r["sharpe"] >= baseline_r["sharpe"]
    # Re-run best filter per window for the verdict check
    best_f = next(g for n, g in filters if n == best_name)
    per_window_delta = []
    for i, (wname, start, end) in enumerate(REGIME_WINDOWS):
        wbars = slice_bars(bars, start, end)
        wdxy = dxy_mom_full.reindex(pd.DatetimeIndex(wbars["timestamp"]))
        r = _backtest(wbars, wdxy, best_f)
        inc = r["live_income"] if r else 0.0
        per_window_delta.append(inc - baseline_per_window[i])
    wins = sum(1 for d in per_window_delta if d > 0)
    c3 = wins >= 3

    print(f"  Full-period lift > +$500: {'PASS' if c1 else 'FAIL'}")
    print(f"  Sharpe >= baseline:       {'PASS' if c2 else 'FAIL'}")
    print(f"  Per-window wins >= 3/4:   {'PASS' if c3 else 'FAIL'} ({wins}/4)")
    print()
    verdict = "PASS — candidate worth walk-forward" if (c1 and c2 and c3) else "FAIL — no clear improvement"
    print(f"  VERDICT: {verdict}")
    print("=" * 100)


if __name__ == "__main__":
    main()
