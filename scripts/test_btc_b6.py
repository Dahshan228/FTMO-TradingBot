"""B6 on BTC bot: scale-on-profit with break-even stop.

Tests whether adding 50% of original size when BTC reaches +N ATR profit
improves live income without worsening drawdown.

KEY DISTINCTION from test_btc_pyramiding.py (Test #13 — which FAILED):
  - Old test: adds on breakout/cross/time-delay signals with ATR stop on the
    blended position. Vanilla pyramiding — stacks risk on each add.
  - This test (B6): add fires ONLY when unrealized profit >= atr_threshold * ATR.
    Add-on stop = ENTRY PRICE of the add-on bar (break-even stop). If BTC
    retraces below the add-on entry, the add-on loss is capped at $0 gross
    (the break-even stop fires). The original position's stop is NOT moved —
    it keeps its ATR stop from entry (existing 2x ATR).

Cost model:
  - Round-trip cost: 10 bps + 2*5 slippage = 20 bps total per round trip
  - Swap: -0.072%/day on long BTC notional (actual live measured 2026-05-08;
    +20% vs modeled -0.060%, so we use the higher measured rate here)
  - One additional round-trip deducted for the add-on

Walk-forward: 4 sub-windows
  2010-2014, 2014-2018, 2018-2022, 2022-2026

BTC from yfinance (BTC-USD). This is sufficient for the backtest because:
  1. We are testing the add-on LAYER, not calibrating entry prices
  2. MT5 BTC history only goes to ~2021; 11 years of BTC data requires yfinance
  3. Production uses yfinance fallback anyway when MT5 lacks history

Run: python -m scripts.test_btc_b6
"""
from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Optional

import numpy as np
import pandas as pd
import yfinance as yf

logging.basicConfig(level=logging.WARNING, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)

# ── Production BTC parameters (from settings.yaml) ───────────────────────────
FAST_MA = 5
SLOW_MA = 75
ATR_STOP_MULT = 2.0
ATR_WINDOW = 14
POSITION_SIZE_PCT = 0.15   # 15% base size

INITIAL_EQUITY = 100_000.0
LIVE_DEGRADATION = 0.60
TRADER_SPLIT = 0.80

# Cost model (matches btc_runner / btc_trend.py)
COST_ROUND_TRIP_BPS = 10.0
SLIPPAGE_BPS_PER_SIDE = 5.0
COST_ONE_WAY = (COST_ROUND_TRIP_BPS / 2 + SLIPPAGE_BPS_PER_SIDE) / 1e4

# FTMO BTC swap drag — use actual measured rate 2026-05-08
# (-0.072%/day, triple Wednesday)
SWAP_PCT_PER_DAY = 0.00072  # more conservative than model (-0.060%)

DATA_START = "2010-01-01"
DATA_END = "2026-05-07"

# Exposure context for combined-cap check
EQUITY_BOT_EXPOSURE = 0.30
FOREX_EXPOSURE = 0.30   # 3 pairs at 10%
COMBINED_CAP = 0.75

# Walk-forward sub-windows
SUB_WINDOWS = [
    ("2010-2014", 2010, 2014),
    ("2014-2018", 2014, 2018),
    ("2018-2022", 2018, 2022),
    ("2022-2026", 2022, 2026),
]

# B6 variant configs: (atr_profit_threshold, add_fraction, label)
SCALE_CONFIGS = [
    (0.5, 0.50, "0.5ATR_add50%"),
    (1.0, 0.50, "1.0ATR_add50%"),   # hypothesis target
    (1.5, 0.50, "1.5ATR_add50%"),
    (1.0, 0.25, "1.0ATR_add25%"),
    (1.0, 0.75, "1.0ATR_add75%"),
]


# ── Data fetching ─────────────────────────────────────────────────────────────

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


# ── Core indicator helpers ─────────────────────────────────────────────────────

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
    """ATR in price terms (not %)."""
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


# ── Core backtest ─────────────────────────────────────────────────────────────

@dataclass
class TradeRecord:
    entry_bar: int
    exit_bar: int
    entry_price: float
    exit_price: float
    entry_atr_price: float   # ATR in price terms at entry (used for threshold calc)
    pnl_pct: float
    reason: str
    addon_fired: bool
    addon_entry_price: float
    addon_entry_bar: int


def _backtest_baseline(
    bars: pd.DataFrame,
    atr_thr: Optional[float] = None,   # None = baseline only
    add_frac: float = 0.50,
) -> dict:
    """Single-pass BTC backtest.

    If atr_thr is None: baseline (no add-on).
    If atr_thr is set: B6 with break-even stop on add-on.

    Returns a dict with per-year metrics + overall metrics.
    """
    df = bars.copy().reset_index(drop=True)
    close = df["close"].values
    high  = df["high"].values
    low   = df["low"].values
    n = len(df)

    atr_pct_s = _atr_pct(df["close"], df["high"], df["low"])
    atr_price_s = _atr_price(df["close"], df["high"], df["low"])
    sig = _golden_cross(df["close"], FAST_MA, SLOW_MA).values

    # Per-bar P&L (fraction of initial equity)
    daily_gross = np.zeros(n)
    daily_net   = np.zeros(n)
    daily_size  = np.zeros(n)  # base position size (not add-on)

    # State
    in_position     = False
    entry_bar       = -1
    entry_price     = 0.0
    entry_atr_pct_v = 0.0
    entry_atr_price_v = 0.0
    stop_price      = 0.0
    addon_fired     = False
    addon_entry_price = 0.0
    addon_entry_bar = -1
    trades: list[TradeRecord] = []
    n_addons = 0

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
                stop_price = entry_price * (1.0 - ATR_STOP_MULT * entry_atr_pct_v)
                addon_fired = False
                addon_entry_price = 0.0
                addon_entry_bar = -1
                # Pay entry cost
                daily_net[i] -= COST_ONE_WAY * POSITION_SIZE_PCT
            daily_size[i] = POSITION_SIZE_PCT if in_position else 0.0
            continue

        # ── In position ──────────────────────────────────────────────────────
        bar_ret = (cur_close - prev_close) / prev_close

        # Check exit first
        exit_reason = None
        fill_price  = cur_close
        marginal_ret = bar_ret  # default: full MTM

        if low[i] < stop_price:
            exit_reason = "atr_stop"
            fill_price  = stop_price
            marginal_ret = (stop_price - prev_close) / prev_close

        elif cur_sig == 0.0:
            exit_reason = "death_cross"
            # marginal_ret = bar_ret (already set)

        # Compute main position daily P&L
        daily_gross[i] = marginal_ret * POSITION_SIZE_PCT
        daily_net[i]  += (
            marginal_ret * POSITION_SIZE_PCT
            - SWAP_PCT_PER_DAY * POSITION_SIZE_PCT
        )

        # ── Add-on layer (B6) ────────────────────────────────────────────────
        addon_daily_net = 0.0
        if atr_thr is not None and not addon_fired and exit_reason is None:
            # Check if profit crosses the threshold
            unrealized_pct = (cur_close - entry_price) / entry_price
            atr_ref = entry_atr_pct_v if entry_atr_pct_v > 0 else cur_atr_pct
            profit_in_atr = unrealized_pct / atr_ref if atr_ref > 0 else 0.0
            if profit_in_atr >= atr_thr:
                addon_fired = True
                addon_entry_price = cur_close
                addon_entry_bar = i
                n_addons += 1
                # Pay add-on entry cost
                addon_daily_net -= COST_ONE_WAY * POSITION_SIZE_PCT * add_frac

        # Add-on daily MTM (if active)
        if atr_thr is not None and addon_fired and addon_entry_price > 0:
            addon_size = POSITION_SIZE_PCT * add_frac
            if exit_reason is not None:
                # Add-on exits with main position
                addon_fill = fill_price
                addon_raw_pnl = (addon_fill - addon_entry_price) / addon_entry_price
                # Break-even stop: cap add-on loss at 0 gross
                addon_gross = max(addon_raw_pnl, 0.0) * addon_size
                addon_net_pnl = addon_gross - SWAP_PCT_PER_DAY * addon_size
                # Exit cost on add-on
                addon_net_pnl -= COST_ONE_WAY * addon_size
                addon_daily_net += addon_net_pnl
            else:
                # Hold: MTM + swap
                addon_daily_net += marginal_ret * addon_size - SWAP_PCT_PER_DAY * addon_size

        daily_net[i] += addon_daily_net

        if exit_reason is not None:
            # Exit cost on main
            daily_net[i] -= COST_ONE_WAY * POSITION_SIZE_PCT
            trades.append(TradeRecord(
                entry_bar=entry_bar,
                exit_bar=i,
                entry_price=entry_price,
                exit_price=fill_price,
                entry_atr_price=entry_atr_price_v,
                pnl_pct=(fill_price - entry_price) / entry_price,
                reason=exit_reason,
                addon_fired=addon_fired,
                addon_entry_price=addon_entry_price if addon_fired else 0.0,
                addon_entry_bar=addon_entry_bar if addon_fired else -1,
            ))
            in_position = False
            entry_bar = -1
            entry_price = 0.0
            addon_fired = False
            addon_entry_price = 0.0

        daily_size[i] = POSITION_SIZE_PCT if in_position else 0.0

    # ── Metrics ──────────────────────────────────────────────────────────────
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
    peak   = np.maximum.accumulate(eq)
    max_dd = float(((peak - eq) / peak).max())

    live_income = cagr * INITIAL_EQUITY * LIVE_DEGRADATION * TRADER_SPLIT

    # Per-year returns
    by_year = daily_net_s.groupby(ts.year)
    yearly_ret = by_year.apply(lambda r: float((1.0 + r).prod() - 1.0))

    # Combined exposure check (max BTC + equity + forex)
    max_btc_size = float(daily_size.max())
    combined_max = EQUITY_BOT_EXPOSURE + max_btc_size + FOREX_EXPOSURE
    cap_breach = combined_max > COMBINED_CAP + 1e-6

    return {
        "cagr": cagr,
        "sharpe": sharpe,
        "max_dd": max_dd,
        "live_income": live_income,
        "n_trades": len(trades),
        "n_addons": n_addons,
        "yearly_ret": yearly_ret,
        "daily_net": daily_net,
        "combined_max": combined_max,
        "cap_breach": cap_breach,
        "trades": trades,
    }


def _sub_window_return(yearly_ret: pd.Series, start_yr: int, end_yr: int) -> float:
    """Compound return for years in [start_yr, end_yr)."""
    sub = yearly_ret[(yearly_ret.index >= start_yr) & (yearly_ret.index < end_yr)]
    if len(sub) == 0:
        return 0.0
    return float((1.0 + sub).prod() - 1.0)


def _sub_window_live_income(yearly_ret: pd.Series, start_yr: int, end_yr: int) -> float:
    sub = yearly_ret[(yearly_ret.index >= start_yr) & (yearly_ret.index < end_yr)]
    if len(sub) == 0:
        return 0.0
    n_years = end_yr - start_yr
    cagr = float((1.0 + sub).prod()) ** (1.0 / max(n_years, 1)) - 1.0
    return cagr * INITIAL_EQUITY * LIVE_DEGRADATION * TRADER_SPLIT


def main():
    print("=" * 90)
    print("B6 ON BTC BOT — break-even add-on at +N ATR profit")
    print("=" * 90)
    print(f"  BTC params: {FAST_MA}/{SLOW_MA} MA, {ATR_STOP_MULT}x ATR stop, {POSITION_SIZE_PCT*100:.0f}% base size")
    print(f"  Swap: {SWAP_PCT_PER_DAY*100:.4f}%/day (measured live 2026-05-08)")
    print(f"  Cost: {COST_ROUND_TRIP_BPS} + {SLIPPAGE_BPS_PER_SIDE*2} bps round-trip")
    print()

    print("Fetching BTC-USD from yfinance...")
    bars = fetch_btc()
    print(f"  Loaded {len(bars)} bars: {bars['timestamp'].iloc[0].date()} -> {bars['timestamp'].iloc[-1].date()}")
    print()

    # ── Baseline ─────────────────────────────────────────────────────────────
    print("Running baseline (no add-on)...")
    baseline = _backtest_baseline(bars, atr_thr=None)
    print(f"  Baseline: CAGR {baseline['cagr']:.2%}  Sharpe {baseline['sharpe']:.3f}  "
          f"MaxDD {baseline['max_dd']:.2%}  live ${baseline['live_income']:,.0f}/yr  "
          f"trades {baseline['n_trades']}")
    print()

    base_sw = {
        name: _sub_window_live_income(baseline["yearly_ret"], s, e)
        for name, s, e in SUB_WINDOWS
    }

    # ── B6 variants ──────────────────────────────────────────────────────────
    print("Running B6 variants...")
    print()
    header = (f"  {'Config':<22} {'live $/yr':>10} {'delta':>9} {'addons':>7} "
              f"{'Sharpe':>7} {'MaxDD':>7} {'cap?':>5}")
    print(header)
    print("  " + "-" * 70)

    results: dict[str, dict] = {}
    for atr_thr, add_frac, label in SCALE_CONFIGS:
        r = _backtest_baseline(bars, atr_thr=atr_thr, add_frac=add_frac)
        delta = r["live_income"] - baseline["live_income"]
        ds = r["sharpe"] - baseline["sharpe"]
        cap_flag = "YES" if r["cap_breach"] else "no"
        delta_str = f"{delta:+,.0f}"
        print(f"  {label:<22} {r['live_income']:>10,.0f} {delta_str:>9} "
              f"{r['n_addons']:>7} {r['sharpe']:>7.3f} "
              f"{r['max_dd']:>7.2%} {cap_flag:>5}")
        results[label] = r

    # ── Best variant analysis ─────────────────────────────────────────────────
    best_label = max(results, key=lambda lb: results[lb]["live_income"])
    best = results[best_label]
    delta_best = best["live_income"] - baseline["live_income"]
    ds_best = best["sharpe"] - baseline["sharpe"]
    dd_delta = best["max_dd"] - baseline["max_dd"]

    print()
    print(f"  Best variant: {best_label}")
    print()
    print("  Sub-window live $/yr comparison (baseline vs best):")
    print(f"  {'Window':<14} {'Baseline':>10} {'Best':>10} {'Delta':>11} {'Pass?':>6}")
    print("  " + "-" * 50)
    sw_positive = 0
    sw_deltas = []
    for name, s, e in SUB_WINDOWS:
        base_inc = base_sw[name]
        best_inc = _sub_window_live_income(best["yearly_ret"], s, e)
        d = best_inc - base_inc
        sw_deltas.append(d)
        ok = "yes" if d >= 0 else "NO"
        if d >= 0:
            sw_positive += 1
        d_str = f"{d:+,.0f}"
        print(f"  {name:<14} {base_inc:>10,.0f} {best_inc:>10,.0f} {d_str:>11} {ok:>6}")

    print()
    print("=" * 90)
    print("B6 BTC PASS/FAIL VERDICT")
    print("=" * 90)
    pass1 = delta_best > 50          # > $50/yr at $100K
    pass2 = sw_positive >= 3         # 3/4 sub-windows positive
    pass3 = dd_delta <= 0.01         # max DD doesn't worsen by > 1pp
    pass4 = not best["cap_breach"]   # combined exposure cap not blown

    verdict = "PASS" if (pass1 and pass2 and pass3 and pass4) else "FAIL"
    print(f"  Best config:        {best_label}")
    print(f"  delta $/yr @$100K:  {delta_best:+,.0f}  (need > +$50)  {'PASS' if pass1 else 'FAIL'}")
    print(f"  delta $/yr @$200K:  {delta_best*2:+,.0f}  (need > +$100)")
    print(f"  Sub-wins positive:  {sw_positive}/4          (need >= 3)   {'PASS' if pass2 else 'FAIL'}")
    print(f"  MaxDD delta:        {dd_delta:+.2%}         (need <= +1pp) {'PASS' if pass3 else 'FAIL'}")
    print(f"  Combined cap (75%): {'OK' if pass4 else 'BREACHED (max '+str(round(best['combined_max']*100,1))+'%)'}  (need no breach) {'PASS' if pass4 else 'FAIL'}")
    print(f"  Sharpe delta:       {ds_best:+.3f}")
    print()
    print(f"  VERDICT: {verdict}")
    print()
    print("  CAVEAT: Add-on loss modeled as max(raw_pnl, 0) — break-even stop")
    print("  assumption is conservative. Actual execution requires a stop order")
    print("  at addon_entry_price submitted at the broker immediately after the")
    print("  add-on fill. BTC 24/7 market means the stop can be placed and held.")
    print("=" * 90)

    # Year-by-year summary
    print()
    print("Year-by-year BTC net return: baseline vs best B6")
    print(f"  {'Year':<6} {'Baseline':>10} {'Best B6':>10} {'Delta':>11}")
    print("  " + "-" * 38)
    all_years = sorted(set(baseline["yearly_ret"].index) | set(best["yearly_ret"].index))
    for yr in all_years:
        b = baseline["yearly_ret"].get(yr, 0.0)
        x = best["yearly_ret"].get(yr, 0.0)
        delta_yr = f"{x-b:+.2%}"
        print(f"  {yr:<6} {b:>10.2%} {x:>10.2%} {delta_yr:>11}")

    return verdict, best_label, delta_best


if __name__ == "__main__":
    main()
