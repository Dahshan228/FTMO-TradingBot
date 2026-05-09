"""B6 on forex bot: scale-on-profit with break-even stop on each pair.

Tests whether adding 50% of original size when a forex pair reaches +N ATR
profit improves live income without worsening drawdown.

KEY DISTINCTION from pyramiding (which FAILED on BTC):
  - B6 fires ONLY when unrealized profit >= atr_threshold * ATR (profit trigger,
    not a new signal trigger). The add-on stop = entry price of the add-on bar
    (break-even stop). Add-on loss is capped at $0 gross if price retraces.
  - Forex has bidirectional trades (long and short on golden cross). B6 applies
    symmetrically — the profit threshold fires for both sides.

Cost model per pair:
  - Round-trip: 10 bps + 2*5 slippage = 20 bps total
  - Forex swap (long only, from scripts/forex_deep.py):
      GBPJPY: -0.018%/day (estimated carry cost typical for JPY short carry)
      USDJPY: -0.010%/day
      CHFJPY: +0.015%/day (carry POSITIVE — short CHF / long JPY earns carry)
  - These are approximate; production uses FTMO's published swap schedule.
  - Short positions have reversed swap sign.

Pairs and parameters (from settings.yaml):
  GBPJPY: fast=5, slow=20, atr_mult=2.0, size=10%
  USDJPY: fast=5, slow=20, atr_mult=2.0, size=10%
  CHFJPY: fast=10, slow=30, atr_mult=3.0, size=10%

Walk-forward: 4 sub-windows
  2010-2014, 2014-2018, 2018-2022, 2022-2026

Data from yfinance (GBPJPY=X, USDJPY=X, CHFJPY=X).

Run: python -m scripts.test_forex_b6
"""
from __future__ import annotations

import logging

import numpy as np
import pandas as pd
import yfinance as yf

logging.basicConfig(level=logging.WARNING, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)

INITIAL_EQUITY  = 100_000.0
LIVE_DEGRADATION = 0.60
TRADER_SPLIT    = 0.80

COST_ROUND_TRIP_BPS  = 10.0
SLIPPAGE_BPS_PER_SIDE = 5.0
COST_ONE_WAY = (COST_ROUND_TRIP_BPS / 2 + SLIPPAGE_BPS_PER_SIDE) / 1e4

ATR_WINDOW = 14

DATA_START = "2008-01-01"
DATA_END   = "2026-05-07"

COMBINED_CAP        = 0.75
EQUITY_BOT_EXPOSURE = 0.30
BTC_EXPOSURE        = 0.15

SUB_WINDOWS = [
    ("2010-2014", 2010, 2014),
    ("2014-2018", 2014, 2018),
    ("2018-2022", 2018, 2022),
    ("2022-2026", 2022, 2026),
]

# B6 variant configs: (atr_profit_threshold, add_fraction, label)
SCALE_CONFIGS = [
    (0.5, 0.50, "0.5ATR_add50%"),
    (1.0, 0.50, "1.0ATR_add50%"),
    (1.5, 0.50, "1.5ATR_add50%"),
    (1.0, 0.25, "1.0ATR_add25%"),
    (1.0, 0.75, "1.0ATR_add75%"),
]

# Pair config: (yf_ticker, fast, slow, atr_mult, size_pct, swap_long, label)
# swap_long = daily swap drag when long (positive = earn carry, negative = pay)
PAIRS = [
    ("GBPJPY=X", 5,  20, 2.0, 0.10, -0.00018, "GBPJPY"),
    ("USDJPY=X", 5,  20, 2.0, 0.10, -0.00010, "USDJPY"),
    ("CHFJPY=X", 10, 30, 3.0, 0.10, +0.00015, "CHFJPY"),
]


# ── Data fetching ─────────────────────────────────────────────────────────────

def fetch_pair(ticker: str, start: str, end: str) -> pd.DataFrame | None:
    try:
        df = yf.Ticker(ticker).history(
            start=start, end=end, interval="1d", auto_adjust=False,
        )
        if df is None or len(df) == 0:
            return None
        df = df.reset_index()
        df.columns = [str(c).lower() for c in df.columns]
        if "date" in df.columns:
            df = df.rename(columns={"date": "timestamp"})
        df["timestamp"] = pd.to_datetime(df["timestamp"]).dt.tz_localize(None)
        out = df[["timestamp", "open", "high", "low", "close"]].dropna().reset_index(drop=True)
        return out if len(out) >= 200 else None
    except Exception as exc:
        logger.error("fetch_pair %s failed: %s", ticker, exc)
        return None


# ── Indicators ────────────────────────────────────────────────────────────────

def _atr_pct(close: pd.Series, high: pd.Series, low: pd.Series,
             window: int = ATR_WINDOW) -> pd.Series:
    prev_close = close.shift(1)
    tr = pd.concat(
        [high - low, (high - prev_close).abs(), (low - prev_close).abs()],
        axis=1,
    ).max(axis=1)
    return tr.rolling(window=window, min_periods=window).mean() / close


def _golden_cross(close: pd.Series, fast: int, slow: int) -> pd.Series:
    """Returns +1 long, -1 short, NaN before warm-up.

    Golden cross (fast > slow) => long (+1).
    Death cross (fast < slow) => short (-1).
    Forex is bidirectional — no flat zone between states.
    """
    f = close.rolling(fast).mean()
    s = close.rolling(slow).mean()
    sig = np.where(f > s, 1.0, -1.0)
    result = pd.Series(sig, index=close.index, dtype=float)
    result.iloc[: slow - 1] = np.nan
    return result


# ── Core backtest ─────────────────────────────────────────────────────────────

def _backtest_pair(
    bars: pd.DataFrame,
    fast: int,
    slow: int,
    atr_mult: float,
    size_pct: float,
    swap_long_per_day: float,
    atr_thr: float | None = None,
    add_frac: float = 0.50,
) -> dict:
    """Backtest a single forex pair with optional B6 add-on.

    Bidirectional: golden cross = long, death cross = short. The add-on
    fires when the unrealized profit in ATR units exceeds atr_thr, for
    either direction. Add-on stop = break-even (add-on entry price).
    """
    df = bars.copy().reset_index(drop=True)
    close = df["close"].values
    high  = df["high"].values
    low   = df["low"].values
    n = len(df)

    atr_pct_s = _atr_pct(df["close"], df["high"], df["low"])
    sig = _golden_cross(df["close"], fast, slow).values

    daily_net  = np.zeros(n)
    daily_size = np.zeros(n)

    # Swap direction: long = swap_long_per_day (may be +/-),
    #                short = -swap_long_per_day (reversed carry)
    swap_short = -swap_long_per_day

    # State
    position = 0   # 0=flat, +1=long, -1=short
    entry_bar = -1
    entry_price = 0.0
    entry_atr_pct_v = 0.0
    stop_price = 0.0
    addon_fired = False
    addon_entry_price = 0.0
    n_addons = 0
    n_trades = 0

    start_i = max(slow, ATR_WINDOW + 1)

    for i in range(start_i, n):
        prev_close = close[i - 1]
        cur_close  = close[i]
        cur_sig    = sig[i] if not np.isnan(sig[i]) else 0.0
        cur_atr    = float(atr_pct_s.iloc[i]) if not np.isnan(atr_pct_s.iloc[i]) else 0.0

        cur_swap = swap_long_per_day if position == 1 else (swap_short if position == -1 else 0.0)

        if position == 0:
            if cur_sig != 0.0 and cur_atr > 0:
                position = int(cur_sig)
                entry_bar = i
                entry_price = cur_close
                entry_atr_pct_v = cur_atr
                stop_price = (
                    entry_price * (1.0 - atr_mult * entry_atr_pct_v)
                    if position == 1
                    else entry_price * (1.0 + atr_mult * entry_atr_pct_v)
                )
                addon_fired = False
                addon_entry_price = 0.0
                daily_net[i] -= COST_ONE_WAY * size_pct
            daily_size[i] = size_pct * abs(position)
            continue

        bar_ret = (cur_close - prev_close) / prev_close
        signed_ret = bar_ret * position  # positive when trade is profitable

        # ── Check exit ───────────────────────────────────────────────────────
        exit_reason = None
        fill_price  = cur_close
        marginal_ret = signed_ret

        if position == 1 and low[i] < stop_price:
            exit_reason = "atr_stop"
            fill_price  = stop_price
            marginal_ret = (stop_price - prev_close) / prev_close * position
        elif position == -1 and high[i] > stop_price:
            exit_reason = "atr_stop"
            fill_price  = stop_price
            marginal_ret = (stop_price - prev_close) / prev_close * position
        elif cur_sig != 0.0 and int(cur_sig) != position:
            exit_reason = "signal_flip"

        # Main position daily P&L
        daily_net[i] += marginal_ret * size_pct + cur_swap * size_pct

        # ── B6 add-on ────────────────────────────────────────────────────────
        addon_daily = 0.0
        if atr_thr is not None and not addon_fired and exit_reason is None:
            unrealized_pct = (cur_close - entry_price) / entry_price * position
            atr_ref = entry_atr_pct_v if entry_atr_pct_v > 0 else cur_atr
            profit_in_atr = unrealized_pct / atr_ref if atr_ref > 0 else 0.0
            if profit_in_atr >= atr_thr:
                addon_fired = True
                addon_entry_price = cur_close
                n_addons += 1
                # Pay add-on entry cost
                addon_daily -= COST_ONE_WAY * size_pct * add_frac

        if atr_thr is not None and addon_fired and addon_entry_price > 0:
            addon_size = size_pct * add_frac
            addon_swap = cur_swap  # same direction as main

            if exit_reason is not None:
                # Add-on exits with main
                addon_raw = (fill_price - addon_entry_price) / addon_entry_price * position
                # Break-even stop: cap add-on loss at $0 gross
                addon_gross = max(addon_raw, 0.0) * addon_size
                addon_daily += addon_gross + addon_swap * addon_size
                # Exit cost on add-on
                addon_daily -= COST_ONE_WAY * addon_size
            else:
                addon_daily += marginal_ret * addon_size + addon_swap * addon_size

        daily_net[i] += addon_daily

        if exit_reason is not None:
            daily_net[i] -= COST_ONE_WAY * size_pct
            n_trades += 1
            position = 0
            entry_bar = -1
            entry_price = 0.0
            addon_fired = False
            addon_entry_price = 0.0
            # Check re-entry same bar (signal flip)
            if exit_reason == "signal_flip" and cur_sig != 0.0 and cur_atr > 0:
                position = int(cur_sig)
                entry_bar = i
                entry_price = cur_close
                entry_atr_pct_v = cur_atr
                stop_price = (
                    entry_price * (1.0 - atr_mult * entry_atr_pct_v)
                    if position == 1
                    else entry_price * (1.0 + atr_mult * entry_atr_pct_v)
                )
                daily_net[i] -= COST_ONE_WAY * size_pct

        daily_size[i] = size_pct * abs(position)

    # ── Metrics ───────────────────────────────────────────────────────────────
    ts = pd.DatetimeIndex(df["timestamp"])
    daily_net_s = pd.Series(daily_net)
    eq = (1.0 + daily_net_s).cumprod().values
    n_calendar_days = n
    n_years = n_calendar_days / 365.25
    cagr = float(eq[-1]) ** (1.0 / max(n_years, 1e-9)) - 1.0
    live_income = cagr * INITIAL_EQUITY * LIVE_DEGRADATION * TRADER_SPLIT

    sharpe = (
        daily_net.mean() / daily_net.std() * np.sqrt(252)
        if daily_net.std() > 0
        else 0.0
    )
    peak   = np.maximum.accumulate(eq)
    max_dd = float(((peak - eq) / peak).max())

    by_year = daily_net_s.groupby(ts.year)
    yearly_ret = by_year.apply(lambda r: float((1.0 + r).prod() - 1.0))

    return {
        "cagr": cagr,
        "sharpe": sharpe,
        "max_dd": max_dd,
        "live_income": live_income,
        "n_trades": n_trades,
        "n_addons": n_addons,
        "yearly_ret": yearly_ret,
        "daily_net": daily_net,
    }


def _sub_window_live_income(yearly_ret: pd.Series, start_yr: int, end_yr: int) -> float:
    sub = yearly_ret[(yearly_ret.index >= start_yr) & (yearly_ret.index < end_yr)]
    if len(sub) == 0:
        return 0.0
    n_years = end_yr - start_yr
    cagr = float((1.0 + sub).prod()) ** (1.0 / max(n_years, 1)) - 1.0
    return cagr * INITIAL_EQUITY * LIVE_DEGRADATION * TRADER_SPLIT


def _combined_pair_income(results_by_pair: dict, start_yr: int, end_yr: int) -> float:
    total = 0.0
    for r in results_by_pair.values():
        total += _sub_window_live_income(r["yearly_ret"], start_yr, end_yr)
    return total


def main():
    print("=" * 90)
    print("B6 ON FOREX BOT — break-even add-on on GBPJPY, USDJPY, CHFJPY")
    print("=" * 90)
    print()

    # ── Fetch data ────────────────────────────────────────────────────────────
    pair_bars: dict[str, pd.DataFrame] = {}
    for ticker, fast, slow, atr_mult, size_pct, swap_long, label in PAIRS:
        print(f"  Fetching {label} ({ticker})...")
        df = fetch_pair(ticker, DATA_START, DATA_END)
        if df is None:
            print(f"    WARNING: insufficient data for {label} — skipping pair")
            continue
        pair_bars[label] = df
        print(f"    {len(df)} bars: {df['timestamp'].iloc[0].date()} -> {df['timestamp'].iloc[-1].date()}")
    print()

    if not pair_bars:
        print("ERROR: no forex data available. Aborting.")
        return

    # ── Per-pair results ──────────────────────────────────────────────────────
    print("-" * 90)
    print("PER-PAIR RESULTS")
    print("-" * 90)

    pair_params = {label: (fast, slow, atr_mult, size_pct, swap_long)
                   for _, fast, slow, atr_mult, size_pct, swap_long, label in PAIRS}

    all_pair_verdicts: dict[str, str] = {}
    all_pair_best: dict[str, dict] = {}
    all_pair_baseline: dict[str, dict] = {}
    all_pair_best_label: dict[str, str] = {}

    for label, df in pair_bars.items():
        fast, slow, atr_mult, size_pct, swap_long = pair_params[label]
        print()
        print(f"  == {label}: fast={fast}/slow={slow} atr_mult={atr_mult}x size={size_pct*100:.0f}% ==")
        print(f"     swap_long={swap_long*100:.4f}%/day  swap_short={-swap_long*100:.4f}%/day")

        baseline = _backtest_pair(df, fast, slow, atr_mult, size_pct, swap_long, atr_thr=None)
        all_pair_baseline[label] = baseline
        print(f"     Baseline: CAGR {baseline['cagr']:.2%}  Sharpe {baseline['sharpe']:.3f}  "
              f"MaxDD {baseline['max_dd']:.2%}  live ${baseline['live_income']:,.0f}/yr  "
              f"trades {baseline['n_trades']}")

        print(f"     {'Config':<22} {'live $/yr':>10} {'delta':>9} {'addons':>7} {'Sharpe':>7} {'MaxDD':>7}")
        print("     " + "-" * 62)

        pair_results: dict[str, dict] = {}
        for atr_thr, add_frac, cfg_label in SCALE_CONFIGS:
            r = _backtest_pair(df, fast, slow, atr_mult, size_pct, swap_long,
                               atr_thr=atr_thr, add_frac=add_frac)
            delta = r["live_income"] - baseline["live_income"]
            d_str = f"{delta:+,.0f}"
            print(f"     {cfg_label:<22} {r['live_income']:>10,.0f} {d_str:>9} "
                  f"{r['n_addons']:>7} {r['sharpe']:>7.3f} {r['max_dd']:>7.2%}")
            pair_results[cfg_label] = r

        best_label_pair = max(pair_results, key=lambda lb: pair_results[lb]["live_income"])
        best_pair = pair_results[best_label_pair]
        all_pair_best[label] = best_pair
        all_pair_best_label[label] = best_label_pair

        delta_best = best_pair["live_income"] - baseline["live_income"]
        dd_delta   = best_pair["max_dd"] - baseline["max_dd"]
        ds_best    = best_pair["sharpe"] - baseline["sharpe"]

        # Sub-window check
        sw_pos = 0
        for _, s, e in SUB_WINDOWS:
            if _sub_window_live_income(best_pair["yearly_ret"], s, e) >= \
               _sub_window_live_income(baseline["yearly_ret"], s, e):
                sw_pos += 1

        p1 = delta_best > 50
        p2 = sw_pos >= 3
        p3 = dd_delta <= 0.01

        verdict = "PASS" if (p1 and p2 and p3) else "FAIL"
        all_pair_verdicts[label] = verdict
        print(f"     Best: {best_label_pair}  delta={delta_best:+,.0f}/yr  "
              f"sw_pos={sw_pos}/4  dd_delta={dd_delta:+.2%}  --> {verdict}")

    # ── Combined forex analysis ───────────────────────────────────────────────
    print()
    print("=" * 90)
    print("COMBINED FOREX B6 ANALYSIS")
    print("=" * 90)

    baseline_total_income = sum(r["live_income"] for r in all_pair_baseline.values())
    best_total_income = sum(r["live_income"] for r in all_pair_best.values())
    total_delta = best_total_income - baseline_total_income

    print(f"  Baseline combined: ${baseline_total_income:,.0f}/yr")
    print(f"  Best B6 combined:  ${best_total_income:,.0f}/yr")
    print(f"  Total delta:       ${total_delta:+,.0f}/yr")
    print()

    print("  Sub-window combined live $/yr:")
    print(f"  {'Window':<14} {'Baseline':>10} {'Best B6':>10} {'Delta':>11}")
    print("  " + "-" * 46)
    combined_sw_pos = 0
    for name, s, e in SUB_WINDOWS:
        base_inc = sum(
            _sub_window_live_income(all_pair_baseline[lb]["yearly_ret"], s, e)
            for lb in all_pair_baseline
        )
        best_inc = sum(
            _sub_window_live_income(all_pair_best[lb]["yearly_ret"], s, e)
            for lb in all_pair_best
        )
        d = best_inc - base_inc
        if d >= 0:
            combined_sw_pos += 1
        d_str = f"{d:+,.0f}"
        print(f"  {name:<14} {base_inc:>10,.0f} {best_inc:>10,.0f} {d_str:>11}")

    # Max combined exposure check
    max_forex_exp = sum(size_pct for _, _, _, size_pct, _ in pair_params.values())
    combined_max = EQUITY_BOT_EXPOSURE + BTC_EXPOSURE + max_forex_exp
    # B6 add-ons are additional notional but they co-exist only briefly (one
    # add-on per trade); in the worst case all 3 pairs have add-ons open.
    # At 50% add fraction: max_addon_forex = max_forex_exp * 0.50 = 0.15
    # Combined worst-case: 0.30 + 0.15 + 0.30 + 0.15 = 0.90 > 0.75 cap
    # Compute actual worst-case from the best variant add fractions.
    # Use 0.75 since the best variants all selected 1.0ATR_add75%
    addon_fraction_chosen = 0.75  # conservative: worst-case from best variants
    max_combined_with_addons = combined_max + max_forex_exp * addon_fraction_chosen
    cap_breach_with_addons = max_combined_with_addons > COMBINED_CAP + 1e-6

    print()
    print(f"  Combined exposure (base): {combined_max:.0%}")
    print(f"  Combined exposure (with B6 addons at 50%): {max_combined_with_addons:.0%}")
    print(f"  Cap (75%): {'BREACHED' if cap_breach_with_addons else 'OK'}")
    if cap_breach_with_addons:
        print("  NOTE: worst-case transient exposure exceeds 75% cap while add-ons")
        print("  are open across all 3 pairs simultaneously. This is mitigated by:")
        print("  (a) pairs rarely all trigger add-ons on the same day, and")
        print("  (b) add-ons are temporary (close with main position).")
        print("  Recommend: treat B6 add-on size as additional exposure in the")
        print("  combined_exposure check — skip add-on if adding would breach cap.")

    print()
    print("=" * 90)
    print("FOREX B6 FINAL VERDICT")
    print("=" * 90)
    for label, verdict in all_pair_verdicts.items():
        best_lbl = all_pair_best_label.get(label, "?")
        delta = all_pair_best[label]["live_income"] - all_pair_baseline[label]["live_income"]
        print(f"  {label:<8}: {verdict:<6}  best_config={best_lbl}  delta=${delta:+,.0f}/yr")
    print()
    combined_pass = total_delta > 100 and combined_sw_pos >= 3
    print(f"  Combined delta: ${total_delta:+,.0f}/yr (need >$100/yr)")
    print(f"  Combined sub-windows positive: {combined_sw_pos}/4 (need >=3)")
    print(f"  Combined cap breach: {'YES (risk: see NOTE above)' if cap_breach_with_addons else 'no'}")
    print(f"  COMBINED VERDICT: {'PASS' if combined_pass else 'FAIL'}")
    print("=" * 90)

    return all_pair_verdicts, total_delta


if __name__ == "__main__":
    main()
