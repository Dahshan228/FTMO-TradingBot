"""Red-team audit: how much does the trend backtest's perfect-stop-fill flatter
results, and how big is the uncounted equity swap?

(1) GAP-THROUGH-STOP: `backtest_btc_trend` fills every stop at exactly
    `stop_price` even when the bar opened below it (it never loads `open`).
    Reality: a gap-down fills at ~the open, worse than the stop. We re-run BTC
    + each forex pair with a gap-aware fill = min(stop, open) and report the
    income hit.

(2) EQUITY SWAP: the walk-forward fold_metrics that feed combined_backtest do
    NOT pass swap_pct_per_day, so the ~0.0098%/day US500 long swap is uncounted.
    We bound its annual drag from the in-market fraction.

Run: python -m scripts.audit_gap_fills
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import yfinance as yf

from src.config import load_config
from src.risk.swap_rates import BTC_SWAP_PCT_PER_DAY, EQUITY_SWAP_PCT_PER_DAY

ATR_WINDOW = 14
INITIAL = 200_000.0
DEGRADE = 0.60
SPLIT = 0.80
BTC_COST = (10.0 / 2 + 5.0) / 1e4
FX_COST = (2.0 / 2 + 0.5) / 1e4


def _yf(sym):
    b = sym.replace(".sim", "")
    return "BTC-USD" if b.upper() == "BTCUSD" else f"{b}=X"


def _fetch(sym):
    df = yf.Ticker(sym).history(start="2014-01-01", end="2026-05-11",
                               interval="1d", auto_adjust=False).reset_index()
    df.columns = [str(c).lower() for c in df.columns]
    df = df.rename(columns={"date": "timestamp"})
    df["timestamp"] = pd.to_datetime(df["timestamp"]).dt.tz_localize(None)
    return df[["timestamp", "open", "high", "low", "close"]].dropna().reset_index(drop=True)


def _atr_pct(c, h, l, w=ATR_WINDOW):
    pc = c.shift(1)
    tr = pd.concat([h - l, (h - pc).abs(), (l - pc).abs()], axis=1).max(axis=1)
    return (tr.rolling(w, min_periods=w).mean() / c).values


def _golden(c, f, s):
    sig = (c.rolling(f).mean() > c.rolling(s).mean()).astype(float)
    sig.iloc[: s - 1] = np.nan
    return sig.values


def _run(bars, fast, slow, atr_mult, size, swap, cost, gap_fill: bool):
    o = bars["open"].values
    c = bars["close"].values
    lo = bars["low"].values
    atr = _atr_pct(bars["close"], bars["high"], bars["low"])
    sig = _golden(bars["close"], fast, slow)
    eq = [1.0]
    pos = 0
    entry = entry_idx = 0.0
    frac_in = 0
    for i in range(slow, len(c)):
        ns = sig[i] if not np.isnan(sig[i]) else 0
        prev = c[i - 1]
        if pos == 0:
            eq.append(eq[-1])
            if ns == 1:
                pos, entry, entry_idx = 1, c[i], i
                eq[-1] *= (1 - cost * size)
        else:
            frac_in += 1
            stop = entry * (1 - atr_mult * atr[int(entry_idx)])
            sw = swap * size
            if lo[i] < stop:
                fill = min(stop, o[i]) if gap_fill else stop  # gap-aware vs perfect
                eq.append(eq[-1] * (1 + (fill - prev) / prev * size - cost * size - sw))
                pos = 0
            elif ns == 0:
                eq.append(eq[-1] * (1 + (c[i] - prev) / prev * size - cost * size - sw))
                pos = 0
            else:
                eq.append(eq[-1] * (1 + (c[i] - prev) / prev * size - sw))
    a = np.array(eq)
    yrs = len(a) / 365.25
    cagr = a[-1] ** (1 / yrs) - 1
    return cagr * INITIAL * DEGRADE * SPLIT, frac_in / len(c)


def main():
    cfg = load_config()
    print("=" * 78)
    print("RED-TEAM: gap-through-stop fill optimism  (live $/yr @ $200K)")
    print("=" * 78)
    print(f"  {'Instr':<9} {'perfect-stop':>13} {'gap-aware':>11} {'hit':>9} {'%in-mkt':>8}")
    print("  " + "-" * 60)
    insts = [("BTCUSD", cfg["broker"]["btc"], BTC_SWAP_PCT_PER_DAY, BTC_COST)]
    for p in cfg["broker"]["forex"]["pairs"]:
        insts.append((p["symbol"], p, -5e-5, FX_COST))  # forex carry income
    tot_perf = tot_gap = 0.0
    for name, p, swap, cost in insts:
        bars = _fetch(_yf(p["symbol"] if "symbol" in p else name))
        perf, fin = _run(bars, int(p["fast_ma_window"]), int(p["slow_ma_window"]),
                         float(p["atr_stop_mult"]), float(p["position_size_pct"]),
                         swap, cost, gap_fill=False)
        gap, _ = _run(bars, int(p["fast_ma_window"]), int(p["slow_ma_window"]),
                      float(p["atr_stop_mult"]), float(p["position_size_pct"]),
                      swap, cost, gap_fill=True)
        tot_perf += perf
        tot_gap += gap
        print(f"  {name.replace('.sim',''):<9} {perf:>13,.0f} {gap:>11,.0f} "
              f"{gap-perf:>+9,.0f} {fin*100:>7.1f}%")
    print("  " + "-" * 60)
    print(f"  {'TOTAL':<9} {tot_perf:>13,.0f} {tot_gap:>11,.0f} {tot_gap-tot_perf:>+9,.0f}")

    # (2) Equity swap bound
    print()
    print("RED-TEAM: uncounted equity (US500) swap in fold_metrics")
    for fin in (0.35, 0.50, 0.65):
        drag_gross = EQUITY_SWAP_PCT_PER_DAY * 0.30 * 365.25 * fin  # 30% max size
        print(f"  if equity in-market {fin*100:.0f}% of days: "
              f"~{drag_gross*100:.2f}%/yr gross  "
              f"= -${drag_gross*INITIAL:,.0f} gross  "
              f"(-${drag_gross*INITIAL*DEGRADE*SPLIT:,.0f} live take-home)")


if __name__ == "__main__":
    main()
