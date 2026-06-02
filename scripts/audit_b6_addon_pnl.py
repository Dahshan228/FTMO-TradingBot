"""Audit: is the B6 scale-on-profit add-on edge real, or a backtest artifact?

The 2026-05-11 research scripts (`test_btc_b6_plus_main_be.py`,
`test_forex_b6_per_pair.py`) model the add-on with TWO bugs that both flatter it:

  1. They floor the add-on's realized exit P&L at zero (`max(raw, 0.0)`), so the
     add-on can never book a loss. But the add-on enters at the +1 ATR trigger
     price and its stop sits ~1 ATR lower (at the MAIN's entry), so a retrace is
     a real ~1-ATR loss. The live CHFJPY add-on (2026-06-01) closed at -$77.57.
  2. The add-on never closes at its OWN stop independently -- it only closes
     when the MAIN exits -- and on that bar books the full entry->exit return on
     top of the daily MTM already accrued (double-count on winners).

The production RUNNERS are correct (real broker stop at the main entry, real
losses). Only the backtests that justified B6 are wrong. This recomputes the
add-on contribution with correct accounting and compares, per instrument:

  A) baseline       -- no add-on
  B) add-on CORRECT -- own stop at main entry, real losses, pure daily MTM
  C) add-on BUGGY   -- reproduce the floored / cascade-only accounting

at CURRENT production params (settings.yaml + swap_rates), to decide whether B6
should stay enabled. BTC swap is a cost (+); forex JPY carry is income (-).

Run: python -m scripts.audit_b6_addon_pnl
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import yfinance as yf

from src.config import load_config
from src.risk.swap_rates import (
    BTC_SWAP_PCT_PER_DAY,
    FOREX_JPY_CARRY_PCT_PER_DAY_ESTIMATE,
)

ATR_WINDOW = 14
INITIAL_EQUITY = 200_000.0
LIVE_DEGRADATION = 0.60
TRADER_SPLIT = 0.80
B6_TRIGGER_ATR = 1.0
DATA_START = "2014-01-01"
DATA_END = "2026-05-11"

# Friction per instrument family (bps), matching combined_backtest.py.
BTC_COST = {"rt_bps": 10.0, "slip_bps": 5.0}
FX_COST = {"rt_bps": 2.0, "slip_bps": 0.5}


def _cost_one_way(c):
    return (c["rt_bps"] / 2 + c["slip_bps"]) / 1e4


def _yf(sym: str) -> str:
    base = sym.replace(".sim", "")
    if base.upper() == "BTCUSD":
        return "BTC-USD"
    return f"{base}=X"


def _instruments():
    c = load_config()
    btc = c["broker"]["btc"]
    btc_sop = btc.get("scale_on_profit", {}) or {}
    out = [{
        "name": btc["symbol"].replace(".sim", ""),
        "yf": _yf(btc["symbol"]),
        "fast": int(btc["fast_ma_window"]), "slow": int(btc["slow_ma_window"]),
        "atr_mult": float(btc["atr_stop_mult"]), "size": float(btc["position_size_pct"]),
        "addon_frac": float(btc_sop.get("addon_fraction", 0.5)),
        "swap": float(BTC_SWAP_PCT_PER_DAY),  # cost (+)
        "cost": _cost_one_way(BTC_COST),
    }]
    fx = c["broker"]["forex"]
    fx_frac = float((fx.get("scale_on_profit", {}) or {}).get("addon_fraction", 0.75))
    for p in fx["pairs"]:
        out.append({
            "name": p["symbol"].replace(".sim", ""),
            "yf": _yf(p["symbol"]),
            "fast": int(p["fast_ma_window"]), "slow": int(p["slow_ma_window"]),
            "atr_mult": float(p["atr_stop_mult"]), "size": float(p["position_size_pct"]),
            "addon_frac": fx_frac,
            "swap": -float(FOREX_JPY_CARRY_PCT_PER_DAY_ESTIMATE),  # carry income (-)
            "cost": _cost_one_way(FX_COST),
        })
    return out


def _fetch(symbol: str) -> pd.DataFrame:
    df = yf.Ticker(symbol).history(
        start=DATA_START, end=DATA_END, interval="1d", auto_adjust=False,
    )
    df = df.reset_index()
    df.columns = [str(c).lower() for c in df.columns]
    if "date" in df.columns:
        df = df.rename(columns={"date": "timestamp"})
    df["timestamp"] = pd.to_datetime(df["timestamp"]).dt.tz_localize(None)
    return df[["timestamp", "open", "high", "low", "close"]].dropna().reset_index(drop=True)


def _atr_pct(close, high, low, w=ATR_WINDOW):
    pc = close.shift(1)
    tr = pd.concat([high - low, (high - pc).abs(), (low - pc).abs()], axis=1).max(axis=1)
    return tr.rolling(w, min_periods=w).mean() / close


def _atr_price(close, high, low, w=ATR_WINDOW):
    pc = close.shift(1)
    tr = pd.concat([high - low, (high - pc).abs(), (low - pc).abs()], axis=1).max(axis=1)
    return tr.rolling(w, min_periods=w).mean()


def _golden(close, fast, slow):
    sig = (close.rolling(fast).mean() > close.rolling(slow).mean()).astype(float)
    sig.iloc[: slow - 1] = np.nan
    return sig


def _backtest(bars, p, addon_mode: str) -> dict:
    """addon_mode: 'off' | 'correct' | 'buggy'."""
    df = bars.reset_index(drop=True)
    close = df["close"].values
    low = df["low"].values
    n = len(df)
    atr_pct = _atr_pct(df["close"], df["high"], df["low"])
    atr_price = _atr_price(df["close"], df["high"], df["low"])
    sig = _golden(df["close"], p["fast"], p["slow"]).values
    size, addon_size, swap, cost = (
        p["size"], p["size"] * p["addon_frac"], p["swap"], p["cost"])

    daily = np.zeros(n)
    in_pos = False
    entry = entry_atr_price = main_stop = addon_entry = 0.0
    addon_fired = addon_done = False
    n_addon = n_loss = 0

    start = max(p["slow"], ATR_WINDOW + 1)
    for i in range(start, n):
        if not in_pos:
            if sig[i] == 1.0 and atr_pct.iloc[i] > 0:
                in_pos = True
                entry = close[i]
                entry_atr_price = float(atr_price.iloc[i])
                main_stop = entry * (1.0 - p["atr_mult"] * float(atr_pct.iloc[i]))
                addon_fired = addon_done = False
                daily[i] -= cost * size
            continue

        prev = close[i - 1]
        main_exit, main_fill, main_marg = False, close[i], (close[i] - prev) / prev
        if low[i] < main_stop:
            main_exit, main_fill, main_marg = True, main_stop, (main_stop - prev) / prev
        elif sig[i] == 0.0:
            main_exit = True
        daily[i] += main_marg * size - swap * size

        if addon_mode != "off" and addon_fired:
            if addon_mode == "correct":
                a_exit, a_marg = False, (close[i] - prev) / prev
                if low[i] < entry:               # add-on's own stop (= main entry)
                    a_exit, a_marg = True, (entry - prev) / prev
                elif main_exit:                  # main gone -> cascade
                    a_exit, a_marg = True, (main_fill - prev) / prev
                daily[i] += a_marg * addon_size - swap * addon_size
                if a_exit:
                    daily[i] -= cost * addon_size
                    a_fill = entry if low[i] < entry else main_fill
                    n_loss += 1 if (a_fill - addon_entry) / addon_entry < 0 else 0
                    addon_fired, addon_done = False, True
            else:  # 'buggy'
                if main_exit:
                    raw = (main_fill - addon_entry) / addon_entry
                    daily[i] += max(raw, 0.0) * addon_size - swap * addon_size - cost * addon_size
                    n_loss += 1 if raw < 0 else 0
                    addon_fired, addon_done = False, True
                else:
                    daily[i] += (close[i] - prev) / prev * addon_size - swap * addon_size

        if main_exit:
            daily[i] -= cost * size
            in_pos = False
            addon_fired = False
        elif addon_mode != "off" and not addon_fired and not addon_done:
            if entry_atr_price > 0 and (close[i] - entry) / entry_atr_price >= B6_TRIGGER_ATR:
                addon_fired, addon_entry = True, close[i]
                n_addon += 1
                daily[i] -= cost * addon_size

    s = pd.Series(daily)
    eq = (1.0 + s).cumprod().values
    yrs = n / 365.25
    cagr = float(eq[-1]) ** (1.0 / max(yrs, 1e-9)) - 1.0
    sharpe = s.mean() / s.std() * np.sqrt(365.25) if s.std() > 0 else 0.0
    peak = np.maximum.accumulate(eq)
    max_dd = float(((peak - eq) / peak).max())
    income = cagr * INITIAL_EQUITY * LIVE_DEGRADATION * TRADER_SPLIT
    return {"income": income, "sharpe": sharpe, "max_dd": max_dd,
            "n_addon": n_addon, "n_loss": n_loss}


def main():
    print("=" * 92)
    print("B6 ADD-ON P&L AUDIT  (current production params, correct vs buggy accounting)")
    print(f"  live $/yr @ ${INITIAL_EQUITY:,.0f}  x{LIVE_DEGRADATION} degrade  "
          f"x{TRADER_SPLIT} split   (BTC swap=cost, forex carry=income)")
    print("=" * 92)
    print(f"  {'Instrument':<10} {'true lift':>10} {'buggy lift':>11} {'overstmt':>10} "
          f"{'Sharpe b/B':>12} {'#addon':>7} {'#loss':>6}")
    print("  " + "-" * 84)

    tot_true = tot_buggy = 0.0
    for inst in _instruments():
        bars = _fetch(inst["yf"])
        a = _backtest(bars, inst, "off")
        b = _backtest(bars, inst, "correct")
        c = _backtest(bars, inst, "buggy")
        true_lift = b["income"] - a["income"]
        buggy_lift = c["income"] - a["income"]
        tot_true += true_lift
        tot_buggy += buggy_lift
        print(f"  {inst['name']:<10} {true_lift:>+10,.0f} {buggy_lift:>+11,.0f} "
              f"{buggy_lift-true_lift:>+10,.0f} {a['sharpe']:>5.2f}/{b['sharpe']:<5.2f}  "
              f"{b['n_addon']:>7} {b['n_loss']:>6}")

    print("  " + "-" * 84)
    print(f"  {'TOTAL':<10} {tot_true:>+10,.0f} {tot_buggy:>+11,.0f} "
          f"{tot_buggy-tot_true:>+10,.0f}")
    print()
    print(f"  TRUE combined B6 lift : ${tot_true:+,.0f}/yr   (correct accounting)")
    print(f"  BUGGY combined B6 lift: ${tot_buggy:+,.0f}/yr   (what 2026-05-11 research reported)")
    print(f"  Overstatement         : ${tot_buggy-tot_true:+,.0f}/yr")


if __name__ == "__main__":
    main()
