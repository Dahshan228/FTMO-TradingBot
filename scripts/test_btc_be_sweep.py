"""BE-only protection sweep on BTC — full K1 range.

Tests every K1 activation threshold for the BE-only variant (move main stop
to entry once MFE >= K1 ATR, never further). Includes K1=1.0 which matches
B6's fire trigger — implements "when B6 fires, lock main at break-even too."

K1 grid: 1.0, 1.5, 2.0, 2.5, 3.0, 4.0, 5.0, 7.0.

Plus a "B6-aligned ratchet" variant: K1=1.0 with various K2 values, simulating
the case where the same B6 trigger arms a ratchet on the main position.

Run: python -m scripts.test_btc_be_sweep
"""
from __future__ import annotations

import logging
from typing import Optional

import numpy as np
import pandas as pd
import yfinance as yf

logging.basicConfig(level=logging.WARNING, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)

FAST_MA = 5
SLOW_MA = 75
ATR_STOP_MULT = 2.0
ATR_WINDOW = 14
POSITION_SIZE_PCT = 0.15

INITIAL_EQUITY = 100_000.0
LIVE_DEGRADATION = 0.60
TRADER_SPLIT = 0.80

COST_ROUND_TRIP_BPS = 10.0
SLIPPAGE_BPS_PER_SIDE = 5.0
COST_ONE_WAY = (COST_ROUND_TRIP_BPS / 2 + SLIPPAGE_BPS_PER_SIDE) / 1e4
SWAP_PCT_PER_DAY = 0.00072

DATA_START = "2010-01-01"
DATA_END = "2026-05-11"

SUB_WINDOWS = [
    ("2010-2014", 2010, 2014),
    ("2014-2018", 2014, 2018),
    ("2018-2022", 2018, 2022),
    ("2022-2026", 2022, 2026),
]

# (K1, K2, label). K2=None = BE only.
CONFIGS = [
    (1.0, None, "K1=1.0 BE only (B6-aligned)"),
    (1.5, None, "K1=1.5 BE only"),
    (2.0, None, "K1=2.0 BE only"),
    (2.5, None, "K1=2.5 BE only"),
    (3.0, None, "K1=3.0 BE only"),
    (4.0, None, "K1=4.0 BE only"),
    (5.0, None, "K1=5.0 BE only"),
    (7.0, None, "K1=7.0 BE only"),
    # B6-aligned ratchets — K1=1.0 with various K2
    (1.0, 1.0, "K1=1.0 K2=1.0 ratchet"),
    (1.0, 1.5, "K1=1.0 K2=1.5 ratchet"),
    (1.0, 2.0, "K1=1.0 K2=2.0 ratchet"),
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


def _backtest(bars: pd.DataFrame, K1: Optional[float] = None,
              K2: Optional[float] = None) -> dict:
    df = bars.copy().reset_index(drop=True)
    close = df["close"].values
    high  = df["high"].values
    low   = df["low"].values
    n = len(df)

    atr_pct_s = _atr_pct(df["close"], df["high"], df["low"])
    atr_price_s = _atr_price(df["close"], df["high"], df["low"])
    sig = _golden_cross(df["close"], FAST_MA, SLOW_MA).values

    daily_net = np.zeros(n)
    in_position = False
    entry_bar = -1
    entry_price = 0.0
    entry_atr_pct_v = 0.0
    entry_atr_price_v = 0.0
    static_stop_price = 0.0
    mfe_atr_units = 0.0
    ratchet_active = False
    ratchet_floor_price = 0.0
    trades = []
    ratchet_exits = 0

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
                static_stop_price = entry_price * (1.0 - ATR_STOP_MULT * entry_atr_pct_v)
                mfe_atr_units = 0.0
                ratchet_active = False
                ratchet_floor_price = 0.0
                daily_net[i] -= COST_ONE_WAY * POSITION_SIZE_PCT
            continue

        effective_stop = static_stop_price
        if K1 is not None and ratchet_active:
            effective_stop = max(static_stop_price, ratchet_floor_price)

        exit_reason = None
        fill_price = cur_close
        marginal_ret = (cur_close - prev_close) / prev_close

        if low[i] < effective_stop:
            if K1 is not None and ratchet_active and effective_stop == ratchet_floor_price:
                exit_reason = "ratchet"
            else:
                exit_reason = "atr_stop"
            fill_price = effective_stop
            marginal_ret = (effective_stop - prev_close) / prev_close
        elif cur_sig == 0.0:
            exit_reason = "death_cross"

        daily_net[i] += (
            marginal_ret * POSITION_SIZE_PCT
            - SWAP_PCT_PER_DAY * POSITION_SIZE_PCT
        )

        if exit_reason is not None:
            if exit_reason == "ratchet":
                ratchet_exits += 1
            daily_net[i] -= COST_ONE_WAY * POSITION_SIZE_PCT
            trades.append({
                "entry_bar": entry_bar, "exit_bar": i,
                "entry_price": entry_price, "exit_price": fill_price,
                "pnl_pct": (fill_price - entry_price) / entry_price,
                "reason": exit_reason,
                "mfe_atr_units": mfe_atr_units,
            })
            in_position = False
            entry_bar = -1
            entry_price = 0.0
            mfe_atr_units = 0.0
            ratchet_active = False
            ratchet_floor_price = 0.0
        else:
            if entry_atr_price_v > 0:
                cur_unrealized_atr = (cur_close - entry_price) / entry_atr_price_v
                if cur_unrealized_atr > mfe_atr_units:
                    mfe_atr_units = cur_unrealized_atr
                    if K1 is not None and mfe_atr_units >= K1:
                        ratchet_active = True
                        if K2 is None:
                            new_floor = entry_price
                        else:
                            new_floor = entry_price + (mfe_atr_units - K2) * entry_atr_price_v
                        if new_floor > ratchet_floor_price:
                            ratchet_floor_price = new_floor

    ts = pd.DatetimeIndex(df["timestamp"])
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

    by_year = daily_net_s.groupby(ts.year)
    yearly_ret = by_year.apply(lambda r: float((1.0 + r).prod() - 1.0))

    return {
        "cagr": cagr, "sharpe": sharpe, "max_dd": max_dd,
        "live_income": live_income, "n_trades": len(trades),
        "ratchet_exits": ratchet_exits, "yearly_ret": yearly_ret,
    }


def _sub_window_live_income(yearly_ret, start_yr, end_yr):
    sub = yearly_ret[(yearly_ret.index >= start_yr) & (yearly_ret.index < end_yr)]
    if len(sub) == 0:
        return 0.0
    n_years = end_yr - start_yr
    cagr = float((1.0 + sub).prod()) ** (1.0 / max(n_years, 1)) - 1.0
    return cagr * INITIAL_EQUITY * LIVE_DEGRADATION * TRADER_SPLIT


def main():
    print("=" * 92)
    print("FULL BE-ONLY + B6-ALIGNED RATCHET SWEEP ON BTC")
    print("=" * 92)
    bars = fetch_btc()
    print(f"  Loaded {len(bars)} bars\n")

    base = _backtest(bars, K1=None)
    print(f"  Baseline: live ${base['live_income']:,.0f}/yr  Sharpe {base['sharpe']:.3f}  "
          f"MaxDD {base['max_dd']:.2%}\n")

    print(f"  {'Config':<32} {'live$/yr':>9} {'delta':>8} {'Sharpe':>7} "
          f"{'MaxDD':>6} {'rExit':>6}")
    print("  " + "-" * 78)

    results = {}
    for K1, K2, label in CONFIGS:
        r = _backtest(bars, K1=K1, K2=K2)
        delta = r["live_income"] - base["live_income"]
        d_str = f"{delta:+,.0f}"
        print(f"  {label:<32} {r['live_income']:>9,.0f} {d_str:>8} "
              f"{r['sharpe']:>7.3f} {r['max_dd']:>6.1%} {r['ratchet_exits']:>6}")
        results[label] = r

    print()
    best = max(results, key=lambda lb: results[lb]["live_income"])
    delta_best = results[best]["live_income"] - base["live_income"]
    dd_delta = results[best]["max_dd"] - base["max_dd"]

    base_sw = {name: _sub_window_live_income(base["yearly_ret"], s, e)
               for name, s, e in SUB_WINDOWS}
    print(f"  Best: {best}  delta {delta_best:+,.0f}/yr  DD {dd_delta:+.2%}")
    print()
    print("  Sub-window:")
    print(f"  {'Window':<14} {'Baseline':>10} {'Best':>10} {'Delta':>11}")
    print("  " + "-" * 48)
    for name, s, e in SUB_WINDOWS:
        b = base_sw[name]
        bb = _sub_window_live_income(results[best]["yearly_ret"], s, e)
        d_str = f"{bb-b:+,.0f}"
        print(f"  {name:<14} {b:>10,.0f} {bb:>10,.0f} {d_str:>11}")


if __name__ == "__main__":
    main()
