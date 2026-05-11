"""Time-decay sizing on BTC: shrink position size as trade ages.

Hypothesis: BTC trend alpha is front-loaded — most of the move happens in
the first N days after the golden cross. Swap drag is constant over time.
So later days have negative marginal EV (swap > expected MTM gain).

Mechanism: after a position has been held for >K_days_full days, reduce
position size to factor_mid * original. After >K_days_mid days, reduce to
factor_low * original. The reduction is implemented as partial closes that
keep the per-position SL and main BE state intact on the remaining position.

Sweeps:
  K_days_full ∈ {30, 60, 90, 120}
  factor_mid ∈ {0.50, 0.75}
  factor_low ∈ {0.25, 0.50}
  (factor_low fires if days held > 2 * K_days_full)

All variants tested with B6 addon enabled and main BE @ +1 ATR enabled
(current production state).

Run: python -m scripts.test_btc_time_decay_size
"""
from __future__ import annotations

import logging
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

B6_TRIGGER_ATR = 1.0
B6_ADDON_FRAC = 0.5

DATA_START = "2010-01-01"
DATA_END = "2026-05-11"

SUB_WINDOWS = [
    ("2010-2014", 2010, 2014),
    ("2014-2018", 2014, 2018),
    ("2018-2022", 2018, 2022),
    ("2022-2026", 2022, 2026),
]

# (K_full, factor_mid, factor_low, label)
# After K_full days: scale to factor_mid; after 2*K_full days: scale to factor_low
DECAY_CONFIGS = [
    (30, 0.75, 0.50, "K=30 mid=75% low=50%"),
    (30, 0.50, 0.25, "K=30 mid=50% low=25%"),
    (60, 0.75, 0.50, "K=60 mid=75% low=50%"),
    (60, 0.50, 0.25, "K=60 mid=50% low=25%"),
    (90, 0.75, 0.50, "K=90 mid=75% low=50%"),
    (90, 0.50, 0.25, "K=90 mid=50% low=25%"),
    (120, 0.75, 0.50, "K=120 mid=75% low=50%"),
    (120, 0.50, 0.50, "K=120 mid=50% low=50%"),
]


def fetch_btc(start: str = DATA_START, end: str = DATA_END) -> pd.DataFrame:
    df = yf.Ticker("BTC-USD").history(start=start, end=end, interval="1d", auto_adjust=False)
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


def _backtest(
    bars: pd.DataFrame,
    K_full: int | None = None,
    factor_mid: float = 1.0,
    factor_low: float = 1.0,
) -> dict:
    """Backtest with optional time-decay sizing.

    K_full=None: baseline (constant size).
    K_full=N: scale to factor_mid after N days; to factor_low after 2N days.
    """
    df = bars.copy().reset_index(drop=True)
    close = df["close"].values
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
    main_stop_price = 0.0
    cur_size_pct = 0.0
    cur_addon_size = 0.0
    main_be_fired = False
    b6_fired = False
    b6_entry_price = 0.0
    size_tier = 0  # 0=full, 1=mid, 2=low

    trades = []
    decay_events = 0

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
                main_stop_price = entry_price * (1.0 - ATR_STOP_MULT * entry_atr_pct_v)
                cur_size_pct = POSITION_SIZE_PCT
                cur_addon_size = 0.0
                main_be_fired = False
                b6_fired = False
                b6_entry_price = 0.0
                size_tier = 0
                daily_net[i] -= COST_ONE_WAY * cur_size_pct
            continue

        # Check time-decay BEFORE bar P&L
        if K_full is not None:
            days_held = i - entry_bar
            target_tier = 0
            if days_held >= 2 * K_full:
                target_tier = 2
            elif days_held >= K_full:
                target_tier = 1
            if target_tier > size_tier:
                # Need to scale down to factor_mid or factor_low
                target_factor = factor_low if target_tier == 2 else factor_mid
                new_size = POSITION_SIZE_PCT * target_factor
                closed_size = cur_size_pct - new_size
                if closed_size > 0:
                    daily_net[i] -= COST_ONE_WAY * closed_size
                    cur_size_pct = new_size
                    decay_events += 1
                # Addon scales proportionally (if active)
                if b6_fired:
                    target_addon = POSITION_SIZE_PCT * B6_ADDON_FRAC * target_factor
                    addon_closed = cur_addon_size - target_addon
                    if addon_closed > 0:
                        daily_net[i] -= COST_ONE_WAY * addon_closed
                        cur_addon_size = target_addon
                size_tier = target_tier

        # Exit checks
        exit_reason = None
        fill_price = cur_close
        marginal_ret = (cur_close - prev_close) / prev_close

        if low[i] < main_stop_price:
            exit_reason = "main_stop"
            fill_price = main_stop_price
            marginal_ret = (main_stop_price - prev_close) / prev_close
        elif cur_sig == 0.0:
            exit_reason = "death_cross"

        # Main P&L
        daily_net[i] += (
            marginal_ret * cur_size_pct
            - SWAP_PCT_PER_DAY * cur_size_pct
        )

        # Addon P&L
        if b6_fired and cur_addon_size > 0:
            if exit_reason is not None:
                addon_fill = fill_price
                addon_raw_pnl = (addon_fill - b6_entry_price) / b6_entry_price
                addon_gross = max(addon_raw_pnl, 0.0) * cur_addon_size
                daily_net[i] += addon_gross - SWAP_PCT_PER_DAY * cur_addon_size
                daily_net[i] -= COST_ONE_WAY * cur_addon_size
            else:
                daily_net[i] += (
                    marginal_ret * cur_addon_size
                    - SWAP_PCT_PER_DAY * cur_addon_size
                )

        if exit_reason is not None:
            daily_net[i] -= COST_ONE_WAY * cur_size_pct
            trades.append({
                "entry_bar": entry_bar, "exit_bar": i,
                "entry_price": entry_price, "exit_price": fill_price,
                "pnl_pct": (fill_price - entry_price) / entry_price,
                "reason": exit_reason,
                "days_held": i - entry_bar,
            })
            in_position = False
            entry_bar = -1
            entry_price = 0.0
            cur_size_pct = 0.0
            cur_addon_size = 0.0
            main_be_fired = False
            b6_fired = False
            b6_entry_price = 0.0
            size_tier = 0
        else:
            # B6 fire
            if not b6_fired and entry_atr_price_v > 0:
                unrealized_atr = (cur_close - entry_price) / entry_atr_price_v
                if unrealized_atr >= B6_TRIGGER_ATR:
                    b6_fired = True
                    b6_entry_price = cur_close
                    cur_addon_size = cur_size_pct * B6_ADDON_FRAC / POSITION_SIZE_PCT * (POSITION_SIZE_PCT * B6_ADDON_FRAC)
                    # Simpler: addon = original_size * addon_frac * (cur_size/original_size)
                    cur_addon_size = (cur_size_pct / POSITION_SIZE_PCT) * POSITION_SIZE_PCT * B6_ADDON_FRAC
                    daily_net[i] -= COST_ONE_WAY * cur_addon_size
            # Main BE fire
            if not main_be_fired and entry_atr_price_v > 0:
                unrealized_atr = (cur_close - entry_price) / entry_atr_price_v
                if unrealized_atr >= B6_TRIGGER_ATR and main_stop_price < entry_price:
                    main_stop_price = entry_price
                    main_be_fired = True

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

    avg_days_held = (
        sum(t["days_held"] for t in trades) / len(trades) if trades else 0
    )
    max_days_held = max((t["days_held"] for t in trades), default=0)

    return {
        "cagr": cagr, "sharpe": sharpe, "max_dd": max_dd,
        "live_income": live_income, "n_trades": len(trades),
        "decay_events": decay_events, "yearly_ret": yearly_ret,
        "avg_days_held": avg_days_held, "max_days_held": max_days_held,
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
    print("TIME-DECAY SIZING ON BTC")
    print("=" * 92)
    print(f"  Production stack: B6 enabled, main BE @ +1 ATR enabled, swap -0.072%/day")
    print(f"  Mechanism: after K days held, scale to factor_mid; after 2K, factor_low")
    print()

    bars = fetch_btc()
    print(f"  Loaded {len(bars)} bars\n")

    base = _backtest(bars, K_full=None)
    print(f"  PRODUCTION TODAY (full size held throughout):")
    print(f"    live ${base['live_income']:,.0f}/yr  Sharpe {base['sharpe']:.3f}  "
          f"MaxDD {base['max_dd']:.2%}  trades {base['n_trades']}  "
          f"avg_days={base['avg_days_held']:.0f}  max_days={base['max_days_held']}\n")

    base_sw = {n: _sub_window_live_income(base["yearly_ret"], s, e)
               for n, s, e in SUB_WINDOWS}

    print(f"  {'Config':<26} {'live$/yr':>9} {'delta':>8} {'Sharpe':>7} "
          f"{'MaxDD':>6} {'decay':>6}")
    print("  " + "-" * 75)

    results = {}
    for K, fm, fl, label in DECAY_CONFIGS:
        r = _backtest(bars, K_full=K, factor_mid=fm, factor_low=fl)
        delta = r["live_income"] - base["live_income"]
        d_str = f"{delta:+,.0f}"
        print(f"  {label:<26} {r['live_income']:>9,.0f} {d_str:>8} "
              f"{r['sharpe']:>7.3f} {r['max_dd']:>6.1%} {r['decay_events']:>6}")
        results[label] = r

    best_label = max(results, key=lambda lb: results[lb]["live_income"])
    best = results[best_label]
    delta_best = best["live_income"] - base["live_income"]
    dd_delta = best["max_dd"] - base["max_dd"]

    print()
    print(f"  Best by live income: {best_label}")
    print()
    print("  Sub-window:")
    print(f"  {'Window':<14} {'Baseline':>10} {'Best':>10} {'Delta':>11}")
    print("  " + "-" * 50)
    sw_pos = 0
    for n, s, e in SUB_WINDOWS:
        b = base_sw[n]
        bb = _sub_window_live_income(best["yearly_ret"], s, e)
        d = bb - b
        ok = "yes" if d >= 0 else "NO"
        if d >= 0:
            sw_pos += 1
        print(f"  {n:<14} {b:>10,.0f} {bb:>10,.0f} {d:>+11,.0f}")

    print()
    print("=" * 92)
    print("TIME-DECAY SIZING PASS/FAIL")
    print("=" * 92)
    pass_income = delta_best > 100
    pass_subwins = sw_pos >= 3
    pass_dd = dd_delta <= 0.01
    verdict = "PASS" if (pass_income and pass_subwins and pass_dd) else "FAIL"
    print(f"  Best:               {best_label}")
    print(f"  Delta $/yr @$100K:  {delta_best:+,.0f}  (need > +$100)  {'PASS' if pass_income else 'FAIL'}")
    print(f"  Delta $/yr @$200K:  {delta_best*2:+,.0f}")
    print(f"  Sub-wins:           {sw_pos}/4  (need >= 3)     {'PASS' if pass_subwins else 'FAIL'}")
    print(f"  MaxDD delta:        {dd_delta:+.2%}  (need <= +1pp) {'PASS' if pass_dd else 'FAIL'}")
    print()
    print(f"  VERDICT: {verdict}")
    print("=" * 92)


if __name__ == "__main__":
    main()
