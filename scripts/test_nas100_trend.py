"""NAS100 trend-follow viability test — research output, NOT deployment.

Tests whether a golden-cross trend bot on NAS100 (^NDX) can stand alone as
a viable 4th bot in the FTMO portfolio. The prior multi-symbol-equity
expansion failure (NDX/DJI/DAX) was on the LightGBM architecture; this
script tests the simpler trend-follow architecture which has not been
evaluated on NAS100.

Sweep: fast MA in [5, 10, 20, 30, 50] x slow MA in [50, 75, 100, 150, 200]
       x ATR stop in [2.0, 3.0, 4.0] x size in [5%, 10%, 15%].
Costs: 10 bps round-trip + 5 bps slip/side (FTMO CFD-typical).
Swap : NAS100 long swap ~ -0.012%/day (Wed triple).

Outputs:
  - Top-3 configs by Sharpe (FTMO-safe filter applied)
  - Per-year breakdown of best config
  - Daily-return correlation vs the equity LightGBM bot
  - Live income lift if added to existing 3-bot stack
  - Verdict (deploy / reject)

Run: python -m scripts.test_nas100_trend
"""
from __future__ import annotations

import json
import logging
from pathlib import Path

import numpy as np
import pandas as pd
import yfinance as yf

from src.strategies.btc_trend import backtest_btc_trend, golden_cross_signals

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)

INITIAL_EQUITY = 100_000.0
LIVE_DEGRADATION = 0.60
TRADER_SPLIT = 0.80

# FTMO-typical CFD costs for index instruments
COST_RT_BPS = 10.0
SLIP_BPS_PER_SIDE = 5.0

# NAS100 long swap charge: ~ -0.012%/day on long position notional, with
# Wednesday triple. Modeled as constant daily drag = 0.012% * (1 + 2/5) =
# 0.0168%/day (Wed triple amortized across the week).
NAS100_DAILY_SWAP_PCT = 0.00012 * (1.0 + 2.0 / 5.0)

# Existing portfolio sizing (per CLAUDE.md, post 2026-05-05 redeploy)
EQUITY_BOT_PCT = 0.30
BTC_BOT_PCT = 0.15
FOREX_BOT_PCT = 0.20  # 2 pairs x 10%
COMBINED_CAP = 0.75

EQUITY_FOLD_METRICS_PATH = Path("models_gspc_full_kelly/fold_metrics.json")

FAST_MAS = [5, 10, 20, 30, 50]
SLOW_MAS = [50, 75, 100, 150, 200]
ATR_MULTS = [2.0, 3.0, 4.0]
SIZES = [0.05, 0.10, 0.15]

# Viability thresholds (per task spec)
MIN_LIVE_INCOME_USD = 1500.0
MIN_WORST_YEAR = -0.05
MIN_SHARPE = 0.5
MAX_DD_LIMIT = 0.10


def fetch_nas100(start: str = "2010-01-01") -> pd.DataFrame:
    df = yf.Ticker("^NDX").history(start=start, interval="1d", auto_adjust=False)
    if df is None or len(df) == 0:
        raise RuntimeError("yfinance returned no data for ^NDX")
    df = df.reset_index()
    df.columns = [str(c).lower() for c in df.columns]
    if "date" in df.columns:
        df = df.rename(columns={"date": "timestamp"})
    elif "datetime" in df.columns:
        df = df.rename(columns={"datetime": "timestamp"})
    df["timestamp"] = pd.to_datetime(df["timestamp"]).dt.tz_localize(None)
    return df[["timestamp", "open", "high", "low", "close"]].dropna().reset_index(drop=True)


def apply_swap_drag(equity_curve: np.ndarray, in_pos: np.ndarray, size: float,
                    daily_swap_pct: float) -> np.ndarray:
    """Subtract daily swap charge while in-position. Aligned to bar count."""
    eq = np.asarray(equity_curve, dtype=float).copy()
    n = min(len(eq) - 1, len(in_pos))
    drag_per_bar = daily_swap_pct * size
    for i in range(n):
        if in_pos[i] == 1:
            eq[i + 1] *= (1.0 - drag_per_bar)
    return eq


def per_year_breakdown(eq: np.ndarray, dates: pd.DatetimeIndex,
                       trades: list) -> pd.DataFrame:
    rets = pd.Series(np.diff(eq) / eq[:-1], index=dates[: len(eq) - 1])
    df = pd.DataFrame({"ret": rets})
    df["year"] = df.index.year
    annual = df.groupby("year")["ret"].apply(lambda r: (1.0 + r).prod() - 1.0)
    annual_dd = df.groupby("year").apply(
        lambda g: ((1.0 + g["ret"]).cumprod() / (1.0 + g["ret"]).cumprod().cummax() - 1.0).min(),
        include_groups=False,
    )
    # Trades per year — entries
    if trades:
        entry_dates = pd.DatetimeIndex(
            [dates[t["entry_idx"]] for t in trades if t["entry_idx"] < len(dates)]
        )
        n_trades = pd.Series(entry_dates.year).value_counts().sort_index()
        n_trades = n_trades.reindex(annual.index, fill_value=0)
    else:
        n_trades = pd.Series(0, index=annual.index)
    return pd.DataFrame({
        "cagr": annual,
        "max_dd": annual_dd,
        "n_trades": n_trades,
    })


def run_one(bars: pd.DataFrame, fast: int, slow: int, atr: float,
            size: float) -> dict | None:
    """Run trend backtest with NAS100-specific swap drag applied."""
    r = backtest_btc_trend(
        bars, position_size_pct=size, fast_window=fast, slow_window=slow,
        atr_stop_mult=atr, cost_round_trip_bps=COST_RT_BPS,
        slippage_bps_per_side=SLIP_BPS_PER_SIDE,
    )
    eq_pre = np.asarray(r["equity_curve"], dtype=float)
    if len(eq_pre) < 2:
        return None

    # In-position flag from MA cross signals — must align to backtester loop
    sig = golden_cross_signals(bars, fast, slow).fillna(0).astype(int).values
    in_pos = sig[slow:].copy()  # backtester starts at index slow

    eq = apply_swap_drag(eq_pre, in_pos, size, NAS100_DAILY_SWAP_PCT)
    rets = pd.Series(np.diff(eq) / eq[:-1],
                     index=pd.DatetimeIndex(bars["timestamp"])[: len(eq) - 1])

    n_years = len(rets) / 252
    if n_years <= 0 or eq[-1] <= 0:
        return None
    cagr = (eq[-1] / eq[0]) ** (1.0 / n_years) - 1.0
    sharpe = (rets.mean() / rets.std() * np.sqrt(252)) if rets.std() > 0 else 0.0
    peak = np.maximum.accumulate(eq)
    max_dd = float(((peak - eq) / peak).max())
    n_wins = sum(1 for t in r["trades"] if t["pnl_pct"] > 0)
    win_rate = n_wins / max(len(r["trades"]), 1)

    yearly = per_year_breakdown(eq, pd.DatetimeIndex(bars["timestamp"]), r["trades"])
    worst_year = float(yearly["cagr"].min()) if len(yearly) else 0.0

    return {
        "fast": fast, "slow": slow, "atr": atr, "size": size,
        "n_trades": r["n_trades"],
        "cagr": cagr,
        "sharpe": sharpe,
        "max_dd": max_dd,
        "win_rate": win_rate,
        "worst_year": worst_year,
        "yearly": yearly,
        "rets": rets,
        "equity_curve": eq,
        "trades": r["trades"],
    }


def equity_bot_daily_returns(calendar: pd.DatetimeIndex) -> pd.Series:
    """Spread fold_metrics annual net_return uniformly across that year's days.
    Same approximation used by combined_backtest.py.
    """
    if not EQUITY_FOLD_METRICS_PATH.exists():
        logger.warning("Missing %s — equity correlation will be NaN",
                       EQUITY_FOLD_METRICS_PATH)
        return pd.Series(dtype=float)
    with EQUITY_FOLD_METRICS_PATH.open() as f:
        folds = json.load(f)
    annual = {int(f["test_year"]): float(f["net_return"]) for f in folds}
    rets = pd.Series(0.0, index=calendar)
    for year, a in annual.items():
        mask = calendar.year == year
        n = int(mask.sum())
        if n == 0:
            continue
        if 1 + a <= 0:
            daily = -1.0
        else:
            daily = (1.0 + a) ** (1.0 / n) - 1.0
        rets.loc[mask] = daily
    return rets


def fmt_pct(x: float) -> str:
    return f"{x*100:+6.2f}%"


def main() -> None:
    logger.info("Fetching NAS100 (^NDX) 2010-2026 daily bars...")
    bars = fetch_nas100(start="2010-01-01")
    logger.info("NAS100: %d bars, %s -> %s", len(bars),
                bars["timestamp"].iloc[0].date(), bars["timestamp"].iloc[-1].date())

    cal = pd.DatetimeIndex(bars["timestamp"])
    eq_bot_rets = equity_bot_daily_returns(cal)

    rows = []
    for fast in FAST_MAS:
        for slow in SLOW_MAS:
            if fast >= slow:
                continue
            for atr in ATR_MULTS:
                for size in SIZES:
                    r = run_one(bars, fast, slow, atr, size)
                    if r is None:
                        continue
                    if not eq_bot_rets.empty:
                        aligned = eq_bot_rets.reindex(r["rets"].index).fillna(0.0)
                        if aligned.std() > 0 and r["rets"].std() > 0:
                            corr = float(r["rets"].corr(aligned))
                        else:
                            corr = float("nan")
                    else:
                        corr = float("nan")
                    r["corr_equity"] = corr
                    rows.append(r)

    df = pd.DataFrame([{k: v for k, v in r.items()
                        if k not in ("rets", "yearly", "equity_curve", "trades")}
                       for r in rows])

    print("\n" + "=" * 110)
    print(f"NAS100 TREND-FOLLOW SWEEP — {len(df)} configs tested")
    print("(Costs: 10bps RT + 5bps slip/side; Swap: NAS100 long ~-0.012%/day Wed triple)")
    print("=" * 110)

    # Viability filter
    viable = df[
        (df["sharpe"] >= MIN_SHARPE) &
        (df["max_dd"] <= MAX_DD_LIMIT) &
        (df["worst_year"] >= MIN_WORST_YEAR) &
        ((df["cagr"] * INITIAL_EQUITY * LIVE_DEGRADATION * TRADER_SPLIT) >= MIN_LIVE_INCOME_USD)
    ].copy()

    print(f"\nViable configs (Sharpe>={MIN_SHARPE}, MaxDD<={MAX_DD_LIMIT*100:.0f}%, "
          f"worst_yr>={MIN_WORST_YEAR*100:.0f}%, live_inc>=${MIN_LIVE_INCOME_USD:.0f}): "
          f"{len(viable)}")

    print("\n--- Top 10 configs by Sharpe (all) ---")
    cols = ["fast", "slow", "atr", "size", "n_trades", "cagr", "sharpe",
            "max_dd", "worst_year", "win_rate", "corr_equity"]
    top10 = df.nlargest(10, "sharpe")
    print(top10[cols].to_string(index=False, formatters={
        "cagr": "{:+.2%}".format, "sharpe": "{:.2f}".format,
        "max_dd": "{:.2%}".format, "worst_year": "{:+.2%}".format,
        "win_rate": "{:.2%}".format, "corr_equity": "{:+.2f}".format,
        "size": "{:.0%}".format, "atr": "{:.1f}".format,
    }))

    if len(viable) == 0:
        print("\nNO VIABLE CONFIGS. Falling back to top-3 by Sharpe regardless of filter.")
        winners = df.nlargest(3, "sharpe")
    else:
        print(f"\n--- Top 3 VIABLE configs by Sharpe ---")
        winners = viable.nlargest(3, "sharpe")
        print(winners[cols].to_string(index=False, formatters={
            "cagr": "{:+.2%}".format, "sharpe": "{:.2f}".format,
            "max_dd": "{:.2%}".format, "worst_year": "{:+.2%}".format,
            "win_rate": "{:.2%}".format, "corr_equity": "{:+.2f}".format,
            "size": "{:.0%}".format, "atr": "{:.1f}".format,
        }))

    # Best config detailed analysis
    best_idx = winners.iloc[0].name
    best = next(r for r in rows
                if (r["fast"] == winners.iloc[0]["fast"] and
                    r["slow"] == winners.iloc[0]["slow"] and
                    abs(r["atr"] - winners.iloc[0]["atr"]) < 1e-9 and
                    abs(r["size"] - winners.iloc[0]["size"]) < 1e-9))

    print("\n" + "=" * 110)
    print(f"BEST CONFIG: fast={best['fast']} slow={best['slow']} "
          f"atr={best['atr']:.1f}x size={best['size']*100:.0f}%")
    print("=" * 110)
    print(f"  CAGR (gross)       : {best['cagr']*100:+.2f}%")
    print(f"  CAGR (live x0.60)  : {best['cagr']*LIVE_DEGRADATION*100:+.2f}%")
    print(f"  Sharpe             : {best['sharpe']:.2f}")
    print(f"  Max DD             : {best['max_dd']*100:.2f}%")
    print(f"  Worst single year  : {best['worst_year']*100:+.2f}%")
    print(f"  Win rate           : {best['win_rate']*100:.1f}%")
    print(f"  Total trades       : {best['n_trades']}")
    print(f"  Corr w/ equity bot : {best['corr_equity']:+.3f}  "
          f"(>0.7 = high equity-beta overlap; not real diversification)")

    print("\n--- Per-year breakdown (best config) ---")
    print(best["yearly"].to_string(formatters={
        "cagr": "{:+.2%}".format, "max_dd": "{:.2%}".format,
    }))

    # Live income & combined-portfolio impact
    live_cagr = best["cagr"] * LIVE_DEGRADATION
    live_income = INITIAL_EQUITY * live_cagr * TRADER_SPLIT
    print(f"\n--- Live income (60% degradation, 80% split) ---")
    print(f"  Standalone @ ${INITIAL_EQUITY:,.0f} : ${live_income:,.0f}/yr")

    print(f"\n--- Combined-portfolio exposure stack ---")
    base_stack = EQUITY_BOT_PCT + BTC_BOT_PCT + FOREX_BOT_PCT
    print(f"  Existing 3-bot stack: {base_stack*100:.0f}% "
          f"(equity {EQUITY_BOT_PCT*100:.0f} + BTC {BTC_BOT_PCT*100:.0f} + "
          f"forex {FOREX_BOT_PCT*100:.0f})")
    for nas_size in [0.05, 0.10, 0.15]:
        total = base_stack + nas_size
        deployable = total <= COMBINED_CAP
        nas_income = INITIAL_EQUITY * (best["cagr"] / best["size"] * nas_size) * \
                     LIVE_DEGRADATION * TRADER_SPLIT
        flag = "OK" if deployable else "OVER CAP"
        print(f"  + NAS100 @ {nas_size*100:.0f}% -> total {total*100:.0f}% "
              f"({flag}); rescaled live income ~${nas_income:,.0f}/yr")

    # Verdict
    print("\n" + "=" * 110)
    print("VERDICT")
    print("=" * 110)
    checks = []
    checks.append(("Live income >= $1500/yr",
                   live_income >= MIN_LIVE_INCOME_USD,
                   f"${live_income:,.0f}"))
    checks.append(("Worst single year >= -5%",
                   best["worst_year"] >= MIN_WORST_YEAR,
                   f"{best['worst_year']*100:+.2f}%"))
    checks.append(("Sharpe >= 0.5",
                   best["sharpe"] >= MIN_SHARPE,
                   f"{best['sharpe']:.2f}"))
    checks.append(("Max DD <= 10%",
                   best["max_dd"] <= MAX_DD_LIMIT,
                   f"{best['max_dd']*100:.2f}%"))
    checks.append(("Equity-bot correlation < 0.7",
                   abs(best["corr_equity"]) < 0.7 if not np.isnan(best["corr_equity"]) else False,
                   f"{best['corr_equity']:+.3f}"))
    checks.append(("Combined exposure <= 75% at 5% sizing",
                   (base_stack + 0.05) <= COMBINED_CAP, ""))

    all_pass = all(c[1] for c in checks)
    for label, ok, val in checks:
        mark = "PASS" if ok else "FAIL"
        print(f"  [{mark}] {label} ({val})")
    print(f"\n  Recommendation: {'DEPLOY (5% sizing)' if all_pass else 'REJECT'}")


if __name__ == "__main__":
    main()
