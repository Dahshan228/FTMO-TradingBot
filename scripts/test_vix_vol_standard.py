"""VIX vol-targeting / VRP-harvesting research for FTMO Standard accounts.

Tests Tier-A candidate A3 from project_standard_account_plan_2026_05_13.md.

Standard-compatibility: all positions closed by Friday EOD.

Strategy class: vol-regime conditioned momentum / mean-reversion.

We test five distinct hypotheses, each Standard-compatible (Friday-close):

H1 — VIX-regime momentum: long SPY 1-5 days when VIX < VIX_SMA(50) (low-vol
     trending regime) AND 5-day SPY momentum > 0.

H2 — VIX-spike contrarian: long SPY when VIX spikes to z-score > +2 (vol
     explosions tend to revert; SPY mean-reverts up after vol panic).

H3 — VRP harvesting via momentum: long SPY when (VIX - rv20) > 0 (implied >
     realized = positive VRP, sellers paid to hold). Close Friday.

H4 — Term-structure carry: long SPY when VIX9D < VIX (term structure normal /
     in contango), flat or short when VIX9D > VIX (backwardation = stress).

H5 — VIX mean-reversion via SPY proxy: when VIX z-score is high, expect VIX
     to fall, which usually means SPY rises. Close on z-score retracement OR
     Friday EOD.

For each variant we report:
  - Total trades, win rate
  - CAGR gross/live
  - Sharpe, Max DD
  - Worst single year (2018-equivalent stress check)

Acceptance bar (per project_standard_account_plan):
  >=$3K/yr live at $200K Standard, Sharpe >= 0.8, worst year >= -7%.
"""

from __future__ import annotations

import logging
import warnings
from dataclasses import dataclass

import numpy as np
import pandas as pd
import yfinance as yf

warnings.filterwarnings("ignore")
logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(message)s")
logger = logging.getLogger(__name__)

INITIAL_EQUITY = 200_000.0
LIVE_MULT = 0.60
TRADER_SPLIT = 0.80
POSITION_SIZE_PCT = 0.20    # 20% of equity per long-SPY position
COST_BPS_RT = 4.0            # SPY round-trip (commission + spread + slip)

START = "2010-01-01"
END = "2026-05-01"

# Walk-forward windows (same as FX statarb test for comparability)
WF_WINDOWS = [
    ("2014-01-01", "2017-12-31"),
    ("2018-01-01", "2020-12-31"),
    ("2021-01-01", "2023-12-31"),
    ("2024-01-01", "2026-05-01"),
]


def fetch(symbol: str, start: str = START) -> pd.Series:
    df = yf.download(symbol, start=start, progress=False, auto_adjust=False)
    if "Close" in df.columns:
        s = df["Close"]
    else:
        s = df[("Close", symbol)]
    s.index = pd.DatetimeIndex(s.index).tz_localize(None)
    s.name = symbol
    return s.dropna().squeeze()


def build_features() -> pd.DataFrame:
    """Build a single DataFrame with SPY, VIX, VIX9D + derived features."""
    spy = fetch("SPY")
    vix = fetch("^VIX")
    vix9d = fetch("^VIX9D")
    df = pd.concat([spy.rename("SPY"), vix.rename("VIX"), vix9d.rename("VIX9D")],
                   axis=1, join="inner").dropna()
    df["spy_ret_1"] = df["SPY"].pct_change(1)
    df["spy_ret_5"] = df["SPY"].pct_change(5)
    df["spy_ret_20"] = df["SPY"].pct_change(20)
    df["spy_rv20"] = df["spy_ret_1"].rolling(20).std() * np.sqrt(252) * 100  # annualized vol %
    df["vix_sma50"] = df["VIX"].rolling(50).mean()
    df["vix_sma20"] = df["VIX"].rolling(20).mean()
    df["vix_std60"] = df["VIX"].rolling(60).std()
    df["vix_zscore60"] = (df["VIX"] - df["VIX"].rolling(60).mean()) / df["vix_std60"]
    df["vrp"] = df["VIX"] - df["spy_rv20"]                # implied minus realized
    df["term_structure"] = df["VIX9D"] - df["VIX"]        # negative = contango (normal)
    return df.dropna()


@dataclass
class Trade:
    entry_date: pd.Timestamp
    exit_date: pd.Timestamp
    entry_px: float
    exit_px: float
    pnl_pct: float
    cost_pct: float
    reason: str


def backtest_long_spy_only(
    df: pd.DataFrame,
    *,
    enter_long: callable,
    exit_long: callable,
    max_hold_days: int = 5,
    name: str = "strategy",
) -> tuple[list[Trade], pd.Series]:
    """Generic long-SPY backtest with Friday hard-close.

    enter_long(row, prev_rows): bool — True if long entry signal fires
    exit_long(row, days_held): bool — True if exit signal fires
    """
    trades: list[Trade] = []
    daily_ret = pd.Series(0.0, index=df.index)
    pos = 0    # 0 = flat, 1 = long
    entry_date = None
    entry_px = None
    entry_idx = None

    for i in range(50, len(df)):
        date = df.index[i]
        row = df.iloc[i]
        prev = df.iloc[i - 1]
        is_friday = date.weekday() == 4

        # Daily MTM if in position
        if pos == 1:
            daily_ret.iloc[i] = (row["SPY"] / prev["SPY"] - 1) * POSITION_SIZE_PCT

        # Exit conditions
        if pos == 1:
            days_held = i - entry_idx
            should_exit = (
                exit_long(row, days_held)
                or days_held >= max_hold_days
                or is_friday  # Standard-compatibility: hard Friday close
            )
            if should_exit:
                exit_px = row["SPY"]
                pnl = (exit_px / entry_px - 1) * 100
                cost = COST_BPS_RT / 100  # in pct
                trades.append(Trade(
                    entry_date=entry_date, exit_date=date,
                    entry_px=entry_px, exit_px=exit_px,
                    pnl_pct=pnl, cost_pct=cost,
                    reason="friday" if is_friday else (
                        "max_hold" if days_held >= max_hold_days else "exit_signal"),
                ))
                # Apply cost to today's daily return
                daily_ret.iloc[i] -= cost / 100 * POSITION_SIZE_PCT
                pos = 0
                entry_idx = None

        # Entry — never on Friday (would close immediately)
        if pos == 0 and not is_friday:
            if enter_long(row, df.iloc[max(0, i - 20):i]):
                pos = 1
                entry_date = date
                entry_px = row["SPY"]
                entry_idx = i

    return trades, daily_ret


def metrics(trades: list[Trade], daily_ret: pd.Series, label: str = "") -> dict:
    if not trades:
        return {"label": label, "n_trades": 0, "cagr": 0.0, "sharpe": 0.0,
                "max_dd": 0.0, "win_rate": 0.0, "income_yr": 0.0,
                "worst_year": 0.0}
    cum_eq = (1 + daily_ret).cumprod()
    years = (daily_ret.index[-1] - daily_ret.index[0]).days / 365.25
    cagr = (cum_eq.iloc[-1] ** (1 / years) - 1) * 100 if years > 0 else 0
    sharpe = daily_ret.mean() / daily_ret.std() * np.sqrt(252) if daily_ret.std() > 0 else 0
    rolling_max = cum_eq.cummax()
    drawdown = (cum_eq - rolling_max) / rolling_max
    max_dd = abs(drawdown.min()) * 100
    win_rate = sum(1 for t in trades if t.pnl_pct - t.cost_pct > 0) / len(trades)
    # Yearly returns for worst-year check
    yearly_ret = daily_ret.resample("YE").apply(lambda x: (1 + x).prod() - 1) * 100
    worst_year = yearly_ret.min() if len(yearly_ret) > 0 else 0
    income_yr = INITIAL_EQUITY * cagr / 100 * LIVE_MULT * TRADER_SPLIT
    return {"label": label, "n_trades": len(trades), "cagr": float(cagr),
            "sharpe": float(sharpe), "max_dd": float(max_dd),
            "win_rate": float(win_rate), "income_yr": float(income_yr),
            "worst_year": float(worst_year)}


def run_window(df: pd.DataFrame, start: str, end: str) -> dict[str, dict]:
    sub = df[(df.index >= start) & (df.index <= end)].copy()
    if len(sub) < 60:
        return {}
    results = {}

    # H1 — VIX-regime momentum
    def h1_enter(row, prev):
        return row["VIX"] < row["vix_sma50"] and row["spy_ret_5"] > 0
    def h1_exit(row, days):
        return row["VIX"] > row["vix_sma50"] * 1.2  # vol breakout exit
    trades, ret = backtest_long_spy_only(sub, enter_long=h1_enter, exit_long=h1_exit, name="H1")
    results["H1_VIX_regime_momentum"] = metrics(trades, ret, "H1")

    # H2 — VIX-spike contrarian (long SPY when VIX z > +2)
    def h2_enter(row, prev):
        return row["vix_zscore60"] > 2.0
    def h2_exit(row, days):
        return row["vix_zscore60"] < 0.5
    trades, ret = backtest_long_spy_only(sub, enter_long=h2_enter, exit_long=h2_exit, name="H2")
    results["H2_VIX_spike_contrarian"] = metrics(trades, ret, "H2")

    # H3 — VRP harvesting (long when implied > realized)
    def h3_enter(row, prev):
        return row["vrp"] > 5 and row["spy_ret_5"] > -0.02  # not in selloff
    def h3_exit(row, days):
        return row["vrp"] < 0  # VRP gone
    trades, ret = backtest_long_spy_only(sub, enter_long=h3_enter, exit_long=h3_exit, name="H3")
    results["H3_VRP_harvest"] = metrics(trades, ret, "H3")

    # H4 — Term-structure carry (long when contango = VIX9D < VIX)
    def h4_enter(row, prev):
        return row["term_structure"] < -0.5  # VIX9D < VIX (contango)
    def h4_exit(row, days):
        return row["term_structure"] > 0     # backwardation (stress)
    trades, ret = backtest_long_spy_only(sub, enter_long=h4_enter, exit_long=h4_exit, name="H4")
    results["H4_term_structure"] = metrics(trades, ret, "H4")

    # H5 — VIX mean-reversion via SPY proxy
    def h5_enter(row, prev):
        return row["vix_zscore60"] > 1.5 and row["spy_ret_1"] < -0.005
    def h5_exit(row, days):
        return row["vix_zscore60"] < 0.0
    trades, ret = backtest_long_spy_only(sub, enter_long=h5_enter, exit_long=h5_exit, name="H5")
    results["H5_VIX_meanrevert"] = metrics(trades, ret, "H5")

    return results


def run_all() -> None:
    logger.info("Building features (SPY + VIX + VIX9D)...")
    df = build_features()
    logger.info("Built %d rows from %s to %s", len(df), df.index[0].date(), df.index[-1].date())

    print("\n" + "=" * 110)
    print("VIX VOL-TARGETING / VRP-HARVEST STANDARD-COMPATIBLE BACKTEST")
    print("Acceptance bar: >=$3K/yr live, Sharpe >= 0.8, worst-year >= -7%, 3+ of 4 windows positive")
    print("=" * 110)

    all_results = {}
    for start, end in WF_WINDOWS:
        all_results[f"{start[:4]}-{end[:4]}"] = run_window(df, start, end)

    strategies = list(next(iter(all_results.values())).keys())

    for strat in strategies:
        print(f"\n--- {strat} ---")
        print(f"{'Window':<22s} {'Trades':>7s} {'CAGR%':>8s} {'Sharpe':>7s} {'MaxDD%':>7s} {'Win%':>6s} {'WrstYr%':>8s} {'Live$/yr':>10s}")
        print("-" * 95)
        oos_metrics = []
        for win_name, win_results in all_results.items():
            m = win_results[strat]
            print(f"{win_name:<22s} {m['n_trades']:>7d} {m['cagr']:>8.2f} {m['sharpe']:>7.2f} "
                  f"{m['max_dd']:>7.2f} {m['win_rate']*100:>6.1f} {m['worst_year']:>8.2f} "
                  f"{m['income_yr']:>10.0f}")
            if win_name != "2014-2017":  # OOS windows
                oos_metrics.append(m)

        # OOS aggregate
        avg_inc = sum(m["income_yr"] for m in oos_metrics) / len(oos_metrics)
        avg_shr = sum(m["sharpe"] for m in oos_metrics) / len(oos_metrics)
        n_pos = sum(1 for m in oos_metrics if m["cagr"] > 0)
        worst = min(m["worst_year"] for m in oos_metrics)
        passes = (avg_inc >= 3000 and avg_shr >= 0.8 and n_pos >= 3 and worst >= -7.0)
        verdict = "PASS" if passes else "FAIL"
        print(f"{'OOS_AGGREGATE':<22s} {'':>7s} {'':>8s} {avg_shr:>7.2f} {'':>7s} {'':>6s} "
              f"{worst:>8.2f} {avg_inc:>10.0f}    ({n_pos}/{len(oos_metrics)} pos) -> {verdict}")

    # Cross-strategy ranking
    print("\n" + "=" * 110)
    print("CROSS-STRATEGY RANKING (by avg OOS live income/yr)")
    print("=" * 110)
    ranked = []
    for strat in strategies:
        oos = [all_results[w][strat] for w in all_results if w != "2014-2017"]
        avg_inc = sum(m["income_yr"] for m in oos) / len(oos)
        avg_shr = sum(m["sharpe"] for m in oos) / len(oos)
        n_pos = sum(1 for m in oos if m["cagr"] > 0)
        worst = min(m["worst_year"] for m in oos)
        ranked.append((strat, avg_inc, avg_shr, n_pos, worst))
    ranked.sort(key=lambda x: -x[1])
    print(f"{'Strategy':<28s} {'AvgInc$':>9s} {'AvgShr':>7s} {'#Pos':>5s} {'Worst%':>8s}  Verdict")
    print("-" * 80)
    for s, inc, shr, np_, w in ranked:
        v = "PASS" if (inc >= 3000 and shr >= 0.8 and np_ >= 3 and w >= -7.0) else "FAIL"
        print(f"{s:<28s} {inc:>9.0f} {shr:>7.2f} {np_:>5d} {w:>8.2f}  {v}")


if __name__ == "__main__":
    run_all()
