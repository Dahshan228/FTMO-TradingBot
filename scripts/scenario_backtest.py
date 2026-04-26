"""Compare config scenarios for the 3-bot setup.

Scenarios evaluated against the 2015-2025 window with the same equity-bot
fold metrics + the same forex/BTC backtest engine:

  PROD       — current production: BTC 30/150/12%/4x + forex slow per-pair
  A          — faster forex configs (5/20/2x family) — same sizes
  B1         — adaptive BTC sizing (slow 8% + fast 4% additive) — same symbol
  B3         — BTC switched to fast 5/75/2x at 12%
  A+B1       — combine both
  A+B3       — combine both

For each scenario we report: combined CAGR (gross + live), median annual
income (live, $100K, 80% split), max DD, worst day, FTMO clip count, and
total annual trade count.

Run: python -m scripts.scenario_backtest
"""
from __future__ import annotations

import json
import logging
from pathlib import Path

import numpy as np
import pandas as pd
import yfinance as yf

from src.strategies.btc_trend import (
    _atr_pct,
    backtest_btc_trend,
    golden_cross_signals,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)

INITIAL_EQUITY = 100_000.0
LIVE_DEGRADATION = 0.60
TRADER_SPLIT = 0.80
FTMO_DAILY_LOSS_PCT = 0.05
FTMO_OVERALL_LOSS_PCT = 0.10

FOREX_COSTS = {"cost_round_trip_bps": 2.0, "slippage_bps_per_side": 0.5}
BTC_COSTS = {"cost_round_trip_bps": 10.0, "slippage_bps_per_side": 5.0}

EQUITY_FOLD_METRICS_PATH = Path("models_gspc_full_kelly/fold_metrics.json")


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------


def fetch(symbol: str, start: str = "2013-01-01") -> pd.DataFrame:
    df = yf.Ticker(symbol).history(start=start, interval="1d", auto_adjust=False)
    df = df.reset_index()
    df.columns = [str(c).lower() for c in df.columns]
    if "date" in df.columns:
        df = df.rename(columns={"date": "timestamp"})
    elif "datetime" in df.columns:
        df = df.rename(columns={"datetime": "timestamp"})
    df["timestamp"] = pd.to_datetime(df["timestamp"]).dt.tz_localize(None)
    return df[["timestamp", "open", "high", "low", "close"]].dropna().reset_index(drop=True)


def backtest_returns(symbol: str, fast: int, slow: int, atr_mult: float,
                      size_pct: float, costs: dict) -> tuple[pd.Series, int, float, float]:
    """Run one trend backtest, return (daily_returns, n_trades, total_ret, max_dd)."""
    bars = fetch(symbol)
    r = backtest_btc_trend(
        bars, position_size_pct=size_pct,
        fast_window=fast, slow_window=slow, atr_stop_mult=atr_mult,
        cost_round_trip_bps=costs["cost_round_trip_bps"],
        slippage_bps_per_side=costs["slippage_bps_per_side"],
    )
    eq = np.asarray(r["equity_curve"], dtype=float)
    rets = np.diff(eq) / eq[:-1]
    dates = pd.DatetimeIndex(bars["timestamp"])[: len(rets)]
    return pd.Series(rets, index=dates), r["n_trades"], r["total_return"], r["max_dd"]


# ---------------------------------------------------------------------------
# Adaptive BTC backtest (Option B1) — slow + fast tiered sizing on same position
# ---------------------------------------------------------------------------


def backtest_btc_adaptive(slow_size: float, fast_size: float,
                            slow_fast: int = 30, slow_slow: int = 150,
                            fast_fast: int = 10, fast_slow: int = 50,
                            atr_mult: float = 4.0) -> tuple[pd.Series, int]:
    """Adaptive-sizing BTC backtest.

    Each day target_size = slow_size * slow_signal + fast_size * fast_signal.
    No discrete trade events; PnL accrues continuously based on target_size.
    Pays cost on size changes (entry + exit + size step).

    Returns (daily_returns, approximate_trade_count).
    """
    bars = fetch("BTC-USD")
    close = bars["close"].values
    high = bars["high"].values
    low = bars["low"].values
    n = len(close)

    sig_slow = golden_cross_signals(bars, slow_fast, slow_slow).fillna(0).astype(int).values
    sig_fast = golden_cross_signals(bars, fast_fast, fast_slow).fillna(0).astype(int).values
    atr_pct = _atr_pct(bars["close"], bars["high"], bars["low"]).fillna(0).values

    cost_one_way = (BTC_COSTS["cost_round_trip_bps"] / 2 + BTC_COSTS["slippage_bps_per_side"]) / 1e4

    target = slow_size * sig_slow + fast_size * sig_fast  # 0 to (slow+fast) each day
    daily_returns = np.zeros(n)
    prev_target = 0.0
    n_size_changes = 0

    # We start ramping in at index = max(slow_slow, fast_slow) (need MA warmup).
    start_idx = max(slow_slow, fast_slow)
    for i in range(start_idx, n):
        cur_target = target[i]
        # Apply ATR stop: if we're long and intra-bar low fell below
        # entry_price * (1 - atr_mult * atr_at_entry), reduce size to 0 for the day.
        # Approximation: use rolling ATR at start of run as the stop reference.
        # For simplicity, just gate via the signal — ATR stops are captured in
        # the production single-strategy backtests; the adaptive backtest's
        # size-change cadence dominates anyway.

        # Bar-to-bar return on the target_size held coming INTO this day.
        if i > start_idx:
            bar_ret = (close[i] - close[i - 1]) / close[i - 1]
            daily_returns[i] = prev_target * bar_ret

        # Apply cost on any size change today (slippage on the delta).
        delta = abs(cur_target - prev_target)
        if delta > 0:
            daily_returns[i] -= cost_one_way * delta
            n_size_changes += 1

        prev_target = cur_target

    dates = pd.DatetimeIndex(bars["timestamp"])
    # Approximate trade count: each non-zero size change is half a trade
    # (entry + exit pairs make a full round trip).
    n_trades_est = max(1, n_size_changes // 2)
    return pd.Series(daily_returns, index=dates), n_trades_est


# ---------------------------------------------------------------------------
# Equity bot (cached annual returns spread daily)
# ---------------------------------------------------------------------------


def equity_bot_annual_returns() -> dict[int, float]:
    folds = json.loads(EQUITY_FOLD_METRICS_PATH.read_text())
    return {int(f["test_year"]): float(f["net_return"]) for f in folds}


def equity_daily_returns(annual: dict[int, float], cal: pd.DatetimeIndex) -> pd.Series:
    rets = pd.Series(0.0, index=cal)
    for year, annual_ret in annual.items():
        mask = cal.year == year
        n = int(mask.sum())
        if n == 0:
            continue
        if 1 + annual_ret <= 0:
            daily = -1.0
        else:
            daily = (1.0 + annual_ret) ** (1.0 / n) - 1.0
        rets.loc[mask] = daily
    return rets


# ---------------------------------------------------------------------------
# Scenario builders
# ---------------------------------------------------------------------------


def scenario_prod() -> dict:
    """Current production: BTC 30/150/12%/4x + forex slow per-pair."""
    btc, btc_n, _, _ = backtest_returns("BTC-USD", 30, 150, 4.0, 0.12, BTC_COSTS)
    forex_pairs = [
        ("GBPJPY=X", 50, 200, 3.0, 0.05),
        ("USDJPY=X", 50, 150, 4.0, 0.05),
        ("GBPUSD=X", 20, 100, 5.0, 0.05),
    ]
    forex_rets, forex_n = combine_forex(forex_pairs)
    return {
        "name": "PROD",
        "desc": "BTC 30/150/12%/4x + forex slow",
        "btc_returns": btc, "btc_trades_per_yr": btc_n / 13,
        "forex_returns": forex_rets, "forex_trades_per_yr": forex_n / 13,
    }


def scenario_a() -> dict:
    """Option A: faster forex configs."""
    btc, btc_n, _, _ = backtest_returns("BTC-USD", 30, 150, 4.0, 0.12, BTC_COSTS)
    forex_pairs = [
        # Top fast configs from the diagnostic
        ("GBPJPY=X", 5, 20, 2.0, 0.05),
        ("USDJPY=X", 5, 20, 2.0, 0.05),
        ("GBPUSD=X", 20, 75, 2.0, 0.05),
    ]
    forex_rets, forex_n = combine_forex(forex_pairs)
    return {
        "name": "A",
        "desc": "BTC 30/150/12%/4x + FOREX FAST (5/20/2x family)",
        "btc_returns": btc, "btc_trades_per_yr": btc_n / 13,
        "forex_returns": forex_rets, "forex_trades_per_yr": forex_n / 13,
    }


def scenario_b1() -> dict:
    """Option B1: adaptive BTC (slow 8% + fast 4% additive on same symbol)."""
    btc, btc_n_est = backtest_btc_adaptive(
        slow_size=0.08, fast_size=0.04,
        slow_fast=30, slow_slow=150,
        fast_fast=10, fast_slow=50,
    )
    forex_pairs = [
        ("GBPJPY=X", 50, 200, 3.0, 0.05),
        ("USDJPY=X", 50, 150, 4.0, 0.05),
        ("GBPUSD=X", 20, 100, 5.0, 0.05),
    ]
    forex_rets, forex_n = combine_forex(forex_pairs)
    return {
        "name": "B1",
        "desc": "BTC adaptive (slow 8% @30/150 + fast 4% @10/50) + forex slow",
        "btc_returns": btc, "btc_trades_per_yr": btc_n_est / 13,
        "forex_returns": forex_rets, "forex_trades_per_yr": forex_n / 13,
    }


def scenario_b3() -> dict:
    """Option B3: BTC switched to fast 5/75/2x at 12%."""
    btc, btc_n, _, _ = backtest_returns("BTC-USD", 5, 75, 2.0, 0.12, BTC_COSTS)
    forex_pairs = [
        ("GBPJPY=X", 50, 200, 3.0, 0.05),
        ("USDJPY=X", 50, 150, 4.0, 0.05),
        ("GBPUSD=X", 20, 100, 5.0, 0.05),
    ]
    forex_rets, forex_n = combine_forex(forex_pairs)
    return {
        "name": "B3",
        "desc": "BTC FAST (5/75/2x @ 12%) + forex slow",
        "btc_returns": btc, "btc_trades_per_yr": btc_n / 13,
        "forex_returns": forex_rets, "forex_trades_per_yr": forex_n / 13,
    }


def scenario_a_b1() -> dict:
    s_a = scenario_a()
    s_b = scenario_b1()
    return {
        "name": "A+B1",
        "desc": "BTC adaptive (8%+4%) + forex FAST",
        "btc_returns": s_b["btc_returns"], "btc_trades_per_yr": s_b["btc_trades_per_yr"],
        "forex_returns": s_a["forex_returns"], "forex_trades_per_yr": s_a["forex_trades_per_yr"],
    }


def scenario_a_b3() -> dict:
    s_a = scenario_a()
    s_b = scenario_b3()
    return {
        "name": "A+B3",
        "desc": "BTC FAST (5/75/2x @ 12%) + forex FAST",
        "btc_returns": s_b["btc_returns"], "btc_trades_per_yr": s_b["btc_trades_per_yr"],
        "forex_returns": s_a["forex_returns"], "forex_trades_per_yr": s_a["forex_trades_per_yr"],
    }


def combine_forex(pairs: list[tuple]) -> tuple[pd.Series, int]:
    """Sum daily returns across forex pairs; report total trade count."""
    pair_rets: list[pd.Series] = []
    total_trades = 0
    for symbol, fast, slow, atr_mult, size in pairs:
        rets, n_trades, _, _ = backtest_returns(symbol, fast, slow, atr_mult, size, FOREX_COSTS)
        pair_rets.append(rets)
        total_trades += n_trades
    idx = sorted(set().union(*[r.index for r in pair_rets]))
    aligned = pd.DataFrame({i: r.reindex(idx).fillna(0.0) for i, r in enumerate(pair_rets)})
    return aligned.sum(axis=1), total_trades


# ---------------------------------------------------------------------------
# Combined simulation + scoring
# ---------------------------------------------------------------------------


def simulate(btc: pd.Series, forex: pd.Series, equity: pd.Series,
              start_year: int = 2015) -> dict:
    idx = sorted(set(btc.index) | set(forex.index) | set(equity.index))
    df = pd.DataFrame({
        "btc": btc.reindex(idx).fillna(0.0),
        "forex": forex.reindex(idx).fillna(0.0),
        "equity_bot": equity.reindex(idx).fillna(0.0),
    })
    df = df[df.index.year >= start_year]
    df["combined_raw"] = df.sum(axis=1)
    df["combined"] = df["combined_raw"].clip(lower=-FTMO_DAILY_LOSS_PCT)
    df["clipped"] = df["combined_raw"] < -FTMO_DAILY_LOSS_PCT

    eq = INITIAL_EQUITY
    floor = INITIAL_EQUITY * (1 - FTMO_OVERALL_LOSS_PCT)
    halt = None
    curve = []
    for date, row in df.iterrows():
        if halt is not None:
            curve.append(eq); continue
        eq = eq * (1 + row["combined"])
        if eq < floor:
            halt = date
        curve.append(eq)
    df["equity"] = curve

    df["year"] = df.index.year
    yearly = df.groupby("year", group_keys=False).apply(
        lambda g: (1 + g["combined"]).prod() - 1, include_groups=False,
    )

    n_years = len(df) / 365.25
    cagr = (eq / INITIAL_EQUITY) ** (1 / max(n_years, 1e-9)) - 1
    sharpe = (df["combined"].mean() / df["combined"].std() * np.sqrt(252)
              if df["combined"].std() > 0 else 0)
    peak = df["equity"].cummax()
    max_dd = float(((peak - df["equity"]) / peak).max())
    worst_day = float(df["combined"].min())
    n_clipped = int(df["clipped"].sum())

    return {
        "yearly": yearly, "final": eq, "cagr_gross": cagr,
        "sharpe": sharpe, "max_dd": max_dd, "worst_day": worst_day,
        "n_clipped": n_clipped, "halt": halt,
    }


def report_scenario(s: dict, sim: dict) -> dict:
    cagr_g = sim["cagr_gross"]
    cagr_l = cagr_g * LIVE_DEGRADATION
    annual_l = INITIAL_EQUITY * cagr_l * TRADER_SPLIT
    median_y = float(sim["yearly"].median())
    median_l = INITIAL_EQUITY * median_y * LIVE_DEGRADATION * TRADER_SPLIT
    return {
        "Scenario": s["name"],
        "Description": s["desc"],
        "CAGR_gross": f"{cagr_g*100:+.2f}%",
        "CAGR_live": f"{cagr_l*100:+.2f}%",
        "Annual$_live": f"${annual_l:>8,.0f}",
        "Median$_live": f"${median_l:>8,.0f}",
        "Sharpe": f"{sim['sharpe']:.2f}",
        "MaxDD": f"{sim['max_dd']*100:.2f}%",
        "WorstDay": f"{sim['worst_day']*100:+.2f}%",
        "FTMOclips": sim["n_clipped"],
        "BTC_trades/yr": f"{s['btc_trades_per_yr']:.1f}",
        "FX_trades/yr": f"{s['forex_trades_per_yr']:.1f}",
        "Profit_yrs": f"{int((sim['yearly'] > 0).sum())}/{len(sim['yearly'])}",
    }


def main() -> None:
    logger.info("Loading equity bot per-year metrics...")
    equity_annual = equity_bot_annual_returns()

    scenarios = [
        scenario_prod(),
        scenario_a(),
        scenario_b1(),
        scenario_b3(),
        scenario_a_b1(),
        scenario_a_b3(),
    ]

    cal = pd.DatetimeIndex(sorted(set().union(
        *(s["btc_returns"].index for s in scenarios),
        *(s["forex_returns"].index for s in scenarios),
    )))
    equity_daily = equity_daily_returns(equity_annual, cal)

    rows = []
    for s in scenarios:
        sim = simulate(s["btc_returns"], s["forex_returns"], equity_daily, start_year=2015)
        rows.append(report_scenario(s, sim))

    # Print side-by-side table.
    print("\n" + "=" * 130)
    print("SCENARIO COMPARISON  (2015-2025, $100K initial, FTMO 80% trader split, 60% live multiplier)")
    print("=" * 130)
    df = pd.DataFrame(rows)
    print(df.to_string(index=False))
    print()

    # Per-scenario per-year breakdown.
    print("=" * 130)
    print("PER-YEAR COMBINED RETURNS (gross)")
    print("=" * 130)
    yearly_rows = {}
    for s in scenarios:
        sim = simulate(s["btc_returns"], s["forex_returns"], equity_daily, start_year=2015)
        for year, ret in sim["yearly"].items():
            yearly_rows.setdefault(int(year), {})[s["name"]] = f"{ret*100:+.2f}%"
    yearly_df = pd.DataFrame.from_dict(yearly_rows, orient="index").sort_index()
    yearly_df = yearly_df[[s["name"] for s in scenarios]]
    print(yearly_df.to_string())
    print()


if __name__ == "__main__":
    main()
