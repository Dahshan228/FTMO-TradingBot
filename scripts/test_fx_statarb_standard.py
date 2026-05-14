"""FX statistical arbitrage research for FTMO Standard accounts.

Tests Tier-A candidate A1 from project_standard_account_plan_2026_05_13.md.

The constraint that defines "Standard-compatible": close all positions before
Friday 21:00 ET (no weekend exposure). This script enforces a hard Friday-close
on every position.

Strategy:
  For each candidate pair (A, B), we test for cointegration via Engle-Granger
  (OLS A on B, ADF test on residuals). If cointegrated, we estimate the
  hedge ratio and build a z-score series of the residual:

    spread_t = log(A_t) - beta * log(B_t)
    z_t = (spread_t - rolling_mean) / rolling_std

  Trading rules (mean-reversion on the spread):
    - Entry long-spread: z_t < -ENTRY_Z (spread is unusually low)
    - Entry short-spread: z_t > +ENTRY_Z
    - Exit: |z_t| < EXIT_Z (mean-reverted) OR z crosses zero
    - Stop: |z_t| > STOP_Z (cointegration broke)
    - HARD CLOSE every Friday's close (Standard-compatibility constraint)

Costs:
  FX majors: ~0.5-1 pip spread + 0.5 pip slippage per side. We use 2 bps
  round-trip cost + 1 bp slippage per side as a conservative estimate.

Acceptance bar (per project_standard_account_plan):
  >= $3K/yr live at $200K Standard with Sharpe >= 0.8 and 2018-equivalent
  worst year >= -7%. Live multiplier 0.6 applied to gross results.

Pairs tested (theoretically motivated, no data dredging):
  - AUDUSD vs NZDUSD: both commodity currencies, regional cointegration
  - EURUSD vs GBPUSD: both European, similar dollar exposure
  - AUDNZD vs AUDUSD/NZDUSD: triangular no-arbitrage
  - EURGBP vs EURUSD/GBPUSD: triangular no-arbitrage
  - CHFJPY vs USDJPY/USDCHF: triangular no-arbitrage
  - EURJPY vs EURUSD/USDJPY: triangular no-arbitrage
  - EURCHF: post-2015-floor mean-reversion on level (no second leg)
"""

from __future__ import annotations

import logging
import warnings
from dataclasses import dataclass

import numpy as np
import pandas as pd
import yfinance as yf
from statsmodels.tsa.stattools import adfuller, coint

warnings.filterwarnings("ignore")
logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(message)s")
logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Strategy parameters (tuned conservatively; sweep later if a pair passes)
# ---------------------------------------------------------------------------
ZSCORE_WINDOW = 60        # rolling window for z-score
ENTRY_Z = 2.0             # entry threshold
EXIT_Z = 0.5              # exit when |z| crosses below this
STOP_Z = 4.0              # exit if |z| exceeds this (cointegration broke)
LEG_SIZE_PCT = 0.05       # per-leg size as fraction of equity (so total exposure 10% per pair)
COST_BPS_PER_LEG = 1.0    # round-trip cost per leg in bps (2 bps total per pair)
SLIPPAGE_BPS_PER_LEG = 0.5

# Walk-forward windows
WF_WINDOWS = [
    ("2014-01-01", "2017-12-31"),  # in-sample baseline
    ("2018-01-01", "2020-12-31"),  # OOS Window 1 (BTC bull/bust + COVID)
    ("2021-01-01", "2023-12-31"),  # OOS Window 2 (rate hike cycle)
    ("2024-01-01", "2026-05-01"),  # OOS Window 3 (current regime)
]

# Cointegration test period (use 2010-2013 to seed beta and avoid look-ahead)
COINT_TRAIN_START = "2010-01-01"
COINT_TRAIN_END = "2013-12-31"

# Initial equity for income calc
INITIAL_EQUITY = 200_000.0
LIVE_MULT = 0.60          # backtest -> live haircut, matches main backtest
TRADER_SPLIT = 0.80       # FTMO funded trader split

# ---------------------------------------------------------------------------
# Pair definitions
# ---------------------------------------------------------------------------


@dataclass
class PairSpec:
    """A statarb pair: trade asset A vs asset B (or B as a synthetic combo)."""
    name: str
    a_symbol: str
    b_symbols: tuple[str, ...]   # 1-tuple = direct pair; 2-tuple = synthetic
    b_combine: str               # "direct", "ratio", "product"


PAIRS = [
    PairSpec("AUDUSD_vs_NZDUSD",  "AUDUSD=X", ("NZDUSD=X",), "direct"),
    PairSpec("EURUSD_vs_GBPUSD",  "EURUSD=X", ("GBPUSD=X",), "direct"),
    PairSpec("AUDNZD_vs_synth",   "AUDNZD=X", ("AUDUSD=X", "NZDUSD=X"), "ratio"),
    PairSpec("EURGBP_vs_synth",   "EURGBP=X", ("EURUSD=X", "GBPUSD=X"), "ratio"),
    PairSpec("CHFJPY_vs_synth",   "CHFJPY=X", ("USDJPY=X", "USDCHF=X"), "ratio"),
    PairSpec("EURJPY_vs_synth",   "EURJPY=X", ("EURUSD=X", "USDJPY=X"), "product"),
    PairSpec("EURCHF_level",      "EURCHF=X", (),                         "level"),
]

# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------


def fetch_close(symbol: str, start: str = "2010-01-01") -> pd.Series:
    """Fetch daily close prices, normalize to a flat Series."""
    df = yf.download(symbol, start=start, progress=False, auto_adjust=False)
    if df.empty:
        raise RuntimeError(f"No data for {symbol}")
    if "Close" in df.columns:
        s = df["Close"]
    else:
        # Multi-index columns from yfinance
        s = df[("Close", symbol)]
    s.name = symbol
    s.index = pd.DatetimeIndex(s.index).tz_localize(None)
    return s.dropna().squeeze()


def build_synthetic_b(pair: PairSpec, closes: dict[str, pd.Series]) -> pd.Series | None:
    """Build the B-side of a pair (direct, synthetic ratio, or product)."""
    if pair.b_combine == "level":
        return None
    if pair.b_combine == "direct":
        return closes[pair.b_symbols[0]]
    s1 = closes[pair.b_symbols[0]]
    s2 = closes[pair.b_symbols[1]]
    df = pd.concat([s1, s2], axis=1, join="inner").dropna()
    if pair.b_combine == "ratio":
        return (df.iloc[:, 0] / df.iloc[:, 1]).rename(f"{pair.b_symbols[0]}/{pair.b_symbols[1]}")
    if pair.b_combine == "product":
        return (df.iloc[:, 0] * df.iloc[:, 1]).rename(f"{pair.b_symbols[0]}*{pair.b_symbols[1]}")
    raise ValueError(f"Unknown combine: {pair.b_combine}")


# ---------------------------------------------------------------------------
# Cointegration & spread construction
# ---------------------------------------------------------------------------


def test_cointegration(a: pd.Series, b: pd.Series | None) -> dict:
    """Engle-Granger cointegration test.

    For "level" pairs (e.g., EURCHF), test whether the price level itself is
    stationary (ADF on raw log price); for paired pairs, test ADF on the OLS
    residual.
    """
    if b is None:
        # Level mean-reversion: ADF on log(price)
        log_a = np.log(a.dropna())
        adf_pval = adfuller(log_a, maxlag=5, autolag="AIC")[1]
        return {
            "method": "level",
            "beta": 1.0,
            "intercept": 0.0,
            "adf_pvalue": adf_pval,
            "residual_mean": float(log_a.mean()),
            "residual_std": float(log_a.std()),
        }

    # Pair-based: OLS log(a) ~ const + beta*log(b), ADF on residual
    df = pd.concat([a, b], axis=1, join="inner").dropna()
    df.columns = ["a", "b"]
    log_a = np.log(df["a"])
    log_b = np.log(df["b"])

    # statsmodels coint() runs Engle-Granger and returns ADF p-value directly
    score, pvalue, _ = coint(log_a, log_b, autolag="AIC")

    # Estimate hedge ratio via OLS
    X = np.column_stack([np.ones(len(log_b)), log_b.values])
    beta_full = np.linalg.lstsq(X, log_a.values, rcond=None)[0]
    intercept, beta = beta_full[0], beta_full[1]
    residual = log_a - (intercept + beta * log_b)

    return {
        "method": "engle_granger",
        "beta": float(beta),
        "intercept": float(intercept),
        "adf_pvalue": float(pvalue),
        "residual_mean": float(residual.mean()),
        "residual_std": float(residual.std()),
    }


def build_zscore(
    a: pd.Series,
    b: pd.Series | None,
    beta: float,
    intercept: float,
    window: int = ZSCORE_WINDOW,
) -> pd.DataFrame:
    """Compute spread + rolling z-score.

    Returns DataFrame with columns: a, b (if any), spread, z, date_index.
    """
    if b is None:
        df = pd.DataFrame({"a": a.dropna()})
        df["spread"] = np.log(df["a"])
    else:
        df = pd.concat([a, b], axis=1, join="inner").dropna()
        df.columns = ["a", "b"]
        df["spread"] = np.log(df["a"]) - (intercept + beta * np.log(df["b"]))

    df["spread_mean"] = df["spread"].rolling(window).mean()
    df["spread_std"] = df["spread"].rolling(window).std()
    df["z"] = (df["spread"] - df["spread_mean"]) / df["spread_std"]
    return df.dropna()


# ---------------------------------------------------------------------------
# Backtest
# ---------------------------------------------------------------------------


@dataclass
class TradeResult:
    entry_date: pd.Timestamp
    exit_date: pd.Timestamp
    side: str            # "long_spread" or "short_spread"
    entry_z: float
    exit_z: float
    exit_reason: str     # "mean_revert", "zero_cross", "stop", "friday_close"
    pnl_bps: float       # P&L on the spread leg in basis points (gross of cost)
    cost_bps: float


def backtest_zspread(
    df: pd.DataFrame,
    *,
    entry_z: float = ENTRY_Z,
    exit_z: float = EXIT_Z,
    stop_z: float = STOP_Z,
    cost_bps_round_trip: float = (COST_BPS_PER_LEG + SLIPPAGE_BPS_PER_LEG) * 2 * 2,
    enforce_friday_close: bool = True,
) -> tuple[list[TradeResult], pd.Series]:
    """Backtest the z-score mean-reversion strategy.

    Returns (trades, daily_pnl_bps_series).
    Daily series shows daily mark-to-market P&L for the strategy in bps of
    notional, used to compute Sharpe and max DD.
    """
    trades: list[TradeResult] = []
    pos = 0     # 0 = flat, +1 = long spread, -1 = short spread
    entry_idx = None
    entry_z_val = 0.0

    # Daily MTM tracking
    daily_pnl = pd.Series(0.0, index=df.index)
    last_spread = None

    for i, (date, row) in enumerate(df.iterrows()):
        z = row["z"]
        spread = row["spread"]
        if np.isnan(z) or np.isnan(spread):
            continue

        # MTM: change in spread from yesterday * position
        if pos != 0 and last_spread is not None:
            # Spread is in log units, multiply by 10000 for bps
            daily_pnl.iloc[i] = pos * (spread - last_spread) * 10000

        last_spread = spread

        # Standard-compatibility: hard close on Friday's close
        is_friday = date.weekday() == 4
        if pos != 0 and is_friday and enforce_friday_close:
            entry_date = df.index[entry_idx]
            entry_spread = df.iloc[entry_idx]["spread"]
            pnl = pos * (spread - entry_spread) * 10000
            trades.append(TradeResult(
                entry_date=entry_date, exit_date=date, side="long_spread" if pos > 0 else "short_spread",
                entry_z=entry_z_val, exit_z=z, exit_reason="friday_close",
                pnl_bps=pnl, cost_bps=cost_bps_round_trip,
            ))
            pos = 0
            entry_idx = None
            continue

        # Stop: cointegration broke
        if pos != 0 and abs(z) > stop_z:
            entry_date = df.index[entry_idx]
            entry_spread = df.iloc[entry_idx]["spread"]
            pnl = pos * (spread - entry_spread) * 10000
            trades.append(TradeResult(
                entry_date=entry_date, exit_date=date, side="long_spread" if pos > 0 else "short_spread",
                entry_z=entry_z_val, exit_z=z, exit_reason="stop",
                pnl_bps=pnl, cost_bps=cost_bps_round_trip,
            ))
            pos = 0
            entry_idx = None
            continue

        # Exit: mean-reverted
        if pos != 0 and abs(z) < exit_z:
            entry_date = df.index[entry_idx]
            entry_spread = df.iloc[entry_idx]["spread"]
            pnl = pos * (spread - entry_spread) * 10000
            trades.append(TradeResult(
                entry_date=entry_date, exit_date=date, side="long_spread" if pos > 0 else "short_spread",
                entry_z=entry_z_val, exit_z=z, exit_reason="mean_revert",
                pnl_bps=pnl, cost_bps=cost_bps_round_trip,
            ))
            pos = 0
            entry_idx = None
            continue

        # Exit: zero cross (took back to mean)
        if pos > 0 and z > 0:
            entry_date = df.index[entry_idx]
            entry_spread = df.iloc[entry_idx]["spread"]
            pnl = pos * (spread - entry_spread) * 10000
            trades.append(TradeResult(
                entry_date=entry_date, exit_date=date, side="long_spread",
                entry_z=entry_z_val, exit_z=z, exit_reason="zero_cross",
                pnl_bps=pnl, cost_bps=cost_bps_round_trip,
            ))
            pos = 0
            entry_idx = None
            continue
        if pos < 0 and z < 0:
            entry_date = df.index[entry_idx]
            entry_spread = df.iloc[entry_idx]["spread"]
            pnl = pos * (spread - entry_spread) * 10000
            trades.append(TradeResult(
                entry_date=entry_date, exit_date=date, side="short_spread",
                entry_z=entry_z_val, exit_z=z, exit_reason="zero_cross",
                pnl_bps=pnl, cost_bps=cost_bps_round_trip,
            ))
            pos = 0
            entry_idx = None
            continue

        # Entry: spread far from mean
        if pos == 0:
            # Don't enter on Friday — would close immediately
            if is_friday and enforce_friday_close:
                continue
            if z < -entry_z:
                pos = 1
                entry_idx = i
                entry_z_val = z
            elif z > entry_z:
                pos = -1
                entry_idx = i
                entry_z_val = z

    # If still open at end, force close
    if pos != 0 and entry_idx is not None:
        last_date = df.index[-1]
        entry_date = df.index[entry_idx]
        entry_spread = df.iloc[entry_idx]["spread"]
        pnl = pos * (df.iloc[-1]["spread"] - entry_spread) * 10000
        trades.append(TradeResult(
            entry_date=entry_date, exit_date=last_date,
            side="long_spread" if pos > 0 else "short_spread",
            entry_z=entry_z_val, exit_z=df.iloc[-1]["z"], exit_reason="end_of_data",
            pnl_bps=pnl, cost_bps=cost_bps_round_trip,
        ))

    return trades, daily_pnl


def compute_metrics(
    trades: list[TradeResult],
    daily_pnl_bps: pd.Series,
    leg_size_pct: float = LEG_SIZE_PCT,
) -> dict:
    """Aggregate backtest metrics.

    leg_size_pct is the per-leg notional fraction of equity, so a 1bp move
    in the spread translates to 1bp * 2*leg_size_pct of equity P&L (both
    legs sized equally).
    """
    if not trades:
        return {
            "n_trades": 0, "gross_pct": 0.0, "net_pct": 0.0,
            "win_rate": 0.0, "sharpe": 0.0, "max_dd_pct": 0.0,
            "income_per_yr_at_200k_live": 0.0,
        }

    # Per-trade net pnl in bps after costs
    pnl_net_bps = [t.pnl_bps - t.cost_bps for t in trades]
    win_rate = sum(1 for p in pnl_net_bps if p > 0) / len(pnl_net_bps)

    # Convert daily MTM bps to daily equity returns
    notional_factor = 2 * leg_size_pct  # both legs sized leg_size_pct
    daily_ret_pct = daily_pnl_bps / 10000 * notional_factor

    # Subtract cost on each trade exit day
    cost_series = pd.Series(0.0, index=daily_pnl_bps.index)
    for t in trades:
        if t.exit_date in cost_series.index:
            cost_series.loc[t.exit_date] -= t.cost_bps / 10000 * notional_factor

    daily_ret_pct = daily_ret_pct + cost_series

    # Aggregate
    cum_eq = (1 + daily_ret_pct).cumprod()
    if len(cum_eq) < 2:
        return {"n_trades": len(trades), "gross_pct": 0.0, "net_pct": 0.0,
                "win_rate": win_rate, "sharpe": 0.0, "max_dd_pct": 0.0,
                "income_per_yr_at_200k_live": 0.0}

    years = (daily_pnl_bps.index[-1] - daily_pnl_bps.index[0]).days / 365.25
    if years <= 0:
        years = 0.001
    cagr_pct = (cum_eq.iloc[-1] ** (1 / years) - 1) * 100
    sharpe = daily_ret_pct.mean() / daily_ret_pct.std() * np.sqrt(252) if daily_ret_pct.std() > 0 else 0
    rolling_max = cum_eq.cummax()
    drawdown = (cum_eq - rolling_max) / rolling_max
    max_dd_pct = abs(drawdown.min()) * 100

    # Live income at $200K with 60% mult and 80% trader split
    income_per_yr_gross = INITIAL_EQUITY * cagr_pct / 100
    income_per_yr_live = income_per_yr_gross * LIVE_MULT * TRADER_SPLIT

    return {
        "n_trades": len(trades),
        "gross_pct": float(cagr_pct),
        "net_pct": float(cagr_pct),
        "win_rate": float(win_rate),
        "sharpe": float(sharpe),
        "max_dd_pct": float(max_dd_pct),
        "income_per_yr_at_200k_live": float(income_per_yr_live),
    }


# ---------------------------------------------------------------------------
# Walk-forward
# ---------------------------------------------------------------------------


def run_pair(pair: PairSpec, closes: dict[str, pd.Series]) -> dict:
    """Test one pair: cointegration on training window, then walk-forward backtest."""
    a = closes[pair.a_symbol]
    b = build_synthetic_b(pair, closes)

    # Cointegration test on training window
    a_train = a[(a.index >= COINT_TRAIN_START) & (a.index <= COINT_TRAIN_END)]
    if b is not None:
        b_train = b[(b.index >= COINT_TRAIN_START) & (b.index <= COINT_TRAIN_END)]
        coint_result = test_cointegration(a_train, b_train)
    else:
        coint_result = test_cointegration(a_train, None)

    # Per-window backtest using the trained beta
    window_results = []
    for start, end in WF_WINDOWS:
        a_test = a[(a.index >= start) & (a.index <= end)]
        if b is not None:
            b_test = b[(b.index >= start) & (b.index <= end)]
            df = build_zscore(a_test, b_test, coint_result["beta"], coint_result["intercept"])
        else:
            df = build_zscore(a_test, None, 0.0, 0.0)

        trades, daily_pnl = backtest_zspread(df)
        metrics = compute_metrics(trades, daily_pnl)
        metrics["window"] = f"{start[:7]}_to_{end[:7]}"
        window_results.append(metrics)

    return {
        "pair": pair.name,
        "coint_pvalue": coint_result["adf_pvalue"],
        "beta": coint_result["beta"],
        "windows": window_results,
    }


def run_all() -> None:
    logger.info("Fetching FX data (16 years daily)...")
    needed_symbols = set()
    for p in PAIRS:
        needed_symbols.add(p.a_symbol)
        for s in p.b_symbols:
            needed_symbols.add(s)
    closes = {sym: fetch_close(sym) for sym in sorted(needed_symbols)}
    logger.info("Fetched %d symbols", len(closes))

    print("\n" + "=" * 100)
    print("FX STATARB STANDARD-COMPATIBLE BACKTEST")
    print("Acceptance bar: >=$3K/yr live at $200K, Sharpe >= 0.8, 3+ of 4 windows positive")
    print("=" * 100)

    pair_results = []
    for pair in PAIRS:
        try:
            result = run_pair(pair, closes)
            pair_results.append(result)
        except Exception as exc:
            logger.error("%s failed: %s", pair.name, exc)
            continue

    # Per-pair summary
    print(f"\n{'Pair':25s} {'Coint p':>9s} {'Beta':>7s} | {'Window':<22s} {'Trades':>7s} {'CAGR%':>7s} {'Sharpe':>7s} {'MaxDD%':>7s} {'Live$/yr':>10s}")
    print("-" * 120)
    for r in pair_results:
        first = True
        for w in r["windows"]:
            if first:
                p_str = r["pair"]
                cp = f"{r['coint_pvalue']:.4f}"
                bt = f"{r['beta']:.3f}"
                first = False
            else:
                p_str = ""
                cp = ""
                bt = ""
            print(f"{p_str:25s} {cp:>9s} {bt:>7s} | {w['window']:<22s} {w['n_trades']:>7d} "
                  f"{w['gross_pct']:>7.2f} {w['sharpe']:>7.2f} {w['max_dd_pct']:>7.2f} "
                  f"{w['income_per_yr_at_200k_live']:>10.0f}")
        # Aggregate across windows
        oos_windows = r["windows"][1:]  # skip in-sample
        n_pos = sum(1 for w in oos_windows if w["gross_pct"] > 0)
        avg_income = sum(w["income_per_yr_at_200k_live"] for w in oos_windows) / max(1, len(oos_windows))
        avg_sharpe = sum(w["sharpe"] for w in oos_windows) / max(1, len(oos_windows))
        worst = min(w["gross_pct"] for w in oos_windows)
        print(f"{'':25s} {'':>9s} {'':>7s} | {'  OOS AGGREGATE':<22s} {'':>7s} "
              f"{'':>7s} {avg_sharpe:>7.2f} {abs(worst):>7.2f} {avg_income:>10.0f} "
              f"  ({n_pos}/{len(oos_windows)} pos)")

        # Decision against bar
        passes = (
            avg_income >= 3000
            and avg_sharpe >= 0.8
            and n_pos >= 3
            and worst >= -7.0
        )
        verdict = "PASS" if passes else "FAIL"
        print(f"{'':25s} {'':>9s} {'':>7s} | {'  -> '+verdict:<22s}\n")

    # Final ranking
    print("\n" + "=" * 100)
    print("FINAL RANKING (by avg OOS live income/yr)")
    print("=" * 100)
    ranked = []
    for r in pair_results:
        oos = r["windows"][1:]
        avg_income = sum(w["income_per_yr_at_200k_live"] for w in oos) / max(1, len(oos))
        avg_sharpe = sum(w["sharpe"] for w in oos) / max(1, len(oos))
        n_pos = sum(1 for w in oos if w["gross_pct"] > 0)
        worst = min(w["gross_pct"] for w in oos)
        ranked.append((r["pair"], r["coint_pvalue"], avg_income, avg_sharpe, n_pos, worst))
    ranked.sort(key=lambda x: -x[2])
    print(f"{'Pair':25s} {'CointP':>8s} {'AvgInc':>9s} {'AvgShr':>7s} {'#Pos':>5s} {'Worst%':>8s}  Verdict")
    print("-" * 90)
    for p, cp, inc, shr, np_, w in ranked:
        v = "PASS" if (inc >= 3000 and shr >= 0.8 and np_ >= 3 and w >= -7.0) else "FAIL"
        print(f"{p:25s} {cp:>8.4f} {inc:>9.0f} {shr:>7.2f} {np_:>5d} {w:>8.2f}  {v}")


if __name__ == "__main__":
    run_all()
