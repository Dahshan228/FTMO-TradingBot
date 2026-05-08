"""Cross-bot signal modulation test.

Hypothesis: BTC and US equities share macro regime exposure (both ride
risk-on cycles, both struggle in equity bear markets). The equity bot's
LightGBM signal score in [-1, +1] is a forward-looking probability proxy
of UP/DOWN/FLAT for ^GSPC. Conditioning BTC sizing on that signal could
either lift bull-year capture (size up when stocks bullish) or trim
tail-risk in bear regimes (size down when stocks bearish).

Modes:
  baseline      : constant 15% BTC sizing (matches production FX_DBL_BTC15)
  conservative  : 18 / 15 / 12 by signal band (>+0.20 / mid / <-0.20),
                  crisis blocks BTC entirely
  aggressive    : 20 / 15 / 10 by signal band (wider tails),
                  crisis blocks BTC entirely
  block_on_bear : 15% default, BLOCK BTC entries when equity signal < -0.10

BTC config: 30/150 MA + 4x ATR (per task brief, NOT current 5/75/2x prod).
Cost model: 10 bps RT + 5 bps slip/side, FTMO swap -0.060%/day (triple Wed).

Run: python -m scripts.test_cross_bot_signal
"""
from __future__ import annotations

import json
import logging
from collections import defaultdict
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
import yfinance as yf

from src.config import load_config
from src.data.database import Database
from src.features.engine import compute_features
from src.features.labels import generate_labels
from src.features.regime import classify
from src.model.predict import signal_score_from_proba
from src.model.run_training import _simple_atr
from src.model.train import walk_forward_splits

logging.basicConfig(level=logging.WARNING, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)
logging.getLogger("src.features.regime").setLevel(logging.ERROR)

INITIAL_EQUITY = 100_000.0
LIVE_DEGRADATION = 0.60
TRADER_SPLIT = 0.80

PRODUCTION_DIR = Path("models_gspc_full_kelly")

# Per-task brief: 30/150 MA + 4x ATR (slow trend), not the current 5/75/2x.
BTC_FAST_MA = 30
BTC_SLOW_MA = 150
BTC_ATR_MULT = 4.0
BTC_ATR_WINDOW = 14
BTC_BASE_SIZE = 0.15

# Cost / friction model (matches scripts/test_btc_pyramiding.py production model)
COST_ROUND_TRIP_BPS = 10.0
SLIPPAGE_BPS_PER_SIDE = 5.0
COST_ONE_WAY = (COST_ROUND_TRIP_BPS / 2 + SLIPPAGE_BPS_PER_SIDE) / 1e4
SWAP_PCT_PER_DAY = 0.00084  # weekly avg with triple-Wednesday rollover

# Signal score band thresholds (task spec)
HIGH_BAND = 0.20
LOW_BAND = -0.20
BEAR_BLOCK_THRESHOLD = -0.10

# Per-mode sizing rule. Returns size given signal score and regime.
# crisis is checked separately at the call site so each mode's response to
# crisis can vary (baseline ignores; conservative/aggressive block; block_on_bear
# ignores regime since it gates on signal directly).
MODE_NAMES = ("baseline", "conservative", "aggressive", "block_on_bear")


def mode_size(mode: str, signal: float, regime: str | None) -> float:
    """Return BTC size_pct (0 = blocked) for a given mode + state."""
    if mode == "baseline":
        return BTC_BASE_SIZE
    if mode == "conservative":
        if regime == "crisis":
            return 0.0
        if signal > HIGH_BAND:
            return 0.18
        if signal < LOW_BAND:
            return 0.12
        return 0.15
    if mode == "aggressive":
        if regime == "crisis":
            return 0.0
        if signal > HIGH_BAND:
            return 0.20
        if signal < LOW_BAND:
            return 0.10
        return 0.15
    if mode == "block_on_bear":
        if signal < BEAR_BLOCK_THRESHOLD:
            return 0.0
        return BTC_BASE_SIZE
    raise ValueError(f"unknown mode: {mode}")


# --- Data loading (mirrors refresh_metrics_with_regime.py) ---


def _load_inputs(config: dict, primary_symbol: str = "^GSPC"):
    """Load equity bars + features + labels + ATR + regime-input series.

    Returns (features_df, labels, ohlc_df, atr_series).
    """
    db = Database(config["data"]["db_path"])
    tickers = list(config["data"]["tickers"])
    if primary_symbol not in tickers:
        tickers.insert(0, primary_symbol)
    bars = {t: db.get_bars(t) for t in tickers}
    db.close()

    features_bars = dict(bars)
    if primary_symbol != "SPY":
        features_bars["SPY"] = bars[primary_symbol]
    features_df = compute_features(features_bars)
    spy_bars = bars[primary_symbol]
    labels = generate_labels(
        spy_bars,
        lookahead=config["model"]["lookahead_bars"],
        flat_zone_bps=config["model"]["flat_zone_bps"],
        ex_dividend_dates=[],
    )

    ohlc_df = spy_bars.reset_index(drop=True)[
        ["timestamp", "open", "high", "low", "close", "volume"]
    ]
    atr = _simple_atr(spy_bars, window=14).reset_index(drop=True)

    vix_df = bars["^VIX"][["timestamp", "close"]].rename(columns={"close": "vix_close"})
    ohlc_df = ohlc_df.merge(vix_df, on="timestamp", how="left")
    ohlc_df["vix_close"] = ohlc_df["vix_close"].ffill()

    n = min(len(features_df), len(labels), len(ohlc_df), len(atr))
    features_df = features_df.iloc[:n].reset_index(drop=True)
    labels = labels.iloc[:n].reset_index(drop=True)
    ohlc_df = ohlc_df.iloc[:n].reset_index(drop=True)
    atr = atr.iloc[:n].reset_index(drop=True)

    valid = (
        features_df.drop(columns=["timestamp"]).notna().all(axis=1)
        & labels.notna()
        & atr.notna()
    )
    features_df = features_df.loc[valid].reset_index(drop=True)
    labels = labels.loc[valid].reset_index(drop=True)
    ohlc_df = ohlc_df.loc[valid].reset_index(drop=True)
    atr = atr.loc[valid].reset_index(drop=True)
    return features_df, labels, ohlc_df, atr


def _build_regime_series(ohlc_df: pd.DataFrame) -> pd.Series:
    close = ohlc_df["close"].astype(float).to_numpy()
    vix_close = ohlc_df["vix_close"].astype(float).to_numpy()
    sma200 = pd.Series(close).rolling(200, min_periods=200).mean().to_numpy()
    n = len(close)
    out = np.empty(n, dtype=object)
    for i in range(n):
        v = vix_close[i] if not np.isnan(vix_close[i]) else 0.0
        s = sma200[i] if not np.isnan(sma200[i]) else 0.0
        out[i] = classify(vix=float(v), close=float(close[i]), sma200=float(s)).regime
    return pd.Series(out)


def _build_equity_signal_table(config: dict) -> pd.DataFrame:
    """Per-fold OOS signal scores assembled into a single (date, signal, regime) table.

    Uses the same per-fold booster pattern as refresh_metrics_with_regime.py.
    Each fold's OOS test year contributes its predictions; concatenated over
    13 yearly folds 2013-2025 we get one signal score per equity trading day
    in that window.
    """
    features_df, labels, ohlc_df, atr_eq = _load_inputs(config)
    regimes_full = _build_regime_series(ohlc_df)

    stride = int(config.get("model", {}).get("walk_forward_stride", 1))
    folds = walk_forward_splits(features_df, labels, stride=stride)
    feature_cols = [c for c in features_df.columns if c != "timestamp"]
    ts = pd.to_datetime(features_df["timestamp"])
    valid_labels = labels.notna()

    rows = []
    for i, fold in enumerate(folds):
        booster_path = PRODUCTION_DIR / f"fold_{i+1}.lgb"
        booster = lgb.Booster(model_file=str(booster_path))
        proba = booster.predict(fold["X_test"][feature_cols])
        signals = np.array([signal_score_from_proba(row) for row in proba])

        test_mask = (ts.dt.year == fold["test_year"]) & valid_labels
        test_dates = ts.loc[test_mask].reset_index(drop=True)
        test_regimes = regimes_full.loc[test_mask].reset_index(drop=True)
        n_rows = min(len(test_dates), len(signals))
        for k in range(n_rows):
            rows.append({
                "date": pd.Timestamp(test_dates.iloc[k]).normalize(),
                "signal": float(signals[k]),
                "regime": str(test_regimes.iloc[k]),
                "year": int(fold["test_year"]),
            })

    df = pd.DataFrame(rows).drop_duplicates(subset=["date"]).sort_values("date").reset_index(drop=True)
    return df


def _fetch_btc_bars(start: str = "2013-01-01") -> pd.DataFrame:
    df = yf.Ticker("BTC-USD").history(start=start, interval="1d", auto_adjust=False)
    if df is None or len(df) == 0:
        raise RuntimeError("yfinance returned empty BTC-USD")
    df = df.reset_index()
    df.columns = [str(c).lower() for c in df.columns]
    if "date" in df.columns:
        df = df.rename(columns={"date": "timestamp"})
    elif "datetime" in df.columns:
        df = df.rename(columns={"datetime": "timestamp"})
    df["timestamp"] = pd.to_datetime(df["timestamp"]).dt.tz_localize(None).dt.normalize()
    return df[["timestamp", "open", "high", "low", "close"]].dropna().reset_index(drop=True)


def _atr_pct(close: pd.Series, high: pd.Series, low: pd.Series, window: int) -> pd.Series:
    prev = close.shift(1)
    tr = pd.concat([high - low, (high - prev).abs(), (low - prev).abs()], axis=1).max(axis=1)
    return tr.rolling(window=window, min_periods=window).mean() / close


def _golden_cross(close: pd.Series, fast: int, slow: int) -> pd.Series:
    f = close.rolling(fast).mean()
    s = close.rolling(slow).mean()
    sig = (f > s).astype(float)
    sig.iloc[: slow - 1] = np.nan
    return sig


# --- BTC backtest with per-mode signal-conditional sizing ---


def backtest_btc_with_signal(
    bars: pd.DataFrame,
    equity_table: pd.DataFrame,
    mode: str,
) -> dict:
    """BTC trend backtest with per-entry sizing chosen by mode rule.

    For each new entry (golden cross while flat) we look up the most recent
    equity signal score and regime label from ``equity_table`` (forward-fill
    at most a few days for weekend/holiday gaps so a Monday equity signal
    sets sizing for a BTC entry on Sat/Sun in rare yfinance day-misalign
    edge cases). The size is held constant for the duration of the trade.
    """
    bars = bars.reset_index(drop=True)
    n = len(bars)
    close = bars["close"].values
    high = bars["high"].values
    low = bars["low"].values
    timestamps = pd.to_datetime(bars["timestamp"]).dt.normalize()

    sig_series = _golden_cross(bars["close"], BTC_FAST_MA, BTC_SLOW_MA).values
    atr = _atr_pct(bars["close"], bars["high"], bars["low"], BTC_ATR_WINDOW).values

    # Reindex equity-signal table to BTC dates with forward-fill (limit 7 days
    # to avoid leaking 2012 equity stale state into an entry deep into 2013).
    eq_indexed = equity_table.set_index("date")
    eq_aligned = eq_indexed.reindex(timestamps, method="ffill", limit=7)
    sig_at_date = eq_aligned["signal"].values
    regime_at_date = eq_aligned["regime"].values

    pos = 0
    entry_price = 0.0
    entry_idx = 0
    entry_size = 0.0
    entry_signal = np.nan
    equity = [1.0]
    trades: list[dict] = []
    daily_returns: list[float] = []

    for i in range(BTC_SLOW_MA, n):
        new_sig = sig_series[i] if not np.isnan(sig_series[i]) else 0
        prev_close = close[i - 1]
        cur_close = close[i]

        if pos == 0:
            equity.append(equity[-1])
            daily_returns.append(0.0)
            if new_sig == 1:
                # Look up equity signal+regime at this date for sizing decision
                cur_signal = sig_at_date[i]
                cur_regime = regime_at_date[i]
                if pd.isna(cur_signal):
                    # No equity signal available (BTC bar before equity OOS
                    # window starts) — fall back to baseline sizing so the
                    # series stays comparable in early years.
                    cur_signal_safe = 0.0
                    cur_regime_safe = None
                else:
                    cur_signal_safe = float(cur_signal)
                    cur_regime_safe = (
                        str(cur_regime) if not pd.isna(cur_regime) else None
                    )
                size = mode_size(mode, cur_signal_safe, cur_regime_safe)
                if size <= 0:
                    continue
                pos = 1
                entry_price = cur_close
                entry_idx = i
                entry_size = size
                entry_signal = cur_signal_safe
                # Pay entry cost
                equity[-1] *= (1 - COST_ONE_WAY * size)
                daily_returns[-1] = -COST_ONE_WAY * size
        else:
            stop_price = entry_price * (1 - BTC_ATR_MULT * atr[entry_idx])
            if low[i] < stop_price:
                marginal_ret = (stop_price - prev_close) / prev_close
                eq_change = (
                    marginal_ret * entry_size
                    - COST_ONE_WAY * entry_size
                    - SWAP_PCT_PER_DAY * entry_size
                )
                equity.append(equity[-1] * (1 + eq_change))
                daily_returns.append(eq_change)
                trades.append({
                    "entry_idx": entry_idx, "exit_idx": i,
                    "entry_price": entry_price, "exit_price": stop_price,
                    "pnl_pct": (stop_price - entry_price) / entry_price,
                    "size": entry_size, "entry_signal": entry_signal,
                    "exit_reason": "stop",
                    "entry_date": timestamps.iloc[entry_idx],
                    "exit_date": timestamps.iloc[i],
                })
                pos = 0
            elif new_sig == 0:
                marginal_ret = (cur_close - prev_close) / prev_close
                eq_change = (
                    marginal_ret * entry_size
                    - COST_ONE_WAY * entry_size
                    - SWAP_PCT_PER_DAY * entry_size
                )
                equity.append(equity[-1] * (1 + eq_change))
                daily_returns.append(eq_change)
                trades.append({
                    "entry_idx": entry_idx, "exit_idx": i,
                    "entry_price": entry_price, "exit_price": cur_close,
                    "pnl_pct": (cur_close - entry_price) / entry_price,
                    "size": entry_size, "entry_signal": entry_signal,
                    "exit_reason": "death_cross",
                    "entry_date": timestamps.iloc[entry_idx],
                    "exit_date": timestamps.iloc[i],
                })
                pos = 0
            else:
                daily_ret = (cur_close - prev_close) / prev_close
                eq_change = daily_ret * entry_size - SWAP_PCT_PER_DAY * entry_size
                equity.append(equity[-1] * (1 + eq_change))
                daily_returns.append(eq_change)

    eq_arr = np.array(equity)
    n_days = len(eq_arr)
    n_years = max(n_days / 365.25, 1e-9)
    cagr = eq_arr[-1] ** (1 / n_years) - 1 if eq_arr[-1] > 0 else -1.0
    rets_arr = np.array(daily_returns) if daily_returns else np.array([0.0])
    sharpe = (
        rets_arr.mean() / rets_arr.std() * np.sqrt(365.25)
        if rets_arr.std() > 0
        else 0.0
    )
    peak = np.maximum.accumulate(eq_arr)
    max_dd = float(((peak - eq_arr) / peak).max())

    # Per-year compounded return tied to BTC trading dates
    bt_dates = timestamps.iloc[BTC_SLOW_MA:].reset_index(drop=True)
    bt_dates = bt_dates.iloc[: len(rets_arr)].reset_index(drop=True)
    yearly_rets: dict[int, float] = {}
    if len(bt_dates) > 0 and len(rets_arr) >= len(bt_dates):
        rets_aligned = rets_arr[: len(bt_dates)]
        ydf = pd.DataFrame({"date": bt_dates, "ret": rets_aligned})
        ydf["year"] = ydf["date"].dt.year
        for y, g in ydf.groupby("year"):
            yearly_rets[int(y)] = float((1.0 + g["ret"]).prod() - 1.0)

    return {
        "trades": trades,
        "equity_curve": eq_arr,
        "daily_returns": rets_arr,
        "cagr": float(cagr),
        "sharpe": float(sharpe),
        "max_dd": float(max_dd),
        "n_trades": len(trades),
        "yearly_returns": yearly_rets,
        "n_days": n_days,
        "wins": sum(1 for t in trades if t["pnl_pct"] > 0),
        "losses": sum(1 for t in trades if t["pnl_pct"] < 0),
    }


def _live_income(cagr: float) -> float:
    return cagr * INITIAL_EQUITY * LIVE_DEGRADATION * TRADER_SPLIT


def _correlation_signal_to_pnl(trades: list[dict]) -> tuple[float, float, int]:
    """Pearson correlation between equity_signal at entry and trade pnl_pct.

    Excludes trades with NaN entry_signal (pre-OOS warm-up) and any baseline
    mode where size is not signal-dependent (we still report the corr because
    the trade outcomes themselves are unchanged across modes' signal records,
    but it's most meaningful in baseline since baseline doesn't filter trades).
    """
    pairs = [(t["entry_signal"], t["pnl_pct"]) for t in trades
             if not pd.isna(t.get("entry_signal", np.nan))]
    if len(pairs) < 3:
        return float("nan"), float("nan"), 0
    sigs = np.array([p[0] for p in pairs])
    pnls = np.array([p[1] for p in pairs])
    if sigs.std() == 0 or pnls.std() == 0:
        return 0.0, 0.0, len(pairs)
    pearson = float(np.corrcoef(sigs, pnls)[0, 1])
    # Spearman via ranks for robustness to outliers (BTC has fat tails)
    sig_ranks = pd.Series(sigs).rank().to_numpy()
    pnl_ranks = pd.Series(pnls).rank().to_numpy()
    spearman = float(np.corrcoef(sig_ranks, pnl_ranks)[0, 1])
    return pearson, spearman, len(pairs)


def main() -> None:
    config = load_config()

    print("Loading equity features + per-fold boosters and computing OOS signals...")
    eq_table = _build_equity_signal_table(config)
    print(f"  Equity signal table: {len(eq_table)} bars from "
          f"{eq_table['date'].min().date()} to {eq_table['date'].max().date()}")
    print(f"  Signal stats: mean={eq_table['signal'].mean():+.3f}, "
          f"std={eq_table['signal'].std():.3f}, "
          f"min={eq_table['signal'].min():+.3f}, max={eq_table['signal'].max():+.3f}")
    band_high = (eq_table["signal"] > HIGH_BAND).sum()
    band_low = (eq_table["signal"] < LOW_BAND).sum()
    band_mid = len(eq_table) - band_high - band_low
    crisis_n = (eq_table["regime"] == "crisis").sum()
    print(f"  Bands: >+0.20 = {band_high} ({band_high/len(eq_table):.1%}), "
          f"mid = {band_mid} ({band_mid/len(eq_table):.1%}), "
          f"<-0.20 = {band_low} ({band_low/len(eq_table):.1%}), "
          f"crisis = {crisis_n} ({crisis_n/len(eq_table):.1%})")

    print("Fetching BTC daily bars...")
    btc_bars = _fetch_btc_bars(start="2013-01-01")
    print(f"  BTC bars: {len(btc_bars)} days from "
          f"{btc_bars['timestamp'].min().date()} to {btc_bars['timestamp'].max().date()}")

    results: dict[str, dict] = {}
    for mode in MODE_NAMES:
        results[mode] = backtest_btc_with_signal(btc_bars, eq_table, mode)

    # ---- Aggregate comparison ----
    print()
    print("=" * 96)
    print("AGGREGATE COMPARISON  (BTC 30/150/4x, 2013-present, full-window)")
    print(f"  Cost: {COST_ROUND_TRIP_BPS:.0f} bps RT + {SLIPPAGE_BPS_PER_SIDE:.0f} bps slip/side, "
          f"swap -{SWAP_PCT_PER_DAY*100:.4f}%/day (triple Wed avg)")
    print("=" * 96)
    print(f"  {'mode':<16} {'CAGR':>8} {'Sharpe':>7} {'maxDD':>7} {'trades':>7} "
          f"{'wins':>5} {'live $/yr':>11}")
    print("-" * 96)
    for mode in MODE_NAMES:
        r = results[mode]
        live = _live_income(r["cagr"])
        print(f"  {mode:<16} {r['cagr']*100:>7.2f}% {r['sharpe']:>7.2f} "
              f"{r['max_dd']*100:>6.2f}% {r['n_trades']:>7d} "
              f"{r['wins']:>5d} {live:>10,.0f}")
    print("=" * 96)

    # ---- Per-year contribution table ----
    print()
    print("PER-YEAR BTC CONTRIBUTION  (% net return, signed)")
    print(f"  {'year':<6} " + "".join(f"{m:>16}" for m in MODE_NAMES))
    print("-" * 96)
    all_years = sorted(set().union(*[set(r["yearly_returns"].keys()) for r in results.values()]))
    for y in all_years:
        row = f"  {y:<6} "
        for mode in MODE_NAMES:
            yr = results[mode]["yearly_returns"].get(y, 0.0)
            row += f"{yr*100:>+15.2f}%"
        print(row)

    # ---- Focus year subset (BTC bull / chop years per task) ----
    focus_years = (2017, 2018, 2020, 2022, 2023)
    print()
    print(f"FOCUS YEARS {focus_years} (BTC bull/chop highlights)")
    print(f"  {'year':<6} " + "".join(f"{m:>16}" for m in MODE_NAMES))
    print("-" * 96)
    for y in focus_years:
        if y not in all_years:
            continue
        row = f"  {y:<6} "
        for mode in MODE_NAMES:
            yr = results[mode]["yearly_returns"].get(y, 0.0)
            row += f"{yr*100:>+15.2f}%"
        print(row)

    # ---- Worst-year analysis ----
    print()
    print("WORST-YEAR ANALYSIS")
    print(f"  {'mode':<16} {'worst yr':>10} {'worst ret':>11} {'best yr':>9} {'best ret':>10}")
    print("-" * 96)
    for mode in MODE_NAMES:
        yrets = results[mode]["yearly_returns"]
        if not yrets:
            continue
        worst_y = min(yrets, key=yrets.get)
        best_y = max(yrets, key=yrets.get)
        print(f"  {mode:<16} {worst_y:>10d} {yrets[worst_y]*100:>+10.2f}%  "
              f"{best_y:>8d} {yrets[best_y]*100:>+9.2f}%")

    # ---- Correlation: equity signal at entry vs trade outcome ----
    print()
    print("=" * 96)
    print("HYPOTHESIS META-TEST: equity LightGBM signal predicts BTC trade pnl?")
    print("=" * 96)
    print(f"  {'mode':<16} {'n trades':>9} {'Pearson r':>10} {'Spearman':>10}  interpretation")
    print("-" * 96)
    for mode in MODE_NAMES:
        pearson, spearman, n = _correlation_signal_to_pnl(results[mode]["trades"])
        if n == 0:
            print(f"  {mode:<16} {n:>9d}        n/a        n/a   no signal-tagged trades")
            continue
        # Interpretation thresholds: |r| < 0.10 noise, < 0.20 weak, >= 0.20 meaningful
        abs_p = abs(pearson) if pearson == pearson else 0.0
        if abs_p < 0.10:
            tag = "NOISE — no predictive value"
        elif abs_p < 0.20:
            tag = "weak (consistent with noise at small n)"
        else:
            tag = "meaningful signal-to-outcome link"
        sign = "+" if pearson > 0 else "-"
        print(f"  {mode:<16} {n:>9d} {pearson:>+10.3f} {spearman:>+10.3f}  {tag} ({sign})")

    # ---- Verdict ----
    print()
    print("=" * 96)
    print("VERDICT")
    print("  criteria for 'beats baseline':")
    print("    A. live $/yr improvement >= $1,000")
    print("    B. max DD does not increase by more than 0.5pp")
    print("    C. signal-to-outcome Pearson |r| >= 0.10 (basic predictive validity)")
    print("=" * 96)
    base = results["baseline"]
    base_live = _live_income(base["cagr"])
    base_dd = base["max_dd"]
    pearson_base, spearman_base, n_base = _correlation_signal_to_pnl(base["trades"])
    print(f"  baseline: live ${base_live:,.0f}/yr, maxDD {base_dd*100:.2f}%, "
          f"Pearson r={pearson_base:+.3f} (n={n_base})")
    print()
    print(f"  {'mode':<16} {'d live $/yr':>13} {'d maxDD':>10} {'Pearson r':>10} "
          f"{'A':>3} {'B':>3} {'C':>3}  beats?")
    print("-" * 96)
    any_pass = False
    for mode in MODE_NAMES:
        if mode == "baseline":
            continue
        r = results[mode]
        live = _live_income(r["cagr"])
        d_live = live - base_live
        d_dd = r["max_dd"] - base_dd
        p, _, _ = _correlation_signal_to_pnl(r["trades"])
        a = d_live >= 1000.0
        b = d_dd <= 0.005
        c = abs(p) >= 0.10 if p == p else False
        passes = a and b and c
        any_pass = any_pass or passes
        print(f"  {mode:<16} {d_live:>+12,.0f}  {d_dd*100:>+8.2f}pp "
              f"{p:>+10.3f} {('OK' if a else 'no'):>3} {('OK' if b else 'no'):>3} "
              f"{('OK' if c else 'no'):>3}  {'YES' if passes else 'no':>5}")

    print()
    print("=" * 96)
    if any_pass:
        print("DEPLOY-CANDIDATE FOUND")
    else:
        print("NO MODE BEATS BASELINE - keep BTC bot independent of equity signal.")
    print("=" * 96)
    print()
    print("Path: scripts/test_cross_bot_signal.py")


if __name__ == "__main__":
    main()
