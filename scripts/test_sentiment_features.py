"""Sidecar test: does adding sentiment + calendar features lift walk-forward edge?

Mirrors the production refresh harness (scripts/refresh_metrics_with_regime.py +
scripts/test_size_scaling.py) but trains fresh per-fold boosters with an
expanded feature set:

    Existing 22 features (compute_features)
  + sent_fear_greed       CNN Fear and Greed Index (daily, 2011-current)
  + sent_fg_change_5d     5-day F&G change (sentiment momentum)
  + sent_aaii_bull        AAII bullish % (weekly, ffill to daily)
  + sent_aaii_bear        AAII bearish %
  + sent_aaii_spread      bull - bear (already a published series)
  + sent_aaii_z8w         spread z-score vs 8-week MA
  + sent_vix_termstr      VIX/VIX3M ratio (already partially there as
                          vix_term_structure on VIX9D/VIX3M; this is the
                          shorter-horizon variant)
  + cal_fomc_day          binary: today is an FOMC announcement day
  + cal_fomc_window       binary: today is FOMC day or +/- 1 trading day
  + cal_nfp_day           binary: first Friday of month (NFP)
  + cal_dow               day of week (0=Mon..4=Fri)
  + cal_dom               day of month (1-31)
  + cal_earnings_season   binary: month in (Jan, Apr, Jul, Oct) — peak earnings

CBOE put/call ratios were dropped: their free CSV ends 2019-10-04 so it would
leave folds 2020-2025 with all-NaN values that aren't comparable to baseline.

Production model is NOT touched. This is a sidecar that only writes to
``models_sentiment_test/`` and prints comparison vs production fold_metrics.

Run: ``python -m scripts.test_sentiment_features``
"""
from __future__ import annotations

import datetime
import io
import json
import logging
import math
import statistics
import sys
import urllib.request
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

from src.config import load_config
from src.data.database import Database
from src.execution.backtest import run_backtest
from src.features.engine import compute_features
from src.features.labels import generate_labels
from src.features.regime import classify
from src.model.predict import signal_score_from_proba
from src.model.shap_audit import compute_fold_shap, stability_report
from src.model.train import (
    DEFAULT_PARAMS,
    _exec_backtest_to_fold_metrics,
    train_fold,
    walk_forward_splits,
)
from src.model.run_training import _clone_config_for_backtest, _simple_atr

logging.basicConfig(level=logging.WARNING, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)
logging.getLogger("src.features.regime").setLevel(logging.ERROR)

INITIAL_EQUITY = 100_000.0
LIVE_DEGRADATION = 0.60
TRADER_SPLIT = 0.80

PRODUCTION_DIR = Path("models_gspc_full_kelly")
SENTIMENT_CACHE_DIR = Path("data/sentiment_cache")
SAVE_DIR = Path("models_sentiment_test")

CNN_FG_URL = "https://raw.githubusercontent.com/whit3rabbit/fear-greed-data/main/fear-greed.csv"
AAII_URL = "https://www.aaii.com/files/surveys/sentiment.xls"

# Hardcoded FOMC announcement dates 2010-2026. Public domain, deterministic.
# Source: federalreserve.gov/monetarypolicy/fomccalendars.htm + historical archives.
# Each meeting's announcement is the SECOND day of the 2-day session.
_FOMC_DATES = [
    # 2010
    "2010-01-27", "2010-03-16", "2010-04-28", "2010-06-23",
    "2010-08-10", "2010-09-21", "2010-11-03", "2010-12-14",
    # 2011
    "2011-01-26", "2011-03-15", "2011-04-27", "2011-06-22",
    "2011-08-09", "2011-09-21", "2011-11-02", "2011-12-13",
    # 2012
    "2012-01-25", "2012-03-13", "2012-04-25", "2012-06-20",
    "2012-08-01", "2012-09-13", "2012-10-24", "2012-12-12",
    # 2013
    "2013-01-30", "2013-03-20", "2013-05-01", "2013-06-19",
    "2013-07-31", "2013-09-18", "2013-10-30", "2013-12-18",
    # 2014
    "2014-01-29", "2014-03-19", "2014-04-30", "2014-06-18",
    "2014-07-30", "2014-09-17", "2014-10-29", "2014-12-17",
    # 2015
    "2015-01-28", "2015-03-18", "2015-04-29", "2015-06-17",
    "2015-07-29", "2015-09-17", "2015-10-28", "2015-12-16",
    # 2016
    "2016-01-27", "2016-03-16", "2016-04-27", "2016-06-15",
    "2016-07-27", "2016-09-21", "2016-11-02", "2016-12-14",
    # 2017
    "2017-02-01", "2017-03-15", "2017-05-03", "2017-06-14",
    "2017-07-26", "2017-09-20", "2017-11-01", "2017-12-13",
    # 2018
    "2018-01-31", "2018-03-21", "2018-05-02", "2018-06-13",
    "2018-08-01", "2018-09-26", "2018-11-08", "2018-12-19",
    # 2019
    "2019-01-30", "2019-03-20", "2019-05-01", "2019-06-19",
    "2019-07-31", "2019-09-18", "2019-10-30", "2019-12-11",
    # 2020 (incl emergency cuts March 3 + March 15)
    "2020-01-29", "2020-03-03", "2020-03-15", "2020-04-29",
    "2020-06-10", "2020-07-29", "2020-09-16", "2020-11-05",
    "2020-12-16",
    # 2021
    "2021-01-27", "2021-03-17", "2021-04-28", "2021-06-16",
    "2021-07-28", "2021-09-22", "2021-11-03", "2021-12-15",
    # 2022
    "2022-01-26", "2022-03-16", "2022-05-04", "2022-06-15",
    "2022-07-27", "2022-09-21", "2022-11-02", "2022-12-14",
    # 2023
    "2023-02-01", "2023-03-22", "2023-05-03", "2023-06-14",
    "2023-07-26", "2023-09-20", "2023-11-01", "2023-12-13",
    # 2024
    "2024-01-31", "2024-03-20", "2024-05-01", "2024-06-12",
    "2024-07-31", "2024-09-18", "2024-11-07", "2024-12-18",
    # 2025
    "2025-01-29", "2025-03-19", "2025-05-07", "2025-06-18",
    "2025-07-30", "2025-09-17", "2025-10-29", "2025-12-10",
    # 2026 (announced)
    "2026-01-28", "2026-03-18", "2026-04-29",
]


def _download(url: str, dest: Path, ua_header: bool = False) -> Path:
    """Cache a remote file locally on first run, then return the cached path."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 0:
        return dest
    logger.warning("Downloading %s -> %s", url, dest)
    req = urllib.request.Request(url)
    if ua_header:
        # AAII rejects default urllib User-Agent. Browser UA gets a 200.
        req.add_header(
            "User-Agent",
            "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36",
        )
    with urllib.request.urlopen(req, timeout=30) as resp:
        data = resp.read()
    dest.write_bytes(data)
    return dest


def _load_fear_greed() -> pd.DataFrame:
    """Daily CNN Fear and Greed Index, 2011 - present."""
    p = _download(CNN_FG_URL, SENTIMENT_CACHE_DIR / "cnn_fear_greed.csv")
    df = pd.read_csv(p)
    df.columns = [c.strip().lower().replace(" ", "_") for c in df.columns]
    df["date"] = pd.to_datetime(df["date"]).dt.normalize()
    df = df[["date", "fear_greed"]].rename(columns={"fear_greed": "fg"})
    df["fg"] = df["fg"].astype(float)
    return df.sort_values("date").reset_index(drop=True)


def _load_aaii() -> pd.DataFrame:
    """Weekly AAII Bullish/Bearish/Spread survey, 1987 - present."""
    p = _download(
        AAII_URL, SENTIMENT_CACHE_DIR / "aaii_sentiment.xls", ua_header=True
    )
    df = pd.read_excel(p, sheet_name="SENTIMENT", header=3, engine="xlrd")
    df = df.dropna(subset=["Date", "Bullish"])
    df["Date"] = pd.to_datetime(df["Date"], errors="coerce")
    df = df.dropna(subset=["Date"])
    out = pd.DataFrame({
        "date": df["Date"].dt.normalize(),
        "aaii_bull": df["Bullish"].astype(float),
        "aaii_bear": df["Bearish"].astype(float),
        "aaii_spread": df["Spread"].astype(float),
        "aaii_8w_ma": df["Mov Avg"].astype(float),
    })
    return out.sort_values("date").reset_index(drop=True)


def _calendar_features(timestamps: pd.Series) -> pd.DataFrame:
    """Deterministic calendar / event features aligned to bar timestamps."""
    ts = pd.to_datetime(timestamps).dt.normalize()
    fomc_set = {pd.Timestamp(d).normalize() for d in _FOMC_DATES}

    # FOMC ±1 trading day window: walk the actual ts list rather than calendar
    # days because Fed days never fall on weekends but the +/- 1 *trading* day
    # neighbour is what the market reacts to (eg a Wed FOMC + Thu reaction).
    fomc_indices = ts.index[ts.isin(fomc_set)].tolist()
    window_indices = set(fomc_indices)
    for idx in fomc_indices:
        pos = ts.index.get_loc(idx)
        for delta in (-1, 1):
            j = pos + delta
            if 0 <= j < len(ts):
                window_indices.add(ts.index[j])

    # NFP = first Friday of each month. Identify by year-month + first Friday
    # within ts (some first Fridays land on holidays — uncommon but treat as
    # NFP day if not, otherwise next available Friday).
    nfp_set = set()
    for ym, grp in ts.groupby([ts.dt.year, ts.dt.month]):
        fridays = grp[grp.dt.dayofweek == 4]
        if len(fridays) > 0:
            nfp_set.add(fridays.iloc[0])

    cal = pd.DataFrame(index=ts.index)
    cal["cal_fomc_day"] = ts.isin(fomc_set).astype(int)
    cal["cal_fomc_window"] = ts.index.isin(window_indices).astype(int)
    cal["cal_nfp_day"] = ts.isin(nfp_set).astype(int)
    cal["cal_dow"] = ts.dt.dayofweek.astype(float)
    cal["cal_dom"] = ts.dt.day.astype(float)
    cal["cal_earnings_season"] = ts.dt.month.isin([1, 4, 7, 10]).astype(int)
    return cal


def _build_sentiment_features(
    spy_index: pd.Series,
    fg_df: pd.DataFrame,
    aaii_df: pd.DataFrame,
    vix_close: pd.Series,
    vix3m_close: pd.Series,
) -> pd.DataFrame:
    """Align sentiment series to spy_index timestamps and derive features."""
    target = pd.to_datetime(spy_index).dt.normalize().reset_index(drop=True)

    fg = fg_df.set_index("date")["fg"].reindex(target.values).ffill(limit=3)
    fg_chg5 = fg.pct_change(5)

    aaii = (
        aaii_df.set_index("date")
        .reindex(target.values, method="ffill")
        .ffill(limit=10)  # weekly publication; ffill within the week + slack
    )
    bull = aaii["aaii_bull"].astype(float)
    bear = aaii["aaii_bear"].astype(float)
    spread = aaii["aaii_spread"].astype(float)
    ma8 = aaii["aaii_8w_ma"].astype(float)
    spread_z8w = (spread - ma8) / spread.rolling(8 * 5, min_periods=8 * 5).std().clip(lower=1e-6)

    # VIX / VIX3M ratio: existing engine uses VIX9D/VIX3M; this short-horizon
    # variant captures front-month curvature distinctly. Reindex to target idx.
    vix_v = pd.Series(vix_close.values, index=pd.to_datetime(vix_close.index).normalize())
    vix3m_v = pd.Series(vix3m_close.values, index=pd.to_datetime(vix3m_close.index).normalize())
    vix_aligned = vix_v.reindex(target.values).ffill(limit=3)
    vix3m_aligned = vix3m_v.reindex(target.values).ffill(limit=3)
    vix_termstr_short = vix_aligned / vix3m_aligned.replace(0, np.nan)

    out = pd.DataFrame({
        "sent_fear_greed": fg.values,
        "sent_fg_change_5d": fg_chg5.values,
        "sent_aaii_bull": bull.values,
        "sent_aaii_bear": bear.values,
        "sent_aaii_spread": spread.values,
        "sent_aaii_z8w": spread_z8w.values,
        "sent_vix_termstr": vix_termstr_short.values,
    })
    return out.replace([np.inf, -np.inf], np.nan)


def _load_inputs(config: dict, primary_symbol: str = "^GSPC"):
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

    # Build sentiment features BEFORE the dropna so we can attach them to the
    # full series, then run the same dropna across the merged frame.
    fg_df = _load_fear_greed()
    aaii_df = _load_aaii()
    vix_close = bars["^VIX"].set_index("timestamp")["close"]
    vix3m_close = bars["^VIX3M"].set_index("timestamp")["close"]
    sent_df = _build_sentiment_features(
        features_df["timestamp"], fg_df, aaii_df, vix_close, vix3m_close
    )
    cal_df = _calendar_features(features_df["timestamp"])

    enriched = pd.concat([features_df.reset_index(drop=True),
                          sent_df.reset_index(drop=True),
                          cal_df.reset_index(drop=True)], axis=1)

    valid = (
        enriched.drop(columns=["timestamp"]).notna().all(axis=1)
        & labels.notna()
        & atr.notna()
    )
    enriched = enriched.loc[valid].reset_index(drop=True)
    labels = labels.loc[valid].reset_index(drop=True)
    ohlc_df = ohlc_df.loc[valid].reset_index(drop=True)
    atr = atr.loc[valid].reset_index(drop=True)

    # Same-shape baseline frame (existing 22 features only) on the SAME row
    # filter so the two configurations test on identical samples — otherwise
    # rows lost to sentiment NaNs would shrink one but not the other and the
    # comparison would be apples-to-oranges.
    baseline_cols = [c for c in features_df.columns
                     if c == "timestamp" or c not in sent_df.columns
                     and c not in cal_df.columns]
    baseline_df = enriched[baseline_cols].copy()

    return enriched, baseline_df, labels, ohlc_df, atr


def _build_regime_series(ohlc_df: pd.DataFrame) -> pd.Series:
    close = ohlc_df["close"].astype(float).to_numpy()
    vix_close = ohlc_df["vix_close"].astype(float).to_numpy()
    sma200 = pd.Series(close).rolling(200, min_periods=200).mean().to_numpy()
    n = len(close)
    out = np.empty(n, dtype=object)
    for i in range(n):
        v = vix_close[i] if not math.isnan(vix_close[i]) else 0.0
        s = sma200[i] if not math.isnan(sma200[i]) else 0.0
        out[i] = classify(vix=float(v), close=float(close[i]), sma200=float(s)).regime
    return pd.Series(out)


def _backtest_config(config: dict) -> dict:
    bt_cfg = _clone_config_for_backtest(config)

    exec_path = PRODUCTION_DIR / "production_execution.json"
    if exec_path.exists():
        with open(exec_path) as f:
            tuned_exec = json.load(f)
        live_bar_min = max(1, int(config.get("live", {}).get("bar_interval_minutes", 15)))
        live_bars_per_day = 390 // live_bar_min
        daily_exec = dict(tuned_exec)
        if "time_stop_bars" in daily_exec:
            daily_exec["time_stop_bars"] = max(
                1, int(round(int(daily_exec["time_stop_bars"]) / max(1, live_bars_per_day)))
            )
        bt_cfg.setdefault("execution", {}).update(daily_exec)

    thr_path = PRODUCTION_DIR / "production_signal_threshold.json"
    if thr_path.exists():
        with open(thr_path) as f:
            bt_cfg.setdefault("model", {})["signal_threshold"] = float(
                json.load(f)["signal_threshold"]
            )

    return bt_cfg


def _walk_forward_with_features(
    features_df: pd.DataFrame,
    labels: pd.Series,
    ohlc_df: pd.DataFrame,
    atr: pd.Series,
    regimes: pd.Series,
    bt_cfg: dict,
    kelly_stats: dict,
    params: dict,
) -> tuple[list[dict], list, list[pd.DataFrame]]:
    """Train fresh per-fold boosters on the supplied feature schema, then run
    the regime-gated execution backtest against production-tuned cost / exec
    params and the Kelly stats from the production refresh."""
    folds = walk_forward_splits(features_df, labels, stride=1)
    ts = pd.to_datetime(features_df["timestamp"])
    valid_labels = labels.notna()
    bt_section = bt_cfg.get("backtest", {}) or {}
    feature_cols = [c for c in features_df.columns if c != "timestamp"]

    fold_metrics: list[dict] = []
    fold_models: list = []
    fold_x_tests: list[pd.DataFrame] = []

    for i, fold in enumerate(folds):
        model, proba = train_fold(
            fold["X_train"], fold["y_train"], fold["X_test"], params
        )
        signals = np.array([signal_score_from_proba(row) for row in proba])

        test_mask = (ts.dt.year == fold["test_year"]) & valid_labels
        test_ohlc = ohlc_df.loc[test_mask].reset_index(drop=True)
        test_atr = atr.loc[test_mask].reset_index(drop=True)
        test_regimes = regimes.loc[test_mask].reset_index(drop=True)
        n_rows = min(len(test_ohlc), len(signals))
        signal_series = pd.Series(signals[:n_rows]).shift(1).fillna(0.0)

        result = run_backtest(
            prices=test_ohlc.iloc[:n_rows].reset_index(drop=True),
            signals=signal_series,
            atr=test_atr.iloc[:n_rows].reset_index(drop=True),
            config=bt_cfg,
            initial_equity=INITIAL_EQUITY,
            win_rate=kelly_stats["win_rate"],
            avg_win=kelly_stats["avg_win"],
            avg_loss=kelly_stats["avg_loss"],
            daily_bar_mode=True,
            cost_bps=float(bt_section.get("cost_bps", 10.0)),
            slippage_bps=float(bt_section.get("slippage_bps", 2.0)),
            slippage_atr_scale=float(bt_section.get("slippage_atr_scale", 1.0)),
            slippage_atr_ref_pct=float(bt_section.get("slippage_atr_ref_pct", 0.01)),
            slippage_max_multiplier=float(bt_section.get("slippage_max_multiplier", 5.0)),
            regimes=test_regimes.iloc[:n_rows].reset_index(drop=True),
        )
        m = _exec_backtest_to_fold_metrics(result)
        m["test_year"] = int(fold["test_year"])
        fold_metrics.append(m)
        fold_models.append(model)
        fold_x_tests.append(fold["X_test"][feature_cols])

    return fold_metrics, fold_models, fold_x_tests


def _aggregate(per_fold: list[dict]) -> dict:
    sharpes = [m["sharpe"] for m in per_fold]
    returns = [m["net_return"] for m in per_fold]
    drawdowns = [m["max_drawdown"] for m in per_fold]
    trades = sum(m["num_trades"] for m in per_fold)
    profitable = sum(1 for r in returns if r > 0)
    median_sharpe = statistics.median(sharpes)
    aggregate_return = float(np.prod([1.0 + r for r in returns]) - 1.0)
    n_years = len(per_fold)
    cagr = (1.0 + aggregate_return) ** (1.0 / max(1, n_years)) - 1.0
    live_income = cagr * INITIAL_EQUITY * LIVE_DEGRADATION * TRADER_SPLIT
    return {
        "median_sharpe": median_sharpe,
        "folds_profitable": profitable,
        "n_folds": n_years,
        "worst_drawdown": max(drawdowns) if drawdowns else 0.0,
        "aggregate_trades": trades,
        "aggregate_net_return": aggregate_return,
        "cagr": cagr,
        "live_income": live_income,
    }


def main() -> None:
    config = load_config()
    bt_cfg = _backtest_config(config)
    kelly_path = PRODUCTION_DIR / "production_sizing_stats.json"
    with open(kelly_path) as f:
        kelly_stats = json.load(f)

    # Reuse the production-tuned LightGBM hyperparameters so the comparison
    # is purely about the feature-set delta — no joint hyperparam re-search
    # which would conflate sources of any lift.
    bp_path = PRODUCTION_DIR / "production_best_params.json"
    if bp_path.exists():
        with open(bp_path) as f:
            params = json.load(f)
    else:
        params = dict(DEFAULT_PARAMS)

    print("Loading data + computing features (existing 22 + sentiment + calendar)...")
    enriched_df, baseline_df, labels, ohlc_df, atr = _load_inputs(config)
    n_total = len(enriched_df)
    n_existing = baseline_df.shape[1] - 1
    n_new = enriched_df.shape[1] - 1 - n_existing
    print(f"  Rows after dropna: {n_total} | existing features: {n_existing} | new: {n_new}")
    new_cols = [c for c in enriched_df.columns
                if c not in baseline_df.columns and c != "timestamp"]
    print(f"  New feature columns: {new_cols}")

    print("Building per-bar regime series (VIX + SMA200)...")
    regimes = _build_regime_series(ohlc_df)

    print()
    print("=" * 72)
    print("BASELINE walk-forward (existing 22 features, fresh boosters)")
    print("=" * 72)
    base_metrics, base_models, base_x_tests = _walk_forward_with_features(
        baseline_df, labels, ohlc_df, atr, regimes, bt_cfg, kelly_stats, params
    )
    base_agg = _aggregate(base_metrics)

    print()
    print("=" * 72)
    print("ENRICHED walk-forward (22 + sentiment + calendar features)")
    print("=" * 72)
    enr_metrics, enr_models, enr_x_tests = _walk_forward_with_features(
        enriched_df, labels, ohlc_df, atr, regimes, bt_cfg, kelly_stats, params
    )
    enr_agg = _aggregate(enr_metrics)

    print()
    print("=" * 100)
    print("PER-FOLD COMPARISON")
    print("=" * 100)
    print(f"{'year':<6} {'base Sharpe':>11} {'enr Sharpe':>11} {'base ret':>10} "
          f"{'enr ret':>10} {'base DD':>9} {'enr DD':>9} {'base trd':>9} {'enr trd':>9}")
    print("-" * 100)
    for b, e in zip(base_metrics, enr_metrics):
        print(
            f"{b['test_year']:<6} "
            f"{b['sharpe']:>+11.3f} {e['sharpe']:>+11.3f} "
            f"{b['net_return']:>+10.4f} {e['net_return']:>+10.4f} "
            f"{b['max_drawdown']:>9.2%} {e['max_drawdown']:>9.2%} "
            f"{b['num_trades']:>9d} {e['num_trades']:>9d}"
        )

    print()
    print("=" * 100)
    print("AGGREGATE COMPARISON  (^GSPC walk-forward, regime gate ON, "
          "production exec params)")
    print("=" * 100)
    header = (
        f"{'config':<15} {'med Sharpe':>11} {'profitable':>11} "
        f"{'worst DD':>9} {'trades':>7} {'agg ret':>9} "
        f"{'CAGR':>8} {'live $/yr':>11}"
    )
    print(header)
    print("-" * 100)
    for label, agg in (("baseline", base_agg), ("enriched", enr_agg)):
        print(
            f"{label:<15} "
            f"{agg['median_sharpe']:>11.3f} "
            f"{agg['folds_profitable']:>5}/{agg['n_folds']:<5} "
            f"{agg['worst_drawdown']:>8.2%} "
            f"{agg['aggregate_trades']:>7} "
            f"{agg['aggregate_net_return']:>8.2%} "
            f"{agg['cagr']:>7.2%} "
            f"{agg['live_income']:>10.0f}"
        )
    print("=" * 100)

    d_inc = enr_agg["live_income"] - base_agg["live_income"]
    d_inc_pct = (d_inc / base_agg["live_income"] * 100.0) if base_agg["live_income"] else float("nan")
    d_sharpe = enr_agg["median_sharpe"] - base_agg["median_sharpe"]
    d_dd = enr_agg["worst_drawdown"] - base_agg["worst_drawdown"]
    d_prof = enr_agg["folds_profitable"] - base_agg["folds_profitable"]

    # Production refresh number from refresh_metrics_with_regime: $1,222/yr.
    # Compare both BASELINE-here and ENRICHED-here against it. Baseline-here
    # may differ slightly from the production refresh because we trained
    # boosters fresh in this script vs reusing the saved fold_*.lgb files —
    # this captures any fresh-train variance (LightGBM's deterministic seed
    # should make this near-zero, but the row filter is also slightly
    # different because sentiment features force a few extra dropna rows).
    print(f"  enriched - baseline: dSharpe={d_sharpe:+.3f}, "
          f"dLive=${d_inc:+,.0f}/yr ({d_inc_pct:+.1f}%), "
          f"dDD={d_dd:+.2%}, dProfitable={d_prof:+d}")
    prod_inc = 1222.0
    d_prod = enr_agg["live_income"] - prod_inc
    d_prod_pct = d_prod / prod_inc * 100.0
    print(f"  enriched vs prod-refresh ($1,222/yr): "
          f"dLive=${d_prod:+,.0f}/yr ({d_prod_pct:+.1f}%)")

    print()
    print("=" * 100)
    print("SHAP STABILITY AUDIT (enriched feature set)")
    print("=" * 100)
    per_fold_shap = []
    for model, X_test in zip(enr_models, enr_x_tests):
        per_fold_shap.append(compute_fold_shap(model, X_test))
    shap_rpt = stability_report(per_fold_shap)

    new_feature_set = set(new_cols)
    rows = []
    for feat, info in shap_rpt.items():
        if feat.startswith("_") or not isinstance(info, dict):
            continue
        is_new = feat in new_feature_set
        rows.append((
            "NEW" if is_new else "old",
            feat,
            info.get("mean_importance", 0.0),
            info.get("sign_flips", 0),
            "stable" if info.get("stable", False) else "UNSTABLE",
        ))
    rows.sort(key=lambda r: -r[2])
    print(f"{'kind':<5} {'feature':<28} {'mean |SHAP|':>12} {'flips':>6} {'verdict':<10}")
    print("-" * 100)
    for kind, feat, imp, flips, verdict in rows:
        print(f"{kind:<5} {feat:<28} {imp:>12.6f} {flips:>6d} {verdict:<10}")
    print("-" * 100)
    n_new_stable = sum(1 for r in rows if r[0] == "NEW" and r[4] == "stable")
    n_new_total = sum(1 for r in rows if r[0] == "NEW")
    n_old_stable = sum(1 for r in rows if r[0] == "old" and r[4] == "stable")
    n_old_total = sum(1 for r in rows if r[0] == "old")
    print(f"  Stable NEW features: {n_new_stable}/{n_new_total}")
    print(f"  Stable OLD features: {n_old_stable}/{n_old_total} "
          f"(production was 16/22 = 72.7%)")

    SAVE_DIR.mkdir(parents=True, exist_ok=True)
    with open(SAVE_DIR / "fold_metrics_enriched.json", "w") as f:
        json.dump(enr_metrics, f, indent=2, default=str)
    with open(SAVE_DIR / "fold_metrics_baseline.json", "w") as f:
        json.dump(base_metrics, f, indent=2, default=str)
    with open(SAVE_DIR / "shap_report_enriched.json", "w") as f:
        json.dump(shap_rpt, f, indent=2, default=str)
    summary = {
        "baseline_aggregate": base_agg,
        "enriched_aggregate": enr_agg,
        "delta": {
            "median_sharpe": d_sharpe,
            "live_income_dollars": d_inc,
            "live_income_pct": d_inc_pct,
            "worst_dd": d_dd,
            "profitable_folds": d_prof,
        },
        "vs_production_refresh": {
            "production_live_income": prod_inc,
            "enriched_live_income": enr_agg["live_income"],
            "delta_dollars": d_prod,
            "delta_pct": d_prod_pct,
        },
        "new_features": new_cols,
        "new_features_stable": n_new_stable,
        "new_features_total": n_new_total,
    }
    with open(SAVE_DIR / "summary.json", "w") as f:
        json.dump(summary, f, indent=2, default=str)
    print(f"  Wrote artifacts to {SAVE_DIR}/")


if __name__ == "__main__":
    main()
