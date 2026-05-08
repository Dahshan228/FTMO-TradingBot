"""Test #26 — 5-seed LightGBM ensemble against single-model production.

Hypothesis
----------
Production CPCV (2026-05-08) returned PBO=0.588 / DSR=0.053, suggesting the
single-model headline Sharpe of 0.66 is plausibly a fortunate Optuna draw
rather than a robust signal. Reducing Optuna trials (Test #25) made things
worse — under-exploration, not over-fitting. The remaining lever is to
average multiple LightGBM models trained with the SAME production
hyperparameters but different seeds, hoping that prediction-level smoothing:

  * preserves the headline median Sharpe (no parameter-search reduction)
  * lowers per-path variance via averaging (de-correlates Optuna-draw luck)
  * reduces PBO because ensemble OOS rankings are smoother
  * leaves DSR roughly unchanged (deflation N still 100 — same search space)

Method
------
1. 13-fold walk-forward — for each fold, fit 5 boosters with seeds
   {42, 100, 200, 300, 400} on the same training window, average the raw
   3-class probabilities at predict time, then feed averaged proba into
   ``signal_score_from_proba``. Run the standard regime-gated execution
   backtest. Compute ensemble fold metrics.

2. CPCV (N=10, k=2 → 45 paths) on the ensemble — for every path, fit 5
   boosters on the path's training set (different seeds, same hyperparams),
   ensemble probabilities, run per-test-group execution backtest, stitch
   per-block daily returns, compute path Sharpe / DD / trades. Same PBO and
   DSR machinery as ``cpcv_validation.py``.

3. Compare ensemble headline + CPCV against the single-model baseline saved
   in ``models_gspc_full_kelly/{fold_metrics.json, cpcv_report.json}``.

Decision
--------
PASS iff:  ensemble PBO < 0.5  AND  ensemble DSR > 0.15
          AND  ensemble headline median Sharpe ≥ 0.8 × single-model median.
Otherwise FAIL — equity bot's edge is genuinely as fragile as CPCV says
and the right response is operational (run live, accept variance), not
algorithmic.

Output
------
``models_gspc_ensemble/ensemble_seeds_report.json`` (sidecar — NEVER touches
production artifacts). Production stays untouched until user reviews.

Run
---
``python -m scripts.test_ensemble_seeds``

Cost
----
13 folds × 5 seeds + 45 CPCV paths × 5 seeds = 290 LightGBM fits (vs 13 + 90
for single-model). Production hyperparameters fixed (no per-seed Optuna)
keeps wall-clock 30-60 min on a desktop.
"""
from __future__ import annotations

import json
import logging
import math
import time
from dataclasses import dataclass
from itertools import combinations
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
from src.model.train import (
    DEFAULT_PARAMS,
    EMBARGO_DAYS,
    LABEL_MAP,
    _exec_backtest_to_fold_metrics,
    walk_forward_splits,
)
from src.model.run_training import _clone_config_for_backtest, _simple_atr

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger("ensemble_seeds")
logging.getLogger("src.features.regime").setLevel(logging.ERROR)
logging.getLogger("src.execution").setLevel(logging.WARNING)

PRODUCTION_DIR = Path("models_gspc_full_kelly")
ENSEMBLE_DIR = Path("models_gspc_ensemble")
REPORT_PATH = ENSEMBLE_DIR / "ensemble_seeds_report.json"

ENSEMBLE_SEEDS = [42, 100, 200, 300, 400]

# CPCV configuration matches scripts/cpcv_validation.py so the comparison is
# apples-to-apples. N=10, k=2 yields C(10, 2) = 45 paths.
N_SPLITS = 10
N_TEST_GROUPS = 2


@dataclass
class PathResult:
    path_id: int
    test_groups: tuple[int, ...]
    sharpe: float
    net_return: float
    max_drawdown: float
    num_trades: int
    win_rate: float
    is_sharpe_proxy: float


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


def _train_ensemble(
    X_train: pd.DataFrame,
    y_train: np.ndarray,
    feature_cols: list[str],
    params: dict,
    seeds: list[int],
) -> tuple[list[lgb.Booster], float]:
    """Fit one LightGBM per seed on identical (X_train, y_train).

    Returns (boosters, mean_train_logloss). The IS-logloss is averaged across
    seeds to give an ensemble-level fit proxy for PBO ranking — same role
    that single-seed IS-logloss plays in cpcv_validation.py.
    """
    boosters: list[lgb.Booster] = []
    loglosses: list[float] = []
    eps = 1e-15
    for seed in seeds:
        # Build a fresh param dict per seed; LightGBM's seed parameter cascades
        # to feature_fraction_seed / bagging_seed / data_random_seed when those
        # aren't set explicitly, which is exactly what we want — every random
        # behaviour during training is reseeded.
        p = {**DEFAULT_PARAMS, **params, "seed": seed}
        n_estimators = p.pop("n_estimators", 500)
        train_data = lgb.Dataset(X_train[feature_cols], label=y_train)
        booster = lgb.train(p, train_data, num_boost_round=n_estimators)
        boosters.append(booster)

        proba = booster.predict(X_train[feature_cols])
        logloss = -float(np.mean(
            np.log(np.clip(proba[np.arange(len(y_train)), y_train], eps, 1 - eps))
        ))
        loglosses.append(logloss)
    return boosters, float(np.mean(loglosses))


def _ensemble_predict(
    boosters: list[lgb.Booster],
    X_test: pd.DataFrame,
    feature_cols: list[str],
) -> np.ndarray:
    """Average raw 3-class probabilities across seeds.

    Averaging probas (vs averaging signal scores) is the textbook approach
    because it preserves the simplex constraint and yields a well-calibrated
    Bayesian-mixture posterior. signal_score_from_proba(P_avg) is then a
    convex combination of the per-seed signal scores ONLY when the signal
    rule is linear in proba — which it is here (P[UP] - P[DOWN]). The two
    are mathematically equivalent for this scoring rule, but proba-averaging
    is more general so we keep it for forward compatibility if the signal
    rule changes.
    """
    proba_sum = np.zeros((len(X_test), 3))
    for b in boosters:
        proba_sum += b.predict(X_test[feature_cols])
    return proba_sum / float(len(boosters))


def _build_groups(n_rows: int, n_splits: int) -> list[np.ndarray]:
    chunk = n_rows // n_splits
    groups: list[np.ndarray] = []
    for i in range(n_splits):
        start = i * chunk
        end = (i + 1) * chunk if i < n_splits - 1 else n_rows
        groups.append(np.arange(start, end))
    return groups


def _purged_train_indices(
    test_idx: np.ndarray,
    n_rows: int,
    embargo_days: int,
    label_horizon: int,
) -> np.ndarray:
    test_set = set(test_idx.tolist())
    blocked = set(test_set)
    for t_idx in test_idx:
        for lookback in range(1, label_horizon + 1):
            blocked.add(int(t_idx) - lookback)
    sorted_test = np.sort(test_idx)
    block_ends: list[int] = []
    for i, idx in enumerate(sorted_test):
        if i + 1 == len(sorted_test) or sorted_test[i + 1] != idx + 1:
            block_ends.append(int(idx))
    for end_idx in block_ends:
        for offset in range(1, embargo_days + 1):
            blocked.add(end_idx + offset)
    return np.array([i for i in range(n_rows) if i not in blocked], dtype=np.int64)


def _execute_cpcv_path(
    test_groups_indices: list[np.ndarray],
    train_idx: np.ndarray,
    features_df: pd.DataFrame,
    labels: pd.Series,
    ohlc_df: pd.DataFrame,
    atr: pd.Series,
    regimes: pd.Series,
    bt_cfg: dict,
    kelly_stats: dict,
    params: dict,
    feature_cols: list[str],
    seeds: list[int],
) -> PathResult:
    X_train = features_df.iloc[train_idx].reset_index(drop=True)
    y_train = labels.iloc[train_idx].map(LABEL_MAP).values

    boosters, mean_logloss = _train_ensemble(X_train, y_train, feature_cols, params, seeds)

    bt_section = bt_cfg.get("backtest", {}) or {}
    all_trades: list[dict] = []
    daily_returns_pieces: list[pd.Series] = []

    for grp_idx in test_groups_indices:
        grp_sorted = np.sort(grp_idx)
        X_test = features_df.iloc[grp_sorted].reset_index(drop=True)
        proba = _ensemble_predict(boosters, X_test, feature_cols)
        signals = np.array([signal_score_from_proba(row) for row in proba])

        test_ohlc = ohlc_df.iloc[grp_sorted].reset_index(drop=True)
        test_atr = atr.iloc[grp_sorted].reset_index(drop=True)
        test_regimes = regimes.iloc[grp_sorted].reset_index(drop=True)
        n_rows = min(len(test_ohlc), len(signals))
        if n_rows < 5:
            continue

        signal_series = pd.Series(signals[:n_rows]).shift(1).fillna(0.0)

        result = run_backtest(
            prices=test_ohlc.iloc[:n_rows].reset_index(drop=True),
            signals=signal_series,
            atr=test_atr.iloc[:n_rows].reset_index(drop=True),
            config=bt_cfg,
            initial_equity=100_000.0,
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
        all_trades.extend(result.trades)
        equity = result.equity_curve.reset_index(drop=True)
        block_returns = equity.pct_change().fillna(0.0)
        daily_returns_pieces.append(block_returns)

    if not daily_returns_pieces or len(all_trades) == 0:
        return PathResult(
            path_id=-1, test_groups=(), sharpe=0.0, net_return=0.0,
            max_drawdown=0.0, num_trades=0, win_rate=0.0,
            is_sharpe_proxy=-mean_logloss,
        )

    daily = pd.concat(daily_returns_pieces, ignore_index=True)
    if daily.std(ddof=1) > 0:
        sharpe = float(daily.mean() / daily.std(ddof=1) * math.sqrt(252))
    else:
        sharpe = 0.0
    net_return = float((1.0 + daily).prod() - 1.0)

    equity_curve = (1.0 + daily).cumprod()
    running_max = equity_curve.cummax()
    drawdown = (equity_curve - running_max) / running_max
    max_drawdown = float(abs(drawdown.min()))

    pnls = [t["pnl"] for t in all_trades]
    wins = sum(1 for p in pnls if p > 0)
    win_rate = float(wins) / float(len(pnls))

    return PathResult(
        path_id=-1, test_groups=(),
        sharpe=sharpe, net_return=net_return,
        max_drawdown=max_drawdown, num_trades=len(all_trades),
        win_rate=win_rate, is_sharpe_proxy=-mean_logloss,
    )


def _compute_pbo(paths: list[PathResult]) -> tuple[float, dict]:
    is_scores = np.array([p.is_sharpe_proxy for p in paths])
    oos_scores = np.array([p.sharpe for p in paths])
    is_ranks = pd.Series(is_scores).rank(method="average").to_numpy()
    oos_ranks = pd.Series(oos_scores).rank(method="average").to_numpy()
    if np.std(is_ranks) == 0 or np.std(oos_ranks) == 0:
        spearman = 0.0
    else:
        spearman = float(np.corrcoef(is_ranks, oos_ranks)[0, 1])
    pbo = float(np.clip((1.0 - spearman) / 2.0, 0.0, 1.0))
    median_oos = float(np.median(oos_scores))
    is_top_mask = is_ranks > np.median(is_ranks)
    if is_top_mask.sum() > 0:
        below_median_oos = (oos_scores[is_top_mask] < median_oos).sum()
        pbo_classic = float(below_median_oos) / float(is_top_mask.sum())
    else:
        pbo_classic = float("nan")
    return pbo, {"pbo_rank_corr": pbo, "pbo_classic": pbo_classic, "spearman": spearman}


def _compute_dsr(
    paths: list[PathResult],
    n_trials: int,
    bars_per_path: int,
) -> tuple[float, dict]:
    from scipy.stats import norm, skew, kurtosis

    sharpes = np.array([p.sharpe for p in paths])
    if len(sharpes) < 3 or np.std(sharpes) == 0:
        return float("nan"), {"sr_observed": float("nan"), "sr_zero": float("nan")}

    sr_observed_annual = float(np.median(sharpes))
    g3 = float(skew(sharpes))
    g4 = float(kurtosis(sharpes, fisher=False))
    T = bars_per_path
    sr_obs_bar = sr_observed_annual / math.sqrt(252.0)
    sigma_sr_bar = 1.0 / math.sqrt(T) if T > 1 else 1.0

    if n_trials <= 1:
        e_max_z = 0.0
    else:
        gamma = 0.5772156649015329
        a = (1.0 - gamma) * norm.ppf(1.0 - 1.0 / n_trials)
        b = gamma * norm.ppf(1.0 - 1.0 / (n_trials * math.e))
        e_max_z = float(a + b)

    sr_zero_bar = sigma_sr_bar * e_max_z
    sr_zero_annual = sr_zero_bar * math.sqrt(252.0)

    denom = math.sqrt(
        max(1e-9, 1.0 - g3 * sr_obs_bar + ((g4 - 1.0) / 4.0) * sr_obs_bar ** 2)
    )
    z = ((sr_obs_bar - sr_zero_bar) * math.sqrt(max(0, T - 1))) / denom
    dsr = float(norm.cdf(z))
    return dsr, {
        "sr_observed_median_annual": sr_observed_annual,
        "sr_zero_threshold_annual": sr_zero_annual,
        "skew_paths": g3,
        "kurtosis_paths": g4,
        "T_bars": int(T),
        "n_paths": int(len(sharpes)),
        "n_trials_for_deflation": int(n_trials),
        "z_stat": float(z),
    }


def _run_walk_forward_ensemble(
    features_df: pd.DataFrame,
    labels: pd.Series,
    ohlc_df: pd.DataFrame,
    atr: pd.Series,
    regimes: pd.Series,
    bt_cfg: dict,
    kelly_stats: dict,
    params: dict,
    feature_cols: list[str],
    seeds: list[int],
) -> list[dict]:
    """13 walk-forward folds with ensemble predictions (regime-gated)."""
    folds = walk_forward_splits(features_df, labels, stride=1)
    ts = pd.to_datetime(features_df["timestamp"])
    valid_labels = labels.notna()
    bt_section = bt_cfg.get("backtest", {}) or {}

    fold_metrics: list[dict] = []
    for i, fold in enumerate(folds):
        boosters, _ = _train_ensemble(
            fold["X_train"], fold["y_train"], feature_cols, params, seeds
        )
        proba = _ensemble_predict(boosters, fold["X_test"], feature_cols)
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
            initial_equity=100_000.0,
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
        logger.info(
            f"  Fold {i+1} ({fold['test_year']}): {m['num_trades']} trades, "
            f"Sharpe={m['sharpe']:+.2f}, net_return={m['net_return']:+.4f}, "
            f"DD={m['max_drawdown']:.2%}"
        )
    return fold_metrics


def _aggregate_fold_summary(fold_metrics: list[dict], initial_equity: float = 100_000.0) -> dict:
    """Replicate the headline aggregation used in promotion.json + reporting."""
    if not fold_metrics:
        return {}
    sharpes = [m["sharpe"] for m in fold_metrics]
    drawdowns = [m["max_drawdown"] for m in fold_metrics]
    profitable = sum(1 for m in fold_metrics if m["net_return"] > 0)
    total_trades = sum(int(m["num_trades"]) for m in fold_metrics)
    # Compounded aggregate net return — matches refresh_metrics_with_regime
    # printed convention: each fold's net_return chained as (1+r1)(1+r2)...-1.
    compounded = 1.0
    for m in fold_metrics:
        compounded *= 1.0 + float(m["net_return"])
    aggregate_return = compounded - 1.0
    n_years = len(fold_metrics)
    # CAGR -> live $/yr after the FTMO 80% trader split documented in CLAUDE.md.
    if n_years > 0 and (1.0 + aggregate_return) > 0:
        cagr = (1.0 + aggregate_return) ** (1.0 / n_years) - 1.0
    else:
        cagr = 0.0
    live_yr_dollars = cagr * initial_equity * 0.80
    return {
        "median_sharpe": float(np.median(sharpes)),
        "mean_sharpe": float(np.mean(sharpes)),
        "profitable_folds": int(profitable),
        "n_folds": int(n_years),
        "worst_drawdown": float(max(drawdowns)),
        "total_trades": int(total_trades),
        "aggregate_net_return": float(aggregate_return),
        "cagr": float(cagr),
        "live_dollars_per_year": float(live_yr_dollars),
    }


def main() -> None:
    t_start = time.monotonic()
    config = load_config()
    bt_cfg = _backtest_config(config)

    with open(PRODUCTION_DIR / "production_best_params.json") as f:
        params = json.load(f)
    with open(PRODUCTION_DIR / "production_sizing_stats.json") as f:
        kelly_stats = json.load(f)

    # Load production single-model baseline for side-by-side comparison.
    with open(PRODUCTION_DIR / "fold_metrics.json") as f:
        single_fold_metrics = json.load(f)
    single_summary = _aggregate_fold_summary(single_fold_metrics)
    with open(PRODUCTION_DIR / "cpcv_report.json") as f:
        single_cpcv = json.load(f)

    logger.info("Loading data + computing features...")
    features_df, labels, ohlc_df, atr = _load_inputs(config)
    logger.info(f"Dataset: {len(features_df)} rows, {features_df.shape[1] - 1} features")

    feature_cols = [c for c in features_df.columns if c != "timestamp"]
    regimes = _build_regime_series(ohlc_df)

    logger.info(f"Ensemble seeds: {ENSEMBLE_SEEDS}")
    logger.info("=" * 72)
    logger.info("PHASE 1/2: 13-fold walk-forward (ensemble)")
    logger.info("=" * 72)
    t_wf = time.monotonic()
    ens_fold_metrics = _run_walk_forward_ensemble(
        features_df, labels, ohlc_df, atr, regimes, bt_cfg, kelly_stats,
        params, feature_cols, ENSEMBLE_SEEDS,
    )
    ens_summary = _aggregate_fold_summary(ens_fold_metrics)
    wf_seconds = time.monotonic() - t_wf
    logger.info(f"  Walk-forward complete in {wf_seconds/60:.1f} min")

    logger.info("=" * 72)
    logger.info(f"PHASE 2/2: CPCV (N={N_SPLITS}, k={N_TEST_GROUPS})")
    logger.info("=" * 72)
    t_cpcv = time.monotonic()

    n_rows = len(features_df)
    train_floor = 200
    pool_start = train_floor
    pool_size = n_rows - pool_start
    pool_groups = _build_groups(pool_size, N_SPLITS)
    groups = [g + pool_start for g in pool_groups]
    label_horizon = int(config["model"]["lookahead_bars"])

    combos = list(combinations(range(N_SPLITS), N_TEST_GROUPS))
    n_paths = len(combos)
    logger.info(
        f"  {n_paths} CPCV paths, embargo={EMBARGO_DAYS} days, "
        f"label_horizon={label_horizon}, pool_size={pool_size} bars"
    )

    paths: list[PathResult] = []
    for path_id, test_combo in enumerate(combos):
        test_groups_idx = [groups[i] for i in test_combo]
        test_idx_concat = np.concatenate(test_groups_idx)
        train_idx = _purged_train_indices(test_idx_concat, n_rows, EMBARGO_DAYS, label_horizon)
        train_idx = train_idx[(train_idx >= 0) & (train_idx < n_rows)]

        if len(train_idx) < 200 or len(test_idx_concat) < 30:
            logger.warning(
                f"  Path {path_id+1}/{n_paths} (test={test_combo}) — degenerate, skipping"
            )
            continue

        result = _execute_cpcv_path(
            test_groups_indices=test_groups_idx,
            train_idx=train_idx,
            features_df=features_df,
            labels=labels,
            ohlc_df=ohlc_df,
            atr=atr,
            regimes=regimes,
            bt_cfg=bt_cfg,
            kelly_stats=kelly_stats,
            params=params,
            feature_cols=feature_cols,
            seeds=ENSEMBLE_SEEDS,
        )
        result.path_id = path_id
        result.test_groups = tuple(test_combo)
        paths.append(result)
        logger.info(
            f"  Path {path_id+1}/{n_paths} test={test_combo}: "
            f"Sharpe={result.sharpe:+.2f} ret={result.net_return:+.4f} "
            f"DD={result.max_drawdown:.2%} trades={result.num_trades}"
        )

    cpcv_seconds = time.monotonic() - t_cpcv
    logger.info(f"  CPCV complete in {cpcv_seconds/60:.1f} min")

    if not paths:
        raise RuntimeError("Ensemble CPCV produced zero usable paths.")

    sharpes = np.array([p.sharpe for p in paths])
    pcts = np.percentile(sharpes, [5, 25, 50, 75, 95])
    pct_negative = float((sharpes < 0).sum()) / float(len(sharpes))
    pct_above_05 = float((sharpes > 0.5).sum()) / float(len(sharpes))

    pbo, pbo_extras = _compute_pbo(paths)
    bars_per_path = int((pool_size // N_SPLITS) * N_TEST_GROUPS)
    n_optuna_trials = 100  # match cpcv_validation.py — same search space
    dsr, dsr_extras = _compute_dsr(paths, n_trials=n_optuna_trials, bars_per_path=bars_per_path)

    # Verdict: PASS only if all three criteria hold.
    single_median = float(single_summary.get("median_sharpe", 0.0))
    ens_median = float(ens_summary.get("median_sharpe", 0.0))
    headline_intact = ens_median >= 0.8 * single_median if single_median > 0 else False
    pbo_pass = pbo < 0.5
    dsr_pass = dsr > 0.15

    if pbo_pass and dsr_pass and headline_intact:
        verdict = "PASS"
    else:
        verdict = "FAIL"

    failure_reasons: list[str] = []
    if not pbo_pass:
        failure_reasons.append(f"PBO {pbo:.3f} >= 0.5")
    if not dsr_pass:
        failure_reasons.append(f"DSR {dsr:.3f} <= 0.15")
    if not headline_intact:
        failure_reasons.append(
            f"headline median Sharpe {ens_median:.3f} < 0.8 * "
            f"single-model {single_median:.3f} = {0.8 * single_median:.3f}"
        )

    total_seconds = time.monotonic() - t_start
    report = {
        "config": {
            "ensemble_seeds": ENSEMBLE_SEEDS,
            "n_splits": N_SPLITS,
            "n_test_groups": N_TEST_GROUPS,
            "embargo_days": EMBARGO_DAYS,
            "label_horizon": label_horizon,
            "n_paths_attempted": n_paths,
            "n_paths_completed": len(paths),
            "production_params": params,
            "kelly_stats": kelly_stats,
        },
        "compute": {
            "walk_forward_minutes": wf_seconds / 60.0,
            "cpcv_minutes": cpcv_seconds / 60.0,
            "total_minutes": total_seconds / 60.0,
            "lgb_fits_walk_forward": len(ens_fold_metrics) * len(ENSEMBLE_SEEDS),
            "lgb_fits_cpcv": len(paths) * len(ENSEMBLE_SEEDS),
        },
        "headline_walk_forward": {
            "ensemble": ens_summary,
            "single_model": single_summary,
            "fold_metrics_ensemble": ens_fold_metrics,
        },
        "cpcv_ensemble": {
            "sharpe_distribution": {
                "mean": float(np.mean(sharpes)),
                "median": float(np.median(sharpes)),
                "std": float(np.std(sharpes, ddof=1)),
                "min": float(np.min(sharpes)),
                "max": float(np.max(sharpes)),
                "pct_5": float(pcts[0]),
                "pct_25": float(pcts[1]),
                "pct_50": float(pcts[2]),
                "pct_75": float(pcts[3]),
                "pct_95": float(pcts[4]),
                "fraction_negative": pct_negative,
                "fraction_above_0.5": pct_above_05,
            },
            "pbo": {"value": pbo, **pbo_extras},
            "dsr": {"value": dsr, **dsr_extras},
            "paths": [
                {
                    "path_id": p.path_id,
                    "test_groups": list(p.test_groups),
                    "sharpe": p.sharpe,
                    "net_return": p.net_return,
                    "max_drawdown": p.max_drawdown,
                    "num_trades": p.num_trades,
                    "win_rate": p.win_rate,
                }
                for p in paths
            ],
        },
        "cpcv_single_model_baseline": {
            "sharpe_distribution": single_cpcv.get("sharpe_distribution", {}),
            "pbo": single_cpcv.get("pbo", {}),
            "dsr": single_cpcv.get("dsr", {}),
            "verdict": single_cpcv.get("verdict", "UNKNOWN"),
        },
        "verdict": verdict,
        "failure_reasons": failure_reasons,
        "decision_thresholds": {
            "pbo_max": 0.5,
            "dsr_min": 0.15,
            "headline_floor_fraction": 0.8,
        },
    }

    ENSEMBLE_DIR.mkdir(parents=True, exist_ok=True)
    with open(REPORT_PATH, "w") as f:
        json.dump(report, f, indent=2, default=str)

    print("\n" + "=" * 78)
    print("ENSEMBLE-OF-SEEDS TEST  (production hyperparams, 5 seeds)")
    print("=" * 78)
    print(f"  Compute (wall): WF {wf_seconds/60:.1f} min + CPCV {cpcv_seconds/60:.1f} min "
          f"= {total_seconds/60:.1f} min total")
    print()
    print("  HEADLINE 13-FOLD WALK-FORWARD")
    print("  " + "-" * 74)
    print(f"  {'metric':30s}  {'single-model':>16s}  {'ensemble (5)':>16s}  {'delta':>10s}")
    for k_disp, k_attr, fmt in [
        ("median Sharpe",        "median_sharpe",         "{:+.3f}"),
        ("mean Sharpe",          "mean_sharpe",           "{:+.3f}"),
        ("profitable folds",     "profitable_folds",      "{:d}"),
        ("worst drawdown",       "worst_drawdown",        "{:.2%}"),
        ("total trades",         "total_trades",          "{:d}"),
        ("aggregate return",     "aggregate_net_return",  "{:+.2%}"),
        ("CAGR",                 "cagr",                  "{:+.2%}"),
        ("live $/yr (FTMO 80%)", "live_dollars_per_year", "${:,.0f}"),
    ]:
        s_val = single_summary.get(k_attr, 0)
        e_val = ens_summary.get(k_attr, 0)
        if isinstance(s_val, (int, float)) and isinstance(e_val, (int, float)):
            try:
                delta = e_val - s_val
                if "%" in fmt:
                    delta_str = f"{delta*100:+.2f}pp"
                elif "$" in fmt:
                    delta_str = f"${delta:+,.0f}"
                elif "d" in fmt:
                    delta_str = f"{int(delta):+d}"
                else:
                    delta_str = f"{delta:+.3f}"
            except Exception:
                delta_str = ""
        else:
            delta_str = ""
        s_fmt = fmt.format(s_val) if isinstance(s_val, (int, float)) else str(s_val)
        e_fmt = fmt.format(e_val) if isinstance(e_val, (int, float)) else str(e_val)
        print(f"  {k_disp:30s}  {s_fmt:>16s}  {e_fmt:>16s}  {delta_str:>10s}")

    print()
    print("  CPCV (45 paths)")
    print("  " + "-" * 74)
    s_dist = single_cpcv.get("sharpe_distribution", {})
    s_pbo = single_cpcv.get("pbo", {})
    s_dsr = single_cpcv.get("dsr", {})
    for k_disp, s_val, e_val, fmt in [
        ("Sharpe median",       s_dist.get("median", 0.0),      np.median(sharpes),  "{:+.3f}"),
        ("Sharpe mean",         s_dist.get("mean", 0.0),        np.mean(sharpes),    "{:+.3f}"),
        ("Sharpe std",          s_dist.get("std", 0.0),         np.std(sharpes, ddof=1), "{:.3f}"),
        ("Sharpe pct_5",        s_dist.get("pct_5", 0.0),       pcts[0],             "{:+.2f}"),
        ("Sharpe pct_25",       s_dist.get("pct_25", 0.0),      pcts[1],             "{:+.2f}"),
        ("Sharpe pct_75",       s_dist.get("pct_75", 0.0),      pcts[3],             "{:+.2f}"),
        ("Sharpe pct_95",       s_dist.get("pct_95", 0.0),      pcts[4],             "{:+.2f}"),
        ("frac Sharpe < 0",     s_dist.get("fraction_negative", 0.0),     pct_negative, "{:.1%}"),
        ("frac Sharpe > 0.5",   s_dist.get("fraction_above_0.5", 0.0),    pct_above_05, "{:.1%}"),
        ("PBO (rank-corr)",     s_pbo.get("pbo_rank_corr", 0.0), pbo,                "{:.3f}"),
        ("PBO (classic)",       s_pbo.get("pbo_classic", 0.0),  pbo_extras["pbo_classic"], "{:.3f}"),
        ("DSR",                 s_dsr.get("value", 0.0),        dsr,                 "{:.3f}"),
    ]:
        try:
            delta = float(e_val) - float(s_val)
            if "%" in fmt:
                delta_str = f"{delta*100:+.1f}pp"
            else:
                delta_str = f"{delta:+.3f}"
        except Exception:
            delta_str = ""
        s_fmt = fmt.format(float(s_val))
        e_fmt = fmt.format(float(e_val))
        print(f"  {k_disp:30s}  {s_fmt:>16s}  {e_fmt:>16s}  {delta_str:>10s}")

    print()
    print("-" * 78)
    print(f"  VERDICT: {verdict}")
    if verdict == "FAIL":
        for r in failure_reasons:
            print(f"    - {r}")
    print("=" * 78)
    print(f"  Report: {REPORT_PATH}")


if __name__ == "__main__":
    main()
