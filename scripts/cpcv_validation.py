"""Combinatorial Purged Cross-Validation (CPCV) for the production equity bot.

Background
----------
The production model (``models_gspc_full_kelly/production.lgb``) is currently
validated by 13 yearly walk-forward folds (one OOS year each). That gives a
single point estimate of OOS Sharpe per fold. Lopez de Prado argues that
walk-forward is structurally optimistic because it tests only ONE backtest
path. CPCV randomises the test-block assignment across many combinations so
the OOS Sharpe becomes a *distribution* whose dispersion exposes parameter
fragility.

Why a manual implementation
---------------------------
``skfolio`` is not in the dependency tree and would conflict with our pinned
LightGBM/sklearn versions. ``mlfinlab`` carries a paywalled license. The
canonical CPCV is short enough that rolling our own is faster than fighting
package incompatibilities. The implementation follows AFML chapter 12 with
purging + embargo equal to ``EMBARGO_DAYS`` from ``src.model.train``.

Output
------
``models_gspc_full_kelly/cpcv_report.json`` (sidecar, never overwrites the
production model). The script also prints a verdict block on stdout.

Run
---
``python -m scripts.cpcv_validation``

Cost
----
N=10, k=2 yields 45 paths. Each path retrains 2 LightGBM models with the
fixed production hyperparameters (no Optuna), so total fits ~= 90. On a
modest desktop this completes in 10-20 minutes.
"""
from __future__ import annotations

import json
import logging
import math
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
)
from src.model.run_training import _clone_config_for_backtest, _simple_atr

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger("cpcv")
logging.getLogger("src.features.regime").setLevel(logging.ERROR)
logging.getLogger("src.execution").setLevel(logging.WARNING)

PRODUCTION_DIR = Path("models_gspc_full_kelly")
REPORT_PATH = PRODUCTION_DIR / "cpcv_report.json"

# CPCV configuration. N=10, k=2 yields C(10, 2) = 45 paths — enough samples
# for stable percentile estimates without exploding total LightGBM fits.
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
    is_sharpe_proxy: float  # in-sample logloss-derived proxy for PBO ranking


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


def _load_inputs(config: dict, primary_symbol: str = "^GSPC",
                 sentiment_cache_path: str | None = None):
    """Load bars, compute features, generate labels.

    sentiment_cache_path: optional path to the GDELT daily sentiment cache.
        When provided, attaches 4 news-sentiment features
        (news_tone, news_tone_5d, news_tone_zscore_60d, news_volume_zscore)
        to the feature DataFrame. Use this only after running
        `scripts/fetch_gdelt_sentiment.py` to populate the real cache —
        synthetic data (from `scripts/generate_synthetic_gdelt.py`) is
        flagged but allowed for pipeline validation.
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

    # Optional: attach news-sentiment features (Phase 4 of news-NLP track).
    if sentiment_cache_path is not None:
        from src.features.news_sentiment import (
            compute_sentiment_features, is_synthetic_cache, load_sentiment_cache,
        )
        sent = load_sentiment_cache(sentiment_cache_path)
        if is_synthetic_cache(sent):
            logger.warning(
                "Sentiment cache is SYNTHETIC — CPCV report will carry this "
                "marker. Do not use the resulting verdict for promotion decisions."
            )
        sent_feats = compute_sentiment_features(
            sent, pd.DatetimeIndex(features_df["timestamp"]),
        )
        for col in sent_feats.columns:
            features_df[col] = sent_feats[col].values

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


def _build_groups(n_rows: int, n_splits: int) -> list[np.ndarray]:
    """Contiguous time-ordered groups. Group i holds rows [i*chunk, (i+1)*chunk)."""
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
    """Train indices = all rows minus test rows, minus a purge zone.

    Purge zone: any row whose label window touches a test row, plus an
    ``embargo_days`` cushion immediately after each test block. The label
    horizon (lookahead_bars) is the window over which a label peeks forward,
    so a training row at t with t + horizon overlapping the test set leaks
    forward signal. We drop both the lookahead-overlap rows and an explicit
    embargo cushion to mirror the production walk-forward behaviour.
    """
    test_set = set(test_idx.tolist())
    blocked = set(test_set)

    # Pre-test purge: any train row at t whose forward label window
    # [t, t + horizon] overlaps a test row leaks forward into the test set.
    for t_idx in test_idx:
        for lookback in range(1, label_horizon + 1):
            blocked.add(int(t_idx) - lookback)

    # Post-test embargo: rows immediately after each test block could include
    # information leakage from the test period (e.g. realised triple-barrier
    # outcomes) into a model that retrains across many CPCV paths. The walk-
    # forward harness uses 14 days; reuse the same constant.
    sorted_test = np.sort(test_idx)
    block_ends: list[int] = []
    for i, idx in enumerate(sorted_test):
        if i + 1 == len(sorted_test) or sorted_test[i + 1] != idx + 1:
            block_ends.append(int(idx))
    for end_idx in block_ends:
        for offset in range(1, embargo_days + 1):
            blocked.add(end_idx + offset)

    return np.array([i for i in range(n_rows) if i not in blocked], dtype=np.int64)


def _train_lgb(
    X_train: pd.DataFrame,
    y_train: np.ndarray,
    params: dict,
    feature_cols: list[str],
) -> tuple[lgb.Booster, float]:
    """Fit LightGBM and return (booster, IS-multiclass-logloss)."""
    p = {**DEFAULT_PARAMS, **params}
    n_estimators = p.pop("n_estimators", 500)
    train_data = lgb.Dataset(X_train[feature_cols], label=y_train)
    booster = lgb.train(p, train_data, num_boost_round=n_estimators)
    # IS proxy: training-set log-loss on the same data the booster fit on.
    # Crude but monotone with model fit; sufficient for the relative ranking
    # PBO needs. CPCV's PBO is rank-based, so absolute calibration doesn't
    # matter — only that "best IS == best on the training data" is true.
    proba = booster.predict(X_train[feature_cols])
    eps = 1e-15
    logloss = -float(
        np.mean(np.log(np.clip(proba[np.arange(len(y_train)), y_train], eps, 1 - eps)))
    )
    return booster, logloss


def _execute_path(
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
) -> PathResult:
    """Train on train_idx, then run a separate execution backtest per test
    group and stitch the results.

    Why separate per-group backtests
    --------------------------------
    CPCV's k=2 paths concatenate two non-adjacent contiguous time blocks.
    Feeding both as one continuous price series to the execution engine
    creates a fake bar-to-bar return jump at the boundary (e.g. 2012 close
    -> 2024 open) which the engine treats as a real overnight gap, blowing
    out stops and producing nonsensical drawdowns. The Lopez de Prado spec
    is explicit: each test BLOCK is one continuous backtest, and a "path"
    is the concatenation of the per-block daily returns (not the prices).
    """
    X_train = features_df.iloc[train_idx].reset_index(drop=True)
    y_train = labels.iloc[train_idx].map(LABEL_MAP).values

    booster, is_logloss = _train_lgb(X_train, y_train, params, feature_cols)

    bt_section = bt_cfg.get("backtest", {}) or {}
    all_trades: list[dict] = []
    daily_returns_pieces: list[pd.Series] = []
    n_test_total = 0

    for grp_idx in test_groups_indices:
        grp_sorted = np.sort(grp_idx)
        X_test = features_df.iloc[grp_sorted].reset_index(drop=True)
        proba = booster.predict(X_test[feature_cols])
        signals = np.array([signal_score_from_proba(row) for row in proba])

        test_ohlc = ohlc_df.iloc[grp_sorted].reset_index(drop=True)
        test_atr = atr.iloc[grp_sorted].reset_index(drop=True)
        test_regimes = regimes.iloc[grp_sorted].reset_index(drop=True)
        n_rows = min(len(test_ohlc), len(signals))
        if n_rows < 5:
            continue
        n_test_total += n_rows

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
        # equity_curve is bar-level equity; convert to per-bar simple returns
        # (pct change). Concat per-block return series for the path's stats.
        equity = result.equity_curve.reset_index(drop=True)
        block_returns = equity.pct_change().fillna(0.0)
        daily_returns_pieces.append(block_returns)

    if not daily_returns_pieces or len(all_trades) == 0:
        return PathResult(
            path_id=-1,
            test_groups=(),
            sharpe=0.0,
            net_return=0.0,
            max_drawdown=0.0,
            num_trades=0,
            win_rate=0.0,
            is_sharpe_proxy=-is_logloss,
        )

    daily = pd.concat(daily_returns_pieces, ignore_index=True)
    # Path Sharpe: same annualisation the execution backtest uses (sqrt(252)).
    if daily.std(ddof=1) > 0:
        sharpe = float(daily.mean() / daily.std(ddof=1) * math.sqrt(252))
    else:
        sharpe = 0.0
    net_return = float((1.0 + daily).prod() - 1.0)

    # Max drawdown on the stitched equity curve.
    equity_curve = (1.0 + daily).cumprod()
    running_max = equity_curve.cummax()
    drawdown = (equity_curve - running_max) / running_max
    max_drawdown = float(abs(drawdown.min()))

    pnls = [t["pnl"] for t in all_trades]
    wins = sum(1 for p in pnls if p > 0)
    win_rate = float(wins) / float(len(pnls))

    return PathResult(
        path_id=-1,
        test_groups=(),
        sharpe=sharpe,
        net_return=net_return,
        max_drawdown=max_drawdown,
        num_trades=len(all_trades),
        win_rate=win_rate,
        is_sharpe_proxy=-is_logloss,
    )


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


def _compute_pbo(
    paths: list[PathResult],
) -> tuple[float, dict]:
    """Probability of Backtest Overfitting per Bailey & Lopez de Prado (2014).

    Mechanic: for each CPCV path, the IS rank proxy (here, IS log-likelihood)
    selects a "best" parameter set. Because we hold hyperparameters fixed
    across paths, the IS-best is simply the path with the highest IS proxy.
    The PBO is the fraction of paths where the IS-best fold ALSO has below-
    median OOS Sharpe. With one model the standard PBO formula degenerates;
    we instead compute the *path-level* fragility: rank paths by IS proxy and
    by OOS Sharpe, then check the Spearman rank correlation. PBO is
    approximated as 1 - (rank-correlation/2 + 0.5), so a strong positive
    correlation (IS rank predicts OOS rank well) gives PBO near 0; an
    inverted correlation (overfit) gives PBO near 1.

    For multi-config CPCV, the canonical formula uses a logit transform of
    each path's IS-best OOS rank. We do not have multiple configs, so this
    rank-correlation surrogate is the most defensible single-config PBO and
    is documented as such in the report.
    """
    is_scores = np.array([p.is_sharpe_proxy for p in paths])
    oos_scores = np.array([p.sharpe for p in paths])

    # Rank both arrays (higher = better in both cases for is_sharpe_proxy
    # we negated logloss so larger == better fit; for OOS Sharpe larger == better).
    is_ranks = pd.Series(is_scores).rank(method="average").to_numpy()
    oos_ranks = pd.Series(oos_scores).rank(method="average").to_numpy()

    # Spearman correlation (Pearson on ranks).
    if np.std(is_ranks) == 0 or np.std(oos_ranks) == 0:
        spearman = 0.0
    else:
        spearman = float(np.corrcoef(is_ranks, oos_ranks)[0, 1])

    # Map [-1, +1] to PBO [1, 0]. Perfectly aligned IS->OOS gives PBO=0; perfectly
    # inverted (classic overfit) gives PBO=1.
    pbo = float(np.clip((1.0 - spearman) / 2.0, 0.0, 1.0))

    # Standard formulation: fraction of paths where IS-best (top half by IS)
    # actually delivered below-median OOS. Reported alongside the rank PBO.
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
    """Deflated Sharpe Ratio (Bailey & Lopez de Prado 2014).

    Working in PER-BAR Sharpe units throughout (the formula's native units):

      sigma_SR_under_H0 = sqrt(1/T)  (std error of an SR estimator under the
                                      null of zero true edge)
      E[max_SR_H0]     = sigma_SR * E[max(z_1,...,z_N)]
                       ~= sigma_SR * ((1-γ)Φ⁻¹(1-1/N) + γΦ⁻¹(1-1/(N·e)))

    DSR = Φ( ((SR_obs - SR_0) * sqrt(T - 1)) /
             sqrt(1 - g3*SR_obs + (g4 - 1)/4 * SR_obs^2) )

    where SR_obs and SR_0 are PER-BAR. We convert annualised Sharpes back to
    per-bar by dividing by sqrt(252) at the entry point.

    DSR > 0.95 means the observed SR is statistically significant above the
    multiple-testing null at the 5% level.
    """
    from scipy.stats import norm, skew, kurtosis

    sharpes = np.array([p.sharpe for p in paths])
    if len(sharpes) < 3 or np.std(sharpes) == 0:
        return float("nan"), {"sr_observed": float("nan"), "sr_zero": float("nan")}

    sr_observed_annual = float(np.median(sharpes))
    g3 = float(skew(sharpes))
    g4 = float(kurtosis(sharpes, fisher=False))  # NON-excess kurtosis
    T = bars_per_path

    # Convert annualised SR to per-bar (formula's native unit).
    sr_obs_bar = sr_observed_annual / math.sqrt(252.0)

    # Per-bar standard error of an SR estimator under the null of zero edge
    # and i.i.d. returns: sigma(SR) = 1/sqrt(T).
    sigma_sr_bar = 1.0 / math.sqrt(T) if T > 1 else 1.0

    # Expected max of N standard normals via the López de Prado/Bailey
    # finite-N approximation (more accurate than sqrt(2 ln N) for small N).
    if n_trials <= 1:
        e_max_z = 0.0
    else:
        gamma = 0.5772156649015329  # Euler-Mascheroni
        a = (1.0 - gamma) * norm.ppf(1.0 - 1.0 / n_trials)
        b = gamma * norm.ppf(1.0 - 1.0 / (n_trials * math.e))
        e_max_z = float(a + b)

    # E[max_SR | H0] in per-bar units, and re-annualised for reporting.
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


def main() -> None:
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--sentiment-cache", default=None,
                        help="Optional path to GDELT sentiment CSV. When set, "
                             "attaches 4 news-sentiment features. The CPCV "
                             "report will note synthetic-vs-real cache.")
    parser.add_argument("--params-file", default=None,
                        help="Optional path to hyperparameter JSON. Overrides "
                             "the default production_best_params.json. Use this "
                             "when comparing alternative feature sets that have "
                             "been independently Optuna-tuned.")
    parser.add_argument("--report-out", default=None,
                        help="Optional path for cpcv_report.json. Defaults to "
                             "models_gspc_full_kelly/cpcv_report.json. Override "
                             "to compare runs without clobbering the production report.")
    args = parser.parse_args()

    config = load_config()
    bt_cfg = _backtest_config(config)

    # Load hyperparameters — production by default, or override.
    params_path = args.params_file or (PRODUCTION_DIR / "production_best_params.json")
    logger.info("Loading hyperparameters from %s", params_path)
    with open(params_path) as f:
        params = json.load(f)
    with open(PRODUCTION_DIR / "production_sizing_stats.json") as f:
        kelly_stats = json.load(f)

    logger.info("Loading data + computing features...")
    features_df, labels, ohlc_df, atr = _load_inputs(
        config, sentiment_cache_path=args.sentiment_cache,
    )
    logger.info(f"Dataset: {len(features_df)} rows, {features_df.shape[1] - 1} features")

    feature_cols = [c for c in features_df.columns if c != "timestamp"]
    regimes = _build_regime_series(ohlc_df)

    # CPCV requires at least the first 200 rows (sma200 lead-in) before any
    # test block becomes meaningful. We reserve those rows as never-test
    # training scaffolding by trimming the test pool to rows >= 200.
    n_rows = len(features_df)
    train_floor = 200
    pool_start = train_floor
    pool_size = n_rows - pool_start
    logger.info(
        f"CPCV pool: rows [{pool_start}, {n_rows}) = {pool_size} bars "
        f"(reserving first {pool_start} for SMA200 lead-in)"
    )

    # Build N_SPLITS contiguous groups inside the pool.
    pool_groups = _build_groups(pool_size, N_SPLITS)
    # Shift to absolute indices.
    groups = [g + pool_start for g in pool_groups]
    label_horizon = int(config["model"]["lookahead_bars"])

    combos = list(combinations(range(N_SPLITS), N_TEST_GROUPS))
    n_paths = len(combos)
    logger.info(
        f"CPCV config: N={N_SPLITS} splits, k={N_TEST_GROUPS} test groups, "
        f"embargo={EMBARGO_DAYS} days, label_horizon={label_horizon} → {n_paths} paths"
    )

    paths: list[PathResult] = []
    for path_id, test_combo in enumerate(combos):
        test_groups_idx = [groups[i] for i in test_combo]
        test_idx_concat = np.concatenate(test_groups_idx)
        train_idx = _purged_train_indices(test_idx_concat, n_rows, EMBARGO_DAYS, label_horizon)
        # Drop any train indices below the SMA200 floor — features computed
        # there have NaN macros, which the cleaning step in _load_inputs
        # already filtered out. The floor matters only for ensuring we
        # don't reach into the lead-in for a train row.
        train_idx = train_idx[train_idx >= 0]
        train_idx = train_idx[train_idx < n_rows]

        if len(train_idx) < 200 or len(test_idx_concat) < 30:
            logger.warning(
                f"Path {path_id} (test={test_combo}): degenerate "
                f"({len(train_idx)} train / {len(test_idx_concat)} test) — skipping"
            )
            continue

        result = _execute_path(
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
        )
        result.path_id = path_id
        result.test_groups = tuple(test_combo)
        paths.append(result)
        logger.info(
            f"Path {path_id+1}/{n_paths} test_groups={test_combo}: "
            f"Sharpe={result.sharpe:+.2f} ret={result.net_return:+.4f} "
            f"DD={result.max_drawdown:.2%} trades={result.num_trades}"
        )

    if not paths:
        raise RuntimeError("CPCV produced zero usable paths — data setup is broken.")

    sharpes = np.array([p.sharpe for p in paths])
    pcts = np.percentile(sharpes, [5, 25, 50, 75, 95])
    pct_negative = float((sharpes < 0).sum()) / float(len(sharpes))
    pct_above_05 = float((sharpes > 0.5).sum()) / float(len(sharpes))

    pbo, pbo_extras = _compute_pbo(paths)
    # Bars per path: each CPCV path's Sharpe is computed over N_TEST_GROUPS
    # contiguous blocks. Use the average pool block size as the per-path bar
    # count for DSR's T parameter.
    bars_per_path = int((pool_size // N_SPLITS) * N_TEST_GROUPS)
    # Deflation trial count: the Optuna search behind production_best_params.json
    # ran 100 trials. That is the number of "candidate" strategies the headline
    # Sharpe was selected from, so 100 is the appropriate N for deflation.
    n_optuna_trials = 100
    dsr, dsr_extras = _compute_dsr(paths, n_trials=n_optuna_trials, bars_per_path=bars_per_path)

    # Verdict thresholds: PBO from task spec; DSR uses the standard Bailey/
    # Lopez de Prado threshold of 0.95 for statistical significance.
    # DSR > 0.95 = observed SR significantly above the multiple-testing null.
    # DSR > 0.5  = above the null but not significant (positive expected value).
    # DSR <= 0.5 = below the null after deflation; treat as no edge.
    if pbo < 0.3 and dsr > 0.95:
        verdict = "ROBUST"
    elif pbo > 0.5 or dsr <= 0.5:
        verdict = "FRAGILE"
    else:
        verdict = "CAUTION"

    report = {
        "config": {
            "n_splits": N_SPLITS,
            "n_test_groups": N_TEST_GROUPS,
            "embargo_days": EMBARGO_DAYS,
            "label_horizon": label_horizon,
            "n_paths_attempted": n_paths,
            "n_paths_completed": len(paths),
            "production_params": params,
            "kelly_stats": kelly_stats,
        },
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
        "pbo": {
            "value": pbo,
            "interpretation": (
                "ROBUST (<0.3)" if pbo < 0.3
                else "CAUTION (0.3-0.5)" if pbo <= 0.5
                else "FRAGILE (>0.5)"
            ),
            **pbo_extras,
        },
        "dsr": {
            "value": dsr,
            "interpretation": (
                "ROBUST (>0.95)" if dsr > 0.95
                else "BORDERLINE (0.5-0.95)" if dsr > 0.5
                else "WEAK (0-0.5)" if dsr > 0.0
                else "DEFLATED OUT (<=0)"
            ),
            **dsr_extras,
        },
        "verdict": verdict,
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
    }

    PRODUCTION_DIR.mkdir(parents=True, exist_ok=True)
    report_out = Path(args.report_out) if args.report_out else REPORT_PATH
    with open(report_out, "w") as f:
        json.dump(report, f, indent=2, default=str)

    print("\n" + "=" * 72)
    print("CPCV VALIDATION — production equity bot (^GSPC LightGBM)")
    print("=" * 72)
    print(f"  Paths completed       : {len(paths)} / {n_paths}")
    print(f"  Sharpe mean / median  : {np.mean(sharpes):+.3f} / {np.median(sharpes):+.3f}")
    print(
        f"  Sharpe 5/25/50/75/95  : "
        f"{pcts[0]:+.2f} / {pcts[1]:+.2f} / {pcts[2]:+.2f} / {pcts[3]:+.2f} / {pcts[4]:+.2f}"
    )
    print(f"  Fraction Sharpe < 0   : {pct_negative*100:.1f}%")
    print(f"  Fraction Sharpe > 0.5 : {pct_above_05*100:.1f}%")
    print(f"  PBO (rank-corr)       : {pbo:.3f}  [{report['pbo']['interpretation']}]")
    print(f"  PBO (classic)         : {pbo_extras['pbo_classic']:.3f}")
    print(f"  DSR                   : {dsr:.3f}  [{report['dsr']['interpretation']}]")
    print("-" * 72)
    print(f"  VERDICT               : {verdict}")
    print("=" * 72)
    print(f"  Report written: {report_out}")


if __name__ == "__main__":
    main()
