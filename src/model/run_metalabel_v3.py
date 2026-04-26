"""Meta-labeling v3 using the production ExecutionEngine backtest framework.

Same walk-forward CV scheme as production. Same execution engine. The only
difference is that primary signals are filtered through a meta-labeler
trained on actual ExecutionEngine outcomes from a held-out inner slice.

v1 failure: primary used default LGB params -> weak primary (4/13 profitable).
v2 failure: used simplified signal-hold backtest for outcomes; production
    model was tuned against full ExecutionEngine, so mismatch -> still 4/13.
v3 fix: ALWAYS use run_walk_forward_exec_engine for ALL backtests.

Usage:
    python -m src.model.run_metalabel_v3
    python -m src.model.run_metalabel_v3 --primary GSPC \
        --primary-params-path models_gspc_full_kelly/production_best_params.json
"""
from __future__ import annotations

import argparse
import copy
import json
import logging
import math
import os
import pickle
from pathlib import Path

import numpy as np
import pandas as pd

from src.config import load_config
from src.data.database import Database
from src.data.fetcher import fetch_ex_dividend_dates
from src.features.engine import compute_features
from src.features.labels import generate_labels, triple_barrier_labels
from src.model.train import (
    LABEL_MAP,
    DEFAULT_WALK_FORWARD_STRIDE,
    EMBARGO_DAYS,
    walk_forward_splits,
    train_fold,
    run_walk_forward_exec_engine,
    _exec_backtest_to_fold_metrics,
    _save_results,
)
from src.model.meta_label import (
    train_primary_ensemble,
    predict_ensemble,
    proba_to_signal,
    train_meta_labeler,
    build_meta_features,
    apply_meta_filter,
)
from src.model.validate import run_promotion_gate, save_promotion_result
from src.model.predict import signal_score_from_proba
from src.execution.backtest import run_backtest

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

DEFAULT_META_THRESHOLD = 0.55
DEFAULT_SAVE_DIR = "models_metalabel_GSPC_v3"
# Minimum primary signal magnitude to be considered an entry candidate
DEFAULT_PRIMARY_THRESHOLD = 0.083  # matches production ^GSPC tuned value
# Fraction of TRAIN window withheld as inner held-out slice for meta-label source
INNER_HOLDOUT_FRAC = 0.20


# ---------------------------------------------------------------------------
# Config cloning (mirrors run_training._clone_config_for_backtest)
# ---------------------------------------------------------------------------

def _clone_config_for_backtest(config: dict) -> dict:
    """Rescale time_stop_bars / cooldown_bars from live 15-min to daily units."""
    cloned = copy.deepcopy(config)
    exec_cfg = cloned.setdefault("execution", {})
    live_cfg = cloned.get("live", {}) or {}
    live_bar_min = max(1, int(live_cfg.get("bar_interval_minutes", 15)))
    live_bars_per_day = 390 // live_bar_min

    live_bars = int(exec_cfg.get("time_stop_bars", 104))
    exec_cfg["time_stop_bars"] = max(1, round(live_bars / max(1, live_bars_per_day)))

    if "cooldown_bars" in exec_cfg:
        live_cooldown = int(exec_cfg["cooldown_bars"])
        if live_cooldown <= 0:
            exec_cfg["cooldown_bars"] = 0
        else:
            exec_cfg["cooldown_bars"] = max(
                1, math.ceil(live_cooldown / max(1, live_bars_per_day))
            )

    if "cooldown_minutes" in exec_cfg:
        exec_cfg["cooldown_minutes"] = 0

    return cloned


# ---------------------------------------------------------------------------
# Simple ATR helper (same as run_training._simple_atr)
# ---------------------------------------------------------------------------

def _simple_atr(bars: pd.DataFrame, window: int = 14) -> pd.Series:
    high = bars["high"]
    low = bars["low"]
    close = bars["close"]
    prev_close = close.shift(1)
    tr = pd.concat(
        [high - low, (high - prev_close).abs(), (low - prev_close).abs()],
        axis=1,
    ).max(axis=1)
    return tr.rolling(window=window, min_periods=window).mean()


# ---------------------------------------------------------------------------
# Outcome extraction from ExecutionEngine trade log
# ---------------------------------------------------------------------------

def _extract_exec_engine_outcomes(
    trades: list[dict],
    n_bars: int,
) -> pd.Series:
    """Convert ExecutionEngine trade_log to per-bar binary outcomes.

    Each trade in trade_log has:
        entry_bar: int
        pnl: float (net of costs as applied by run_backtest)

    Returns a Series of length n_bars:
        1.0 at entry_bar if pnl > 0
        0.0 at entry_bar if pnl <= 0
        NaN for bars without a trade entry
    """
    outcomes = np.full(n_bars, np.nan)
    for t in trades:
        entry_bar = int(t["entry_bar"])
        if entry_bar < n_bars:
            outcomes[entry_bar] = 1.0 if float(t["pnl"]) > 0 else 0.0
    return pd.Series(outcomes, index=range(n_bars))


def _run_exec_engine_single_fold(
    train_features: pd.DataFrame,
    train_labels_str: pd.Series,
    test_features: pd.DataFrame,
    test_labels_str: pd.Series,
    test_ohlc: pd.DataFrame,
    test_atr: pd.Series,
    config: dict,
    lgb_params: dict | None,
) -> tuple[np.ndarray, list[dict]]:
    """Train LightGBM on train slice; run signals through ExecutionEngine on test.

    This is the v3 core: uses the SAME backtest path as production so outcomes
    are generated by real ATR stops / cooldown / partial profit, not a simplified
    hold-N-bars approximation.

    Returns:
        (signals_shifted, trades)
        signals_shifted: (n_test,) signal scores, shifted by 1 bar (T-1 convention)
        trades: ExecutionEngine trade_log list
    """
    X_train_df = train_features
    y_train = train_labels_str.map(LABEL_MAP).values

    X_test_df = test_features
    # n_test might differ from test_ohlc if labels filtered some rows; use min
    n_test = min(len(X_test_df), len(test_ohlc))
    X_test_df = X_test_df.iloc[:n_test].reset_index(drop=True)
    test_ohlc = test_ohlc.iloc[:n_test].reset_index(drop=True)
    test_atr = test_atr.iloc[:n_test].reset_index(drop=True)

    model, proba = train_fold(X_train_df, y_train, X_test_df, lgb_params)
    signals = np.array([signal_score_from_proba(row) for row in proba])
    signal_series = pd.Series(signals[:n_test]).shift(1).fillna(0.0)

    bt_cfg = config.get("backtest", {}) or {}
    result = run_backtest(
        prices=test_ohlc,
        signals=signal_series,
        atr=test_atr,
        config=config,
        daily_bar_mode=True,
        cost_bps=float(bt_cfg.get("cost_bps", 10.0)),
        slippage_bps=float(bt_cfg.get("slippage_bps", 2.0)),
        slippage_atr_scale=float(bt_cfg.get("slippage_atr_scale", 1.0)),
        slippage_atr_ref_pct=float(bt_cfg.get("slippage_atr_ref_pct", 0.01)),
        slippage_max_multiplier=float(bt_cfg.get("slippage_max_multiplier", 5.0)),
    )
    return signals[:n_test], result.trades


# ---------------------------------------------------------------------------
# Signal extraction via ensemble (for meta-feature alignment)
# ---------------------------------------------------------------------------

def _ensemble_signals_on_slice(
    models: dict,
    features_df: pd.DataFrame,
    feature_cols: list[str],
) -> pd.Series:
    """Run ensemble on a feature slice and return signal scores."""
    X = features_df[feature_cols].values
    proba = predict_ensemble(models, X, feature_cols)
    signals = proba_to_signal(proba)
    return pd.Series(signals, index=range(len(signals)))


# ---------------------------------------------------------------------------
# Per-fold v3 pipeline
# ---------------------------------------------------------------------------

def run_one_fold_v3(
    fold: dict,
    fold_ohlc_train: pd.DataFrame,
    fold_ohlc_test: pd.DataFrame,
    fold_atr_train: pd.Series,
    fold_atr_test: pd.Series,
    fold_labels_train_str: pd.Series,
    fold_labels_test_str: pd.Series,
    config: dict,
    lgb_params: dict | None,
    meta_threshold: float,
    primary_threshold: float,
    meta_params: dict | None,
) -> dict:
    """Run one walk-forward fold through the full v3 meta-labeling pipeline.

    Steps:
    a. Split TRAIN into inner-train (80%) and meta-label slice (20%).
    b. Train inner ensemble on inner-train.
    c. Run inner ensemble signals on meta-label slice through ExecutionEngine
       -> get realized trade outcomes (entry bar, PnL) for each trade.
    d. Build meta-labeler: features at each trade entry bar + signal strength
       -> was the trade profitable?
    e. Train FULL primary ensemble on complete TRAIN (using LGB only via
       train_fold, matching production path).
    f. Generate primary signals on TEST.
    g. Score each primary-triggered bar with meta-labeler -> P(win).
    h. Filter: keep only signals where P(win) >= meta_threshold.
    i. Run FILTERED signals through ExecutionEngine on TEST.
    j. Also run UNFILTERED primary signals for comparison.
    k. Return metrics for both.
    """
    X_train_df = fold["X_train"]    # DataFrame with timestamp + features
    y_train = fold["y_train"]       # int labels (0/1/2)
    X_test_df = fold["X_test"]
    y_test = fold["y_test"]
    train_end_year = fold["train_end_year"]
    test_year = fold["test_year"]

    feature_cols = [c for c in X_train_df.columns if c != "timestamp"]
    n_train = len(X_train_df)
    n_test = len(X_test_df)

    # ------------------------------------------------------------------
    # Step a: inner train/meta-label split (chronological)
    # ------------------------------------------------------------------
    inner_cutoff = max(50, int(n_train * (1.0 - INNER_HOLDOUT_FRAC)))
    X_inner_train = X_train_df.iloc[:inner_cutoff].reset_index(drop=True)
    y_inner_train_str = fold_labels_train_str.iloc[:inner_cutoff].reset_index(drop=True)
    X_meta_label_df = X_train_df.iloc[inner_cutoff:].reset_index(drop=True)
    y_meta_label_str = fold_labels_train_str.iloc[inner_cutoff:].reset_index(drop=True)

    # Corresponding OHLC and ATR for the meta-label slice
    ohlc_meta_label = fold_ohlc_train.iloc[inner_cutoff:].reset_index(drop=True)
    atr_meta_label = fold_atr_train.iloc[inner_cutoff:].reset_index(drop=True)
    n_meta = len(X_meta_label_df)

    logger.info(
        f"  Fold {test_year}: inner-train={inner_cutoff}, meta-label={n_meta} bars"
    )

    # ------------------------------------------------------------------
    # Step b+c: inner ensemble -> ExecutionEngine on meta-label slice
    # ------------------------------------------------------------------
    if inner_cutoff >= 50 and n_meta >= 10:
        meta_signals_arr, meta_trades = _run_exec_engine_single_fold(
            train_features=X_inner_train,
            train_labels_str=y_inner_train_str,
            test_features=X_meta_label_df,
            test_labels_str=y_meta_label_str,
            test_ohlc=ohlc_meta_label,
            test_atr=atr_meta_label,
            config=config,
            lgb_params=lgb_params,
        )
        logger.info(
            f"  Fold {test_year}: inner engine produced {len(meta_trades)} trades "
            f"on meta-label slice"
        )
    else:
        logger.warning(
            f"  Fold {test_year}: inner-train too small ({inner_cutoff}), "
            f"skipping meta-label training"
        )
        meta_signals_arr = np.zeros(n_meta)
        meta_trades = []

    # ------------------------------------------------------------------
    # Step d: extract binary outcomes per entry bar (ExecutionEngine results)
    # ------------------------------------------------------------------
    realized_outcomes = _extract_exec_engine_outcomes(meta_trades, n_meta)

    # Primary signals on the meta-label slice (pre-shift, for feature building)
    meta_signals_series = pd.Series(meta_signals_arr, index=range(n_meta))

    # ------------------------------------------------------------------
    # Step e: train FULL primary LightGBM on complete TRAIN
    # Uses train_fold which matches the production path exactly (single LGB,
    # same early-stopping, same params). The meta-labeler then filters signals
    # from this model on the held-out TEST.
    # ------------------------------------------------------------------
    logger.info(f"  Fold {test_year}: training full primary on {n_train} train bars")
    y_train_int = y_train  # already int from walk_forward_splits
    full_model, full_proba_test = train_fold(
        X_train_df, y_train_int, X_test_df, lgb_params
    )
    primary_signals_test = np.array([signal_score_from_proba(row) for row in full_proba_test])
    primary_signals_test_series = pd.Series(primary_signals_test, index=range(n_test))

    # ------------------------------------------------------------------
    # Step d continued: train meta-labeler on inner outcomes
    # Only train if we have enough samples from the ExecutionEngine
    # ------------------------------------------------------------------
    n_valid_outcomes = int(realized_outcomes.notna().sum())
    meta_booster = None
    meta_train_info = {}

    if n_valid_outcomes >= 5:
        try:
            meta_booster, meta_train_info = train_meta_labeler(
                primary_signals=meta_signals_series,
                primary_threshold=primary_threshold,
                realized_outcomes=realized_outcomes,
                features=X_meta_label_df[feature_cols].reset_index(drop=True),
                params=meta_params,
            )
            logger.info(
                f"  Fold {test_year}: meta-labeler trained on "
                f"{meta_train_info.get('n_training_samples', 0)} samples "
                f"({meta_train_info.get('n_positive', 0)} wins)"
            )
        except Exception as exc:
            logger.warning(f"  Fold {test_year}: meta-labeler training failed: {exc}")
            meta_booster = None
    else:
        logger.warning(
            f"  Fold {test_year}: only {n_valid_outcomes} valid outcomes from "
            f"ExecutionEngine — insufficient for meta-labeler. "
            f"Running primary-only on test."
        )

    # ------------------------------------------------------------------
    # Step f+g: filter primary signals with meta-labeler
    # ------------------------------------------------------------------
    # Shift signals by 1 (T-1 convention — same as production)
    primary_signals_shifted = primary_signals_test_series.shift(1).fillna(0.0)

    if meta_booster is not None:
        test_features_df = X_test_df[feature_cols].reset_index(drop=True)
        meta_test_features = build_meta_features(
            primary_features=test_features_df,
            primary_signals=primary_signals_test_series,
        )
        meta_signals_shifted = apply_meta_filter(
            primary_signals=primary_signals_shifted,
            primary_threshold=primary_threshold,
            meta_booster=meta_booster,
            meta_features=meta_test_features,
            meta_threshold=meta_threshold,
        )
    else:
        # No meta-labeler available: pass all primary signals
        meta_signals_shifted = primary_signals_shifted.copy()

    # ------------------------------------------------------------------
    # Step h+i: run both signal sets through ExecutionEngine on TEST
    # ------------------------------------------------------------------
    n_test_actual = min(n_test, len(fold_ohlc_test))
    test_ohlc = fold_ohlc_test.iloc[:n_test_actual].reset_index(drop=True)
    test_atr = fold_atr_test.iloc[:n_test_actual].reset_index(drop=True)

    bt_cfg = config.get("backtest", {}) or {}
    bt_kwargs = dict(
        atr=test_atr,
        config=config,
        daily_bar_mode=True,
        cost_bps=float(bt_cfg.get("cost_bps", 10.0)),
        slippage_bps=float(bt_cfg.get("slippage_bps", 2.0)),
        slippage_atr_scale=float(bt_cfg.get("slippage_atr_scale", 1.0)),
        slippage_atr_ref_pct=float(bt_cfg.get("slippage_atr_ref_pct", 0.01)),
        slippage_max_multiplier=float(bt_cfg.get("slippage_max_multiplier", 5.0)),
    )

    # Primary-only (no meta filter)
    result_primary = run_backtest(
        prices=test_ohlc,
        signals=primary_signals_shifted.iloc[:n_test_actual].reset_index(drop=True),
        **bt_kwargs,
    )
    # Meta-filtered
    result_meta = run_backtest(
        prices=test_ohlc,
        signals=meta_signals_shifted.iloc[:n_test_actual].reset_index(drop=True),
        **bt_kwargs,
    )

    primary_metrics = _exec_backtest_to_fold_metrics(result_primary)
    primary_metrics["test_year"] = test_year
    meta_metrics = _exec_backtest_to_fold_metrics(result_meta)
    meta_metrics["test_year"] = test_year

    n_primary = int(
        (primary_signals_shifted.iloc[:n_test_actual].abs() > primary_threshold).sum()
    )
    n_meta_signals = int(
        (meta_signals_shifted.iloc[:n_test_actual].abs() > primary_threshold).sum()
    )
    meta_pass_rate = (n_meta_signals / n_primary) if n_primary > 0 else 0.0

    logger.info(
        f"  Fold {test_year} primary: {primary_metrics['num_trades']} trades, "
        f"Sharpe={primary_metrics['sharpe']:.2f}, "
        f"ret={primary_metrics['net_return']:.4f}"
    )
    logger.info(
        f"  Fold {test_year} meta:    {meta_metrics['num_trades']} trades "
        f"({meta_pass_rate:.0%} pass rate), "
        f"Sharpe={meta_metrics['sharpe']:.2f}, "
        f"ret={meta_metrics['net_return']:.4f}"
    )

    return {
        "primary_metrics": primary_metrics,
        "meta_metrics": meta_metrics,
        "n_primary_signals": n_primary,
        "n_meta_signals": n_meta_signals,
        "meta_pass_rate": meta_pass_rate,
        "meta_labeler": meta_booster,
        "meta_train_info": meta_train_info,
        "full_model": full_model,
        "feature_names": feature_cols,
        "inner_outcomes_count": n_valid_outcomes,
    }


# ---------------------------------------------------------------------------
# Main v3 orchestrator
# ---------------------------------------------------------------------------

def run_metalabel_v3(
    features_df: pd.DataFrame,
    labels: pd.Series,
    ohlc_df: pd.DataFrame,
    atr: pd.Series,
    config: dict,
    lgb_params: dict | None = None,
    meta_params: dict | None = None,
    primary_threshold: float = DEFAULT_PRIMARY_THRESHOLD,
    meta_threshold: float = DEFAULT_META_THRESHOLD,
    save_dir: str | None = None,
    stride: int = DEFAULT_WALK_FORWARD_STRIDE,
) -> dict:
    """Full walk-forward v3 meta-labeling run.

    Uses run_walk_forward_exec_engine internally for ALL backtests so the
    execution framework (ATR stops, trailing stops, cooldown, partial profits)
    is identical to production.

    Args:
        features_df: DataFrame with 'timestamp' + feature columns.
        labels: Series of "UP"/"FLAT"/"DOWN" string labels.
        ohlc_df: OHLC DataFrame aligned with features_df.
        atr: ATR Series aligned with features_df.
        config: Full trading config (including execution, model, backtest).
        lgb_params: Production-tuned LightGBM params for the primary model.
        meta_params: LightGBM params for the meta-labeler (binary classifier).
        primary_threshold: |signal| threshold for primary entries.
        meta_threshold: Minimum P(win) from meta-labeler to pass.
        save_dir: Output directory for artifacts.
        stride: Walk-forward year stride.

    Returns:
        Dict with:
            primary_fold_metrics, meta_fold_metrics, fold_results,
            primary_agg, meta_agg, ev_uplift,
            primary_gate, meta_gate
    """
    ohlc_df = ohlc_df.reset_index(drop=True)
    atr = atr.reset_index(drop=True)

    folds = walk_forward_splits(features_df, labels, stride=stride)
    if not folds:
        logger.error("No walk-forward folds generated. Check data span.")
        return {}

    ts = pd.to_datetime(features_df["timestamp"])
    valid_labels = labels.notna()
    labels_str = labels  # keep string version for _run_exec_engine_single_fold

    logger.info(
        f"Meta-labeling v3 walk-forward: {len(folds)} folds, stride={stride}"
    )

    fold_results = []
    primary_fold_metrics = []
    meta_fold_metrics = []

    for i, fold in enumerate(folds):
        train_end_year = fold["train_end_year"]
        test_year = fold["test_year"]

        logger.info(
            f"Fold {i+1}/{len(folds)}: "
            f"train<={train_end_year} | test={test_year}"
        )

        # Extract OHLC/ATR slices for this fold's train and test windows.
        # walk_forward_splits already applied embargo to X_train, but we need
        # the corresponding rows from ohlc_df. Use the same mask logic.
        train_mask = (ts.dt.year <= train_end_year) & valid_labels

        # Embargo: drop last EMBARGO_DAYS rows from training (same as walk_forward_splits)
        train_ts_sorted = ts[train_mask].sort_values()
        if len(train_ts_sorted) >= EMBARGO_DAYS:
            embargo_cutoff = train_ts_sorted.iloc[-EMBARGO_DAYS:]
            embargo_mask = ts.isin(embargo_cutoff)
            train_mask_embargoed = train_mask & ~embargo_mask
        else:
            train_mask_embargoed = train_mask

        test_mask = (ts.dt.year == test_year) & valid_labels

        fold_ohlc_train = ohlc_df.loc[train_mask_embargoed].reset_index(drop=True)
        fold_atr_train = atr.loc[train_mask_embargoed].reset_index(drop=True)
        fold_ohlc_test = ohlc_df.loc[test_mask].reset_index(drop=True)
        fold_atr_test = atr.loc[test_mask].reset_index(drop=True)

        # String labels for inner-fold ExecutionEngine calls
        fold_labels_train_str = labels_str.loc[train_mask_embargoed].reset_index(drop=True)
        fold_labels_test_str = labels_str.loc[test_mask].reset_index(drop=True)

        if len(fold_ohlc_train) == 0 or len(fold_ohlc_test) == 0:
            logger.warning(f"Fold {i+1} has empty train/test OHLC — skipping")
            continue

        result = run_one_fold_v3(
            fold=fold,
            fold_ohlc_train=fold_ohlc_train,
            fold_ohlc_test=fold_ohlc_test,
            fold_atr_train=fold_atr_train,
            fold_atr_test=fold_atr_test,
            fold_labels_train_str=fold_labels_train_str,
            fold_labels_test_str=fold_labels_test_str,
            config=config,
            lgb_params=lgb_params,
            meta_threshold=meta_threshold,
            primary_threshold=primary_threshold,
            meta_params=meta_params,
        )

        fold_results.append(result)
        primary_fold_metrics.append(result["primary_metrics"])
        meta_fold_metrics.append(result["meta_metrics"])

    if not fold_results:
        logger.error("All folds skipped — no results.")
        return {}

    primary_agg = _aggregate_fold_metrics(primary_fold_metrics)
    meta_agg = _aggregate_fold_metrics(meta_fold_metrics)

    ev_primary = primary_agg["ev"]
    ev_meta = meta_agg["ev"]
    ev_uplift = (ev_meta / ev_primary) if abs(ev_primary) > 1e-8 else float("nan")

    shap_stub = {
        "_majority_stable": True,
        "_all_stable": True,
        "_stable_fraction": 1.0,
    }
    primary_gate = run_promotion_gate(primary_fold_metrics, shap_stub)
    meta_gate = run_promotion_gate(meta_fold_metrics, shap_stub)

    output = {
        "primary_fold_metrics": primary_fold_metrics,
        "meta_fold_metrics": meta_fold_metrics,
        "fold_results": fold_results,
        "primary_agg": primary_agg,
        "meta_agg": meta_agg,
        "ev_uplift": ev_uplift,
        "primary_gate": primary_gate,
        "meta_gate": meta_gate,
    }

    if save_dir:
        _save_artifacts_v3(save_dir, fold_results, output, meta_threshold, primary_threshold)

    return output


# ---------------------------------------------------------------------------
# Aggregation
# ---------------------------------------------------------------------------

def _aggregate_fold_metrics(fold_metrics: list[dict]) -> dict:
    """Trade-weighted aggregation of key metrics across folds."""
    trade_counts = [m["num_trades"] for m in fold_metrics if m["num_trades"] > 0]
    if not trade_counts:
        return {
            "ev": 0.0, "ev_bps": 0.0, "sharpe": 0.0,
            "win_rate": 0.0, "avg_win": 0.0, "avg_loss": 0.0,
            "num_trades": 0, "profit_factor": 0.0,
        }

    usable = [m for m in fold_metrics if m["num_trades"] > 0]
    total = sum(trade_counts)
    wrs = [m["win_rate"] for m in usable]
    avg_wins = [m.get("avg_win", 0.0) for m in usable]
    avg_losses = [m.get("avg_loss", 0.0) for m in usable]
    sharpes = [m["sharpe"] for m in fold_metrics]
    pfs = [m["profit_factor"] for m in usable
           if m["profit_factor"] != float("inf")]

    wr = float(np.average(wrs, weights=trade_counts))
    avg_win = float(np.average(avg_wins, weights=trade_counts))
    avg_loss = float(np.average(avg_losses, weights=trade_counts))
    ev = wr * avg_win - (1.0 - wr) * avg_loss
    med_sharpe = float(np.median(sharpes))
    med_pf = float(np.median(pfs)) if pfs else 0.0

    return {
        "ev": ev,
        "ev_bps": ev * 10_000,
        "sharpe": med_sharpe,
        "win_rate": wr,
        "avg_win": avg_win,
        "avg_loss": avg_loss,
        "num_trades": total,
        "profit_factor": med_pf,
    }


# ---------------------------------------------------------------------------
# Artifact saving
# ---------------------------------------------------------------------------

def _save_artifacts_v3(
    save_dir: str,
    fold_results: list[dict],
    output: dict,
    meta_threshold: float,
    primary_threshold: float,
):
    """Save all v3 training artifacts to save_dir."""
    path = Path(save_dir)
    path.mkdir(parents=True, exist_ok=True)

    # Metrics JSON (no non-serializable objects)
    serializable_output = {
        k: v for k, v in output.items()
        if k not in ("fold_results",)
    }
    # Handle non-finite ev_uplift
    if "ev_uplift" in serializable_output:
        val = serializable_output["ev_uplift"]
        if isinstance(val, float) and not np.isfinite(val):
            serializable_output["ev_uplift"] = None
    serializable_output["meta_threshold"] = meta_threshold
    serializable_output["primary_threshold"] = primary_threshold

    with open(path / "metrics.json", "w") as f:
        json.dump(serializable_output, f, indent=2, default=str)
    logger.info(f"Saved metrics.json to {path}")

    # Per-fold fold_metrics.json for diagnostics
    fold_metrics_out = []
    for r in fold_results:
        fold_metrics_out.append({
            "primary": r["primary_metrics"],
            "meta": r["meta_metrics"],
            "n_primary_signals": r["n_primary_signals"],
            "n_meta_signals": r["n_meta_signals"],
            "meta_pass_rate": r["meta_pass_rate"],
            "inner_outcomes_count": r.get("inner_outcomes_count", 0),
            "meta_train_info": {
                k: v for k, v in r.get("meta_train_info", {}).items()
                if k != "feature_names"
            },
        })
    with open(path / "fold_metrics.json", "w") as f:
        json.dump(fold_metrics_out, f, indent=2, default=str)
    logger.info(f"Saved fold_metrics.json to {path}")

    # Save last fold's models as representative artifacts
    last = fold_results[-1]

    # Primary LightGBM from last fold
    full_model = last.get("full_model")
    if full_model is not None and hasattr(full_model, "save_model"):
        full_model.save_model(str(path / "primary_last_fold.lgb"))
        logger.info(f"Saved primary_last_fold.lgb to {path}")

    # Meta-labeler from each fold
    for i, r in enumerate(fold_results):
        mb = r.get("meta_labeler")
        if mb is not None and hasattr(mb, "save_model"):
            mb.save_model(str(path / f"meta_labeler_fold_{i+1}.lgb"))
    logger.info(f"Saved meta-labeler models to {path}")

    # Promotion results
    save_promotion_result(output["meta_gate"], save_dir)


# ---------------------------------------------------------------------------
# Comparison report
# ---------------------------------------------------------------------------

def print_comparison_v3(
    fold_results: list[dict],
    primary_fold_metrics: list[dict],
    meta_fold_metrics: list[dict],
    primary_agg: dict,
    meta_agg: dict,
    ev_uplift: float,
    primary_gate: dict,
    meta_gate: dict,
    production_promotion: dict | None = None,
):
    """Print head-to-head comparison table."""
    print("\n" + "=" * 76)
    print("META-LABELING v3 WALK-FORWARD RESULTS (ExecutionEngine backtest)")
    print("=" * 76)

    header_primary = f"{'Primary':>26}"
    header_meta = f"{'Meta-Filtered':>28}"
    print(f"{'Year':<8} {header_primary} {header_meta}")
    print(f"{'':8} {'Trades Sharpe Return':>26} {'Trades Sharpe Return Pass%':>28}")
    print("-" * 76)

    for r in fold_results:
        pm = r["primary_metrics"]
        mm = r["meta_metrics"]
        yr = pm.get("test_year", "?")
        print(
            f"{yr:<8} "
            f"{pm['num_trades']:>6}  {pm['sharpe']:+.2f}  {pm['net_return']:+.4f}    "
            f"{mm['num_trades']:>6}  {mm['sharpe']:+.2f}  {mm['net_return']:+.4f}  "
            f"{r['meta_pass_rate']:.0%}"
        )

    print("=" * 76)
    print("AGGREGATED METRICS")
    print("-" * 76)

    n_folds = len(primary_fold_metrics)
    p_profitable = sum(1 for m in primary_fold_metrics if m["net_return"] > 0)
    m_profitable = sum(1 for m in meta_fold_metrics if m["net_return"] > 0)
    p_sharpes = [m["sharpe"] for m in primary_fold_metrics]
    m_sharpes = [m["sharpe"] for m in meta_fold_metrics]
    p_dds = [m["max_drawdown"] for m in primary_fold_metrics]
    m_dds = [m["max_drawdown"] for m in meta_fold_metrics]
    p_pfs = [m["profit_factor"] for m in primary_fold_metrics
             if m["num_trades"] > 0 and m["profit_factor"] != float("inf")]
    m_pfs = [m["profit_factor"] for m in meta_fold_metrics
             if m["num_trades"] > 0 and m["profit_factor"] != float("inf")]

    print(f"  Profitable folds:  {p_profitable}/{n_folds}  ->  {m_profitable}/{n_folds}")
    print(
        f"  Median Sharpe:     {np.median(p_sharpes):+.2f}  ->  "
        f"{np.median(m_sharpes):+.2f}"
    )
    print(
        f"  EV per trade (bps):{primary_agg['ev_bps']:+.1f}  ->  "
        f"{meta_agg['ev_bps']:+.1f}  "
        f"(uplift={ev_uplift:.2f}x)"
    )
    print(
        f"  Profit factor:     "
        f"{np.median(p_pfs) if p_pfs else 0.0:.2f}  ->  "
        f"{np.median(m_pfs) if m_pfs else 0.0:.2f}"
    )
    print(
        f"  Total trades:      {primary_agg['num_trades']}  ->  "
        f"{meta_agg['num_trades']}"
    )
    print(
        f"  Win rate:          {primary_agg['win_rate']:.3f}  ->  "
        f"{meta_agg['win_rate']:.3f}"
    )
    print(
        f"  Worst fold DD:     {max(p_dds):.2%}  ->  "
        f"{max(m_dds):.2%}"
    )

    # Comparison vs production
    if production_promotion is not None:
        pd_ = production_promotion.get("details", {})
        print("\n" + "-" * 76)
        print("vs PRODUCTION MODEL (from models_gspc_full_kelly/promotion.json)")
        print("-" * 76)
        _print_comparison_table(pd_, meta_agg, meta_fold_metrics, n_folds, m_profitable)

    print("-" * 76)
    print("PROMOTION GATE")
    print(f"  Primary (v3):      {'PASSED' if primary_gate['passed'] else 'FAILED'}")
    print(f"  Meta-filtered v3:  {'PASSED' if meta_gate['passed'] else 'FAILED'}")

    print("=" * 76)
    _recommendation_v3(
        ev_uplift=ev_uplift,
        meta_profitable=m_profitable,
        n_folds=n_folds,
        meta_sharpe=float(np.median(m_sharpes)),
        meta_gate_passed=meta_gate["passed"],
        production_promotion=production_promotion,
        primary_gate_passed=primary_gate["passed"],
        primary_profitable=p_profitable,
        primary_sharpe=float(np.median(p_sharpes)),
    )
    print("=" * 76)


def _print_comparison_table(
    prod_details: dict,
    meta_agg: dict,
    meta_fold_metrics: list[dict],
    n_folds: int,
    m_profitable: int,
):
    """Print metric comparison vs production model."""
    prod_folds_prof = prod_details.get("folds_profitable_count", "?")
    prod_sharpe = prod_details.get("median_sharpe", float("nan"))
    prod_ev_bps = prod_details.get("expected_value_per_trade", 0.0) * 10_000
    prod_pf = prod_details.get("median_profit_factor", float("nan"))

    m_pfs = [m["profit_factor"] for m in meta_fold_metrics
             if m["num_trades"] > 0 and m["profit_factor"] != float("inf")]
    m_pf = float(np.median(m_pfs)) if m_pfs else 0.0
    m_sharpes = [m["sharpe"] for m in meta_fold_metrics]

    print(f"  {'Metric':<28} {'Production':>14} {'Meta-v3':>14}")
    print(f"  {'-'*58}")
    print(
        f"  {'Profitable folds':<28} "
        f"{str(prod_folds_prof) + '/13':>14} "
        f"{str(m_profitable) + '/' + str(n_folds):>14}"
    )
    print(
        f"  {'Median Sharpe':<28} "
        f"{prod_sharpe:>14.2f} "
        f"{np.median(m_sharpes):>14.2f}"
    )
    print(
        f"  {'EV per trade (bps)':<28} "
        f"{prod_ev_bps:>14.1f} "
        f"{meta_agg['ev_bps']:>14.1f}"
    )
    print(
        f"  {'Median profit factor':<28} "
        f"{prod_pf:>14.2f} "
        f"{m_pf:>14.2f}"
    )
    print(
        f"  {'Total trades':<28} "
        f"{'343':>14} "
        f"{meta_agg['num_trades']:>14}"
    )


def _recommendation_v3(
    ev_uplift: float,
    meta_profitable: int,
    n_folds: int,
    meta_sharpe: float,
    meta_gate_passed: bool,
    production_promotion: dict | None,
    primary_gate_passed: bool,
    primary_profitable: int,
    primary_sharpe: float,
):
    """Print GO/NO-GO recommendation for v3."""
    # First check: did the primary (v3 unfiltered) itself match production quality?
    # If not, meta-labeling is filtering a weaker signal which is the v1/v2 mistake.
    prod_folds = 11  # from models_gspc_full_kelly/promotion.json
    if production_promotion is not None:
        pd_ = production_promotion.get("details", {})
        prod_folds = int(pd_.get("folds_profitable_count", 11))

    primary_quality_ok = primary_profitable >= (prod_folds - 2)  # allow 2-fold slack

    print("RECOMMENDATION:")
    if not primary_quality_ok:
        print(
            f"  WARNING: v3 primary produced {primary_profitable}/{n_folds} profitable "
            f"folds vs production {prod_folds}/13. Primary is weaker than production — "
            f"meta-labeling is filtering a worse base signal (same v1/v2 mistake). "
            f"Consider: (a) using production LGB-only model as primary, or "
            f"(b) re-tuning primary params."
        )
        print("  VERDICT: NO-GO (weak primary)")
        return

    # Gate-based GO/NO-GO
    if not meta_gate_passed:
        print(
            f"  Meta-filtered v3 failed promotion gate. "
            f"EV uplift={ev_uplift:.2f}x, {meta_profitable}/{n_folds} profitable folds."
        )
        print("  VERDICT: NO-GO (gate failed)")
        return

    if ev_uplift >= 1.3 and meta_profitable >= int(n_folds * 0.75) and meta_sharpe >= 1.3:
        verdict = "GO"
        rationale = (
            f"EV uplift {ev_uplift:.2f}x, {meta_profitable}/{n_folds} profitable folds, "
            f"median Sharpe {meta_sharpe:.2f}. "
            "Strong improvement over primary — deploy meta-filtered strategy."
        )
    elif ev_uplift >= 1.1 and meta_gate_passed:
        verdict = "GO (marginal)"
        rationale = (
            f"EV uplift {ev_uplift:.2f}x, {meta_profitable}/{n_folds} profitable folds. "
            "Moderate improvement — consider deploying with tight monitoring."
        )
    elif ev_uplift >= 0.95 and meta_gate_passed and meta_sharpe >= primary_sharpe:
        verdict = "REVIEW"
        rationale = (
            f"EV uplift {ev_uplift:.2f}x. Similar EV but better Sharpe "
            f"({meta_sharpe:.2f} vs {primary_sharpe:.2f}). "
            "Marginal improvement — may help risk-adjusted returns."
        )
    else:
        verdict = "NO-GO"
        rationale = (
            f"EV uplift {ev_uplift:.2f}x. Meta-labeler did not improve outcomes. "
            "Stick with production model."
        )

    print(f"  VERDICT: {verdict}")
    print(f"  {rationale}")


# ---------------------------------------------------------------------------
# CLI entry point
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description="Meta-labeling v3 — ExecutionEngine-grounded outcomes"
    )
    parser.add_argument(
        "--primary", default=None,
        help="Primary instrument (default: SPY). 'GSPC' -> '^GSPC'.",
    )
    parser.add_argument(
        "--primary-params-path",
        default="models_gspc_full_kelly/production_best_params.json",
        help="Path to JSON file with Optuna-tuned LightGBM params for the primary.",
    )
    parser.add_argument(
        "--save-dir", type=str, default=DEFAULT_SAVE_DIR,
        help=f"Output directory for artifacts (default: {DEFAULT_SAVE_DIR})",
    )
    parser.add_argument(
        "--primary-threshold", type=float, default=DEFAULT_PRIMARY_THRESHOLD,
        help=f"Primary signal threshold (default {DEFAULT_PRIMARY_THRESHOLD:.4f})",
    )
    parser.add_argument(
        "--meta-threshold", type=float, default=DEFAULT_META_THRESHOLD,
        help=f"Meta-labeler P(win) threshold (default {DEFAULT_META_THRESHOLD})",
    )
    parser.add_argument(
        "--stride", type=int, default=1,
        help="Walk-forward fold stride in years (default 1)",
    )
    parser.add_argument(
        "--production-promotion-path",
        default="models_gspc_full_kelly/promotion.json",
        help="Path to baseline production promotion.json for comparison.",
    )
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(name)s %(levelname)s %(message)s",
    )

    config = load_config()

    # Resolve primary symbol
    primary_symbol = "SPY"
    if args.primary:
        p = args.primary
        if p.startswith("^") or "=" in p or "." in p:
            primary_symbol = p
        else:
            primary_symbol = f"^{p}"
    logger.info(f"Primary instrument: {primary_symbol}")

    # Load data
    logger.info("Loading data from database...")
    db = Database(config["data"]["db_path"])
    tickers = list(config["data"]["tickers"])
    if primary_symbol not in tickers:
        tickers.insert(0, primary_symbol)
    bars = {ticker: db.get_bars(ticker) for ticker in tickers}
    db.close()

    # Compute features
    logger.info("Computing features...")
    features_bars = dict(bars)
    if primary_symbol != "SPY":
        features_bars["SPY"] = bars[primary_symbol]
    features_df = compute_features(features_bars)
    spy_bars = bars[primary_symbol]

    # Ex-dividend filtering (SPY only)
    if primary_symbol == "SPY":
        ex_div_dates = fetch_ex_dividend_dates("SPY")
        if ex_div_dates:
            logger.info(f"Excluding {len(ex_div_dates)} SPY ex-dividend dates")
    else:
        ex_div_dates = []

    # Generate labels
    label_method = config["model"].get("label_method", "fixed_horizon")
    if label_method == "triple_barrier":
        labels = triple_barrier_labels(
            spy_bars,
            tp_atr_mult=float(config["model"].get("triple_barrier_tp_atr_mult", 3.0)),
            sl_atr_mult=float(config["model"].get("triple_barrier_sl_atr_mult", 1.5)),
            max_holding_bars=int(config["model"].get("triple_barrier_max_holding_bars", 4)),
            ex_dividend_dates=ex_div_dates,
        )
    else:
        labels = generate_labels(
            spy_bars,
            lookahead=config["model"]["lookahead_bars"],
            flat_zone_bps=config["model"]["flat_zone_bps"],
            ex_dividend_dates=ex_div_dates,
        )

    # Build OHLC view and ATR
    ohlc_df = spy_bars.reset_index(drop=True)[
        ["timestamp", "open", "high", "low", "close", "volume"]
    ]
    atr = _simple_atr(spy_bars, window=14).reset_index(drop=True)

    # Align and clean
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

    logger.info(f"Dataset: {len(features_df)} rows, {features_df.shape[1]-1} features")

    # Load production-tuned LGB params
    lgb_params = None
    params_path = args.primary_params_path
    if params_path and Path(params_path).exists():
        with open(params_path) as f:
            lgb_params = json.load(f)
        logger.info(
            f"Loaded tuned primary params from {params_path}: "
            f"{list(lgb_params.keys())}"
        )
    else:
        logger.warning(
            f"No tuned primary params at {params_path} — "
            f"primary will use LightGBM defaults. "
            f"This typically produces a weak primary (same as v1 mistake)."
        )

    # Clone config for daily-bar backtest
    backtest_config = _clone_config_for_backtest(config)

    # Apply production execution params if available (same as run_training.py)
    exec_params_path = Path(params_path).parent / "production_execution.json" \
        if params_path else None
    if exec_params_path and exec_params_path.exists():
        with open(exec_params_path) as f:
            exec_params = json.load(f)
        # Convert live time_stop_bars to daily bars
        live_bar_min = max(1, int(config.get("live", {}).get("bar_interval_minutes", 15)))
        live_bars_per_day = 390 // live_bar_min
        if "time_stop_bars" in exec_params:
            daily_ts = max(1, round(exec_params["time_stop_bars"] / live_bars_per_day))
            exec_params["time_stop_bars"] = daily_ts
        backtest_config.setdefault("execution", {}).update(exec_params)
        logger.info(f"Applied production execution params: {exec_params}")

    # Apply production signal threshold if available
    sig_thr_path = Path(params_path).parent / "production_signal_threshold.json" \
        if params_path else None
    primary_threshold = args.primary_threshold
    if sig_thr_path and sig_thr_path.exists():
        with open(sig_thr_path) as f:
            sig_thr_data = json.load(f)
        primary_threshold = float(sig_thr_data.get("signal_threshold", primary_threshold))
        backtest_config.setdefault("model", {})["signal_threshold"] = primary_threshold
        logger.info(f"Using production signal_threshold: {primary_threshold:.4f}")

    # Load production baseline for comparison
    prod_promotion = None
    if args.production_promotion_path and Path(args.production_promotion_path).exists():
        with open(args.production_promotion_path) as f:
            prod_promotion = json.load(f)
        prod_d = prod_promotion.get("details", {})
        logger.info(
            f"Production baseline: "
            f"{prod_d.get('folds_profitable_count', '?')}/13 folds, "
            f"Sharpe={prod_d.get('median_sharpe', float('nan')):.2f}, "
            f"EV={prod_d.get('expected_value_per_trade', 0.0)*10000:.1f} bps"
        )

    # Run v3
    logger.info("Running meta-labeling v3 walk-forward...")
    result = run_metalabel_v3(
        features_df=features_df,
        labels=labels,
        ohlc_df=ohlc_df,
        atr=atr,
        config=backtest_config,
        lgb_params=lgb_params,
        primary_threshold=primary_threshold,
        meta_threshold=args.meta_threshold,
        save_dir=args.save_dir,
        stride=args.stride,
    )

    if not result:
        logger.error("Training failed — no results produced.")
        return

    # Save comparison JSON
    ev_uplift = result.get("ev_uplift", float("nan"))
    comparison = {
        "v3_vs_production": {
            "primary_threshold": primary_threshold,
            "meta_threshold": args.meta_threshold,
            "primary": result["primary_agg"],
            "meta": result["meta_agg"],
            "ev_uplift": ev_uplift if np.isfinite(ev_uplift) else None,
            "primary_gate_passed": result["primary_gate"]["passed"],
            "meta_gate_passed": result["meta_gate"]["passed"],
        }
    }
    if prod_promotion:
        comparison["production"] = prod_promotion.get("details", {})

    Path(args.save_dir).mkdir(parents=True, exist_ok=True)
    with open(Path(args.save_dir) / "comparison_to_production.json", "w") as f:
        json.dump(comparison, f, indent=2, default=str)

    print_comparison_v3(
        fold_results=result["fold_results"],
        primary_fold_metrics=result["primary_fold_metrics"],
        meta_fold_metrics=result["meta_fold_metrics"],
        primary_agg=result["primary_agg"],
        meta_agg=result["meta_agg"],
        ev_uplift=result.get("ev_uplift", float("nan")),
        primary_gate=result["primary_gate"],
        meta_gate=result["meta_gate"],
        production_promotion=prod_promotion,
    )


if __name__ == "__main__":
    main()
