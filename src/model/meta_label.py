"""Meta-labeling secondary classifier (Lopez de Prado, AFML 2018).

The meta-labeler is a BINARY classifier that asks:
    "Given that the primary model fired a signal, will this trade be profitable?"

Usage workflow:
1. Train primary ensemble (LightGBM + XGBoost + CatBoost) on TRAIN.
2. Collect primary signals on TRAIN via get_primary_signals().
3. Simulate primary trades on TRAIN, collect binary outcomes (1=win, 0=loss).
4. Build meta-labeler features (primary features + signal-level stats).
5. Train meta-labeler via train_meta_labeler().
6. On TEST: take a position only when primary fires AND meta-labeler P(win) > threshold.

Operators: if xgboost or catboost are missing, install via:
    pip install xgboost catboost
"""
from __future__ import annotations

import logging
import warnings
from typing import Any

import lightgbm as lgb
import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Ensemble helpers
# ---------------------------------------------------------------------------

_XGBOOST_AVAILABLE = False
_CATBOOST_AVAILABLE = False

try:
    import xgboost as xgb  # noqa: F401
    _XGBOOST_AVAILABLE = True
except ImportError:
    logger.warning(
        "xgboost not installed — ensemble will use LightGBM only. "
        "Install with: pip install xgboost"
    )

try:
    import catboost as cb  # noqa: F401
    _CATBOOST_AVAILABLE = True
except ImportError:
    logger.warning(
        "catboost not installed — ensemble will use LightGBM only. "
        "Install with: pip install catboost"
    )


def _train_lgb_primary(
    X_train: np.ndarray,
    y_train: np.ndarray,
    feature_names: list[str],
    params: dict | None = None,
) -> tuple[Any, np.ndarray]:
    """Train a LightGBM 3-class classifier and return (model, val_proba).

    Returns predictions on the training set (in-sample) for signal extraction.
    The meta-labeler is built from OOS signals, so the caller is responsible
    for generating OOS predictions fold-by-fold before calling this on FULL
    train data.
    """
    default_params = {
        "objective": "multiclass",
        "num_class": 3,
        "metric": "multi_logloss",
        "verbosity": -1,
        "seed": 42,
        "n_jobs": -1,
        "num_leaves": 31,
        "learning_rate": 0.05,
        "min_child_samples": 50,
        "n_estimators": 500,
        "reg_alpha": 0.1,
        "reg_lambda": 0.1,
        "subsample": 0.8,
        "colsample_bytree": 0.8,
        "class_weight": "balanced",
    }
    p = {**default_params, **(params or {})}
    n_estimators = p.pop("n_estimators", 500)
    dtrain = lgb.Dataset(X_train, label=y_train, feature_name=feature_names)
    model = lgb.train(p, dtrain, num_boost_round=n_estimators)
    proba = model.predict(X_train)
    return model, proba


def _train_xgb_primary(
    X_train: np.ndarray,
    y_train: np.ndarray,
    feature_names: list[str],
    params: dict | None = None,
) -> tuple[Any, np.ndarray] | None:
    """Train XGBoost 3-class classifier. Returns None if xgboost unavailable."""
    if not _XGBOOST_AVAILABLE:
        return None
    import xgboost as xgb

    default_params = {
        "objective": "multi:softprob",
        "num_class": 3,
        "eval_metric": "mlogloss",
        "verbosity": 0,
        "seed": 42,
        "nthread": -1,
        "max_depth": 5,
        "learning_rate": 0.05,
        "n_estimators": 300,
        "subsample": 0.8,
        "colsample_bytree": 0.8,
        "reg_alpha": 0.1,
        "reg_lambda": 0.1,
    }
    p = {**default_params, **(params or {})}
    n_estimators = int(p.pop("n_estimators", 300))
    dtrain = xgb.DMatrix(X_train, label=y_train, feature_names=feature_names)
    # Silence xgboost deprecation warnings about n_jobs → nthread
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = xgb.train(p, dtrain, num_boost_round=n_estimators,
                          verbose_eval=False)
    dtest = xgb.DMatrix(X_train, feature_names=feature_names)
    proba = model.predict(dtest).reshape(-1, 3)
    return model, proba


def _train_catboost_primary(
    X_train: np.ndarray,
    y_train: np.ndarray,
    feature_names: list[str],
    params: dict | None = None,
) -> tuple[Any, np.ndarray] | None:
    """Train CatBoost 3-class classifier. Returns None if catboost unavailable."""
    if not _CATBOOST_AVAILABLE:
        return None
    import catboost as cb

    default_params = {
        "iterations": 300,
        "learning_rate": 0.05,
        "depth": 5,
        "loss_function": "MultiClass",
        "eval_metric": "MultiClass",
        "random_seed": 42,
        "thread_count": -1,
        "verbose": False,
        "auto_class_weights": "Balanced",
    }
    p = {**default_params, **(params or {})}
    model = cb.CatBoostClassifier(**p)
    model.fit(X_train, y_train, verbose=False)
    proba = model.predict_proba(X_train)
    return model, proba


def train_primary_ensemble(
    X_train: np.ndarray,
    y_train: np.ndarray,
    feature_names: list[str],
    params: dict | None = None,
) -> dict:
    """Train LightGBM + XGBoost + CatBoost on identical features.

    Combines predictions via soft voting (average 3-class probabilities).
    Gracefully skips missing libraries — logs WARNING but does not crash.

    Args:
        X_train: Feature matrix (n_samples, n_features).
        y_train: Class labels 0/1/2 (DOWN/FLAT/UP).
        feature_names: Column names matching X_train columns.
        params: Optional override dict for LightGBM. XGBoost/CatBoost use
            their own defaults; pass xgb_params / cb_params as sub-keys to
            override those.

    Returns:
        Dict with:
            models: dict of model_name -> fitted model (only successful ones)
            ensemble_proba: (n_samples, 3) averaged probability matrix
            individual_proba: dict of model_name -> (n_samples, 3) proba
    """
    lgb_params = {k: v for k, v in (params or {}).items()
                  if k not in ("xgb_params", "cb_params")}
    xgb_params = (params or {}).get("xgb_params", {})
    cb_params = (params or {}).get("cb_params", {})

    models: dict[str, Any] = {}
    probas: list[np.ndarray] = []
    individual_proba: dict[str, np.ndarray] = {}

    # LightGBM — always available
    lgb_result = _train_lgb_primary(X_train, y_train, feature_names, lgb_params)
    models["lgb"] = lgb_result[0]
    probas.append(lgb_result[1])
    individual_proba["lgb"] = lgb_result[1]
    logger.info("Primary ensemble: LightGBM trained")

    # XGBoost — optional
    xgb_result = _train_xgb_primary(X_train, y_train, feature_names, xgb_params)
    if xgb_result is not None:
        models["xgb"] = xgb_result[0]
        probas.append(xgb_result[1])
        individual_proba["xgb"] = xgb_result[1]
        logger.info("Primary ensemble: XGBoost trained")

    # CatBoost — optional
    cb_result = _train_catboost_primary(X_train, y_train, feature_names, cb_params)
    if cb_result is not None:
        models["cb"] = cb_result[0]
        probas.append(cb_result[1])
        individual_proba["cb"] = cb_result[1]
        logger.info("Primary ensemble: CatBoost trained")

    # Soft vote: average across available models
    ensemble_proba = np.mean(np.stack(probas, axis=0), axis=0)
    logger.info(
        f"Primary ensemble: {len(probas)} model(s) averaged "
        f"({list(models.keys())})"
    )

    return {
        "models": models,
        "ensemble_proba": ensemble_proba,
        "individual_proba": individual_proba,
    }


def predict_ensemble(
    ensemble_models: dict[str, Any],
    X: np.ndarray,
    feature_names: list[str],
) -> np.ndarray:
    """Run all trained ensemble models on X and return averaged probabilities.

    Args:
        ensemble_models: Dict of model_name -> fitted model from
            train_primary_ensemble()["models"].
        X: Feature matrix (n_samples, n_features).
        feature_names: Feature names matching X columns.

    Returns:
        (n_samples, 3) averaged probability matrix.
    """
    probas: list[np.ndarray] = []

    if "lgb" in ensemble_models:
        proba = ensemble_models["lgb"].predict(X)
        probas.append(proba)

    if "xgb" in ensemble_models and _XGBOOST_AVAILABLE:
        import xgboost as xgb
        dtest = xgb.DMatrix(X, feature_names=feature_names)
        proba = ensemble_models["xgb"].predict(dtest).reshape(-1, 3)
        probas.append(proba)

    if "cb" in ensemble_models and _CATBOOST_AVAILABLE:
        proba = ensemble_models["cb"].predict_proba(X)
        probas.append(proba)

    if not probas:
        raise RuntimeError("predict_ensemble: no models available to predict")

    return np.mean(np.stack(probas, axis=0), axis=0)


def proba_to_signal(proba: np.ndarray) -> np.ndarray:
    """Convert (n, 3) probability matrix to signal scores in [-1, +1].

    Signal = P(UP) - P(DOWN).  Positive = bullish, negative = bearish.
    """
    return proba[:, 2] - proba[:, 0]


# ---------------------------------------------------------------------------
# Meta-feature builder
# ---------------------------------------------------------------------------

def build_meta_features(
    primary_features: pd.DataFrame,
    primary_signals: pd.Series,
    window_signal_vol: int = 20,
    window_pnl_streak: int = 5,
    realized_outcomes: pd.Series | None = None,
) -> pd.DataFrame:
    """Augment primary features with signal-level meta-features.

    The meta-labeler needs to know not just the macro state but also:
    - HOW STRONG the primary signal was (magnitude)
    - WHETHER the signal regime has been recently stable (rolling signal vol)
    - RECENT model quality (pnl streak over last N trades)

    Args:
        primary_features: DataFrame with primary feature columns (timestamp
            column optional — stripped before return).
        primary_signals: Series of signal scores aligned with primary_features.
        window_signal_vol: Rolling window for signal volatility (default 20).
        window_pnl_streak: Number of recent trade outcomes to sum for streak
            (default 5). Only computed when realized_outcomes is provided.
        realized_outcomes: Binary series (1=win, 0=loss) aligned with
            primary_signals. When None, recent_pnl_streak is set to 0.

    Returns:
        DataFrame of meta-features including all primary features plus:
            primary_signal_magnitude, primary_signal_direction,
            recent_signal_volatility, recent_pnl_streak.
        Does NOT include the timestamp column.
    """
    feat_cols = [c for c in primary_features.columns if c != "timestamp"]
    meta = primary_features[feat_cols].copy()

    signals = primary_signals.reset_index(drop=True)

    meta["primary_signal_magnitude"] = signals.abs()
    meta["primary_signal_direction"] = np.sign(signals).astype(float)

    # Rolling std of |signal| over last window_signal_vol bars
    meta["recent_signal_volatility"] = (
        signals.abs()
        .rolling(window=window_signal_vol, min_periods=1)
        .std()
        .fillna(0.0)
    )

    # Sum of recent N binary outcomes (rolling win count)
    if realized_outcomes is not None:
        outcomes = realized_outcomes.reset_index(drop=True)
        meta["recent_pnl_streak"] = (
            outcomes.rolling(window=window_pnl_streak, min_periods=1)
            .sum()
            .fillna(0.0)
        )
    else:
        meta["recent_pnl_streak"] = 0.0

    return meta


# ---------------------------------------------------------------------------
# Meta-labeler trainer
# ---------------------------------------------------------------------------

DEFAULT_META_PARAMS = {
    "objective": "binary",
    "metric": "binary_logloss",
    "verbosity": -1,
    "seed": 42,
    "n_jobs": -1,
    "num_leaves": 15,
    "learning_rate": 0.05,
    "min_child_samples": 20,
    "n_estimators": 300,
    "reg_alpha": 0.1,
    "reg_lambda": 0.1,
    "subsample": 0.8,
    "colsample_bytree": 0.8,
    "scale_pos_weight": 1.0,
}


def train_meta_labeler(
    primary_signals: pd.Series,
    primary_threshold: float,
    realized_outcomes: pd.Series,
    features: pd.DataFrame,
    params: dict | None = None,
    window_signal_vol: int = 20,
    window_pnl_streak: int = 5,
) -> tuple[lgb.Booster, dict]:
    """Train a binary classifier on outcomes of primary-triggered trades.

    Only rows where |primary_signal| > primary_threshold are used for training
    (meta-labeling is defined only on the subset the primary model fires on).

    Args:
        primary_signals: Primary model's signal score for each bar.
        primary_threshold: Signal magnitude threshold for primary trades.
        realized_outcomes: Binary outcomes for each bar where primary fired
            (1 = profitable after costs, 0 = loss). Bars below threshold
            should have NaN so they are excluded from training.
        features: Primary features (same bars as primary_signals), optionally
            with 'timestamp' column.
        params: LightGBM parameters (overrides DEFAULT_META_PARAMS).
        window_signal_vol: Rolling window for signal volatility meta-feature.
        window_pnl_streak: Rolling window for recent PnL streak meta-feature.

    Returns:
        (booster, training_metrics) where training_metrics includes:
            n_training_samples: how many primary-signal bars were used
            n_positive: how many profitable outcomes
            win_rate_train: fraction of positive outcomes in training set
            n_features: number of meta-features
    """
    # Build meta-features on ALL bars first (rolling stats need full context)
    # then filter to primary-triggered bars
    meta_features = build_meta_features(
        primary_features=features,
        primary_signals=primary_signals,
        window_signal_vol=window_signal_vol,
        window_pnl_streak=window_pnl_streak,
        realized_outcomes=realized_outcomes,
    )

    # Filter to bars where primary signal fired
    signal_arr = primary_signals.reset_index(drop=True)
    mask = signal_arr.abs() > primary_threshold
    outcomes_aligned = realized_outcomes.reset_index(drop=True)

    # Also drop NaN outcomes (bars where no trade was simulated)
    valid_mask = mask & outcomes_aligned.notna()

    X = meta_features.loc[valid_mask].reset_index(drop=True)
    y = outcomes_aligned.loc[valid_mask].reset_index(drop=True).values.astype(int)

    n_samples = len(X)
    if n_samples < 10:
        logger.warning(
            f"train_meta_labeler: only {n_samples} training samples "
            f"(threshold={primary_threshold:.3f}). "
            "Meta-labeler may not generalize. Consider lowering primary_threshold."
        )

    n_positive = int(y.sum())
    win_rate_train = float(n_positive / n_samples) if n_samples > 0 else 0.0

    p = {**DEFAULT_META_PARAMS, **(params or {})}
    # Adjust scale_pos_weight for class imbalance
    if n_samples > 0 and n_positive > 0 and n_positive < n_samples:
        n_negative = n_samples - n_positive
        p["scale_pos_weight"] = n_negative / n_positive
    n_estimators = p.pop("n_estimators", 300)

    feature_names = list(X.columns)
    dtrain = lgb.Dataset(X.values, label=y, feature_name=feature_names)
    booster = lgb.train(p, dtrain, num_boost_round=n_estimators)

    metrics = {
        "n_training_samples": n_samples,
        "n_positive": n_positive,
        "win_rate_train": win_rate_train,
        "n_features": len(feature_names),
        "feature_names": feature_names,
    }

    logger.info(
        f"Meta-labeler trained: {n_samples} samples, "
        f"{n_positive} wins ({win_rate_train:.1%}), "
        f"{len(feature_names)} features"
    )
    return booster, metrics


# ---------------------------------------------------------------------------
# Outcome collector — simulates primary trades on training data
# ---------------------------------------------------------------------------

def collect_trade_outcomes(
    prices: pd.Series,
    signals: pd.Series,
    primary_threshold: float,
    cost_bps: float = 4.0,
    max_holding_bars: int = 5,
) -> pd.Series:
    """Simulate primary-triggered trades and label each entry bar as win/loss.

    Returns a Series of float aligned with prices/signals:
        1.0  — trade was profitable after costs
        0.0  — trade was unprofitable or break-even
        NaN  — no primary signal on this bar (not used for meta-training)

    This simple backtester mirrors the logic in src/model/backtest.py but
    records outcomes on the ENTRY bar so the meta-labeler features for that
    bar can be labeled.

    Args:
        prices: Close prices (same length as signals).
        signals: Primary model signal scores.
        primary_threshold: |signal| > this triggers an entry.
        cost_bps: Round-trip transaction cost in basis points.
        max_holding_bars: Max bars before forced exit (time stop).
    """
    n = len(prices)
    price_arr = prices.reset_index(drop=True).values
    sig_arr = signals.reset_index(drop=True).values
    cost = cost_bps / 10_000.0

    outcomes = np.full(n, np.nan)
    i = 0
    while i < n:
        sig = sig_arr[i]
        if abs(sig) <= primary_threshold:
            i += 1
            continue

        side = "LONG" if sig > 0 else "SHORT"
        entry_price = price_arr[i]
        entry_bar = i

        # Scan for exit: time stop or signal reversal
        j = i + 1
        while j < n:
            bars_held = j - entry_bar
            if bars_held >= max_holding_bars:
                break
            sig_j = sig_arr[j]
            if side == "LONG" and sig_j < -primary_threshold:
                break
            if side == "SHORT" and sig_j > primary_threshold:
                break
            j += 1

        exit_bar = min(j, n - 1)
        exit_price = price_arr[exit_bar]

        if side == "LONG":
            raw_pnl = (exit_price - entry_price) / entry_price
        else:
            raw_pnl = (entry_price - exit_price) / entry_price

        net_pnl = raw_pnl - cost
        outcomes[entry_bar] = 1.0 if net_pnl > 0 else 0.0
        i = exit_bar + 1

    return pd.Series(outcomes, index=range(n))


# ---------------------------------------------------------------------------
# Meta-filtered signal application
# ---------------------------------------------------------------------------

def apply_meta_filter(
    primary_signals: pd.Series,
    primary_threshold: float,
    meta_booster: lgb.Booster,
    meta_features: pd.DataFrame,
    meta_threshold: float = 0.55,
) -> pd.Series:
    """Zero-out primary signals where meta-labeler confidence is below threshold.

    Args:
        primary_signals: Raw primary signal scores [-1, +1].
        primary_threshold: Minimum |signal| to be considered by primary.
        meta_booster: Trained meta-labeler booster (binary classifier).
        meta_features: Meta-feature DataFrame aligned with primary_signals.
            Must NOT include timestamp. Must include the meta columns.
        meta_threshold: Minimum P(win) to pass through the meta-filter.

    Returns:
        Filtered signal series: primary signals where meta confirms, 0.0 elsewhere.
    """
    signals = primary_signals.reset_index(drop=True)
    n = len(signals)
    filtered = np.zeros(n, dtype=float)

    # Identify bars where primary fires
    triggered = signals.abs() > primary_threshold
    if not triggered.any():
        return pd.Series(filtered)

    X_meta = meta_features.reset_index(drop=True)
    triggered_idx = triggered[triggered].index.tolist()

    # Batch prediction for triggered bars only
    X_sub = X_meta.loc[triggered_idx]
    meta_feature_names = meta_booster.feature_name()

    # Align columns to model's expected feature order
    missing = [f for f in meta_feature_names if f not in X_sub.columns]
    if missing:
        logger.warning(
            f"apply_meta_filter: meta features missing from input: {missing}. "
            "These will be set to 0."
        )
        for col in missing:
            X_sub = X_sub.copy()
            X_sub[col] = 0.0
    X_aligned = X_sub[meta_feature_names].values

    p_win = meta_booster.predict(X_aligned)

    for loc_idx, (bar_idx, p) in enumerate(zip(triggered_idx, p_win)):
        if p >= meta_threshold:
            filtered[bar_idx] = float(signals.iloc[bar_idx])

    return pd.Series(filtered)
