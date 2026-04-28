from __future__ import annotations

import os

import numpy as np
import pandas as pd
import lightgbm as lgb

# Cache key includes the file's mtime so atomic-promote (which replaces the
# file in place) is automatically picked up by callers that don't know to
# call invalidate_model_cache(). The live loop's reload_model command DOES
# call invalidate, but ad-hoc scripts (compute_baseline subprocess, repl
# imports, dashboard divergence panel) historically reused stale models.
_model_cache: dict[tuple[str, float], lgb.Booster] = {}


def _get_model(model_path: str) -> lgb.Booster:
    try:
        mtime = os.path.getmtime(model_path)
    except OSError:
        mtime = 0.0
    key = (model_path, mtime)
    if key not in _model_cache:
        _model_cache[key] = lgb.Booster(model_file=model_path)
    return _model_cache[key]


def invalidate_model_cache(model_path: str | None = None) -> None:
    """Clear cached model(s). Called after model reload."""
    if model_path is None:
        _model_cache.clear()
    else:
        # Drop every cache key matching this path regardless of mtime so a
        # subsequent _get_model rereads the file.
        for key in list(_model_cache.keys()):
            if key[0] == model_path:
                _model_cache.pop(key, None)


def signal_score_from_proba(proba: np.ndarray) -> float:
    """Convert 3-class probabilities to signal score.

    Args:
        proba: Array of [P(DOWN), P(FLAT), P(UP)] — class order 0,1,2.

    Returns:
        Signal score in [-1, +1]: P(UP) - P(DOWN).
    """
    return float(proba[2] - proba[0])


def _is_default_feature_names(names: list[str]) -> bool:
    """LightGBM assigns Column_0/Column_1/... when trained on a numpy array.

    Named DataFrame training produces real feature names; default names mean
    the model has no schema to validate against and we fall back to positional.
    """
    return bool(names) and all(n == f"Column_{i}" for i, n in enumerate(names))


def _warn_on_extra_features(model_names: list[str], input_names: list[str]) -> None:
    """Log a warning when the input has features the model wasn't trained on.

    reindex() silently drops extras, so a feature engine update without a
    matching retrain previously went unnoticed — the new column was computed
    but never reached the model. Surface it loudly.
    """
    extras = sorted(set(input_names) - set(model_names))
    if extras:
        import logging
        logging.getLogger(__name__).warning(
            "Feature schema: %d extra feature(s) NOT in model schema were "
            "dropped (model trained without them): %s. "
            "If you added a feature, retrain.",
            len(extras), extras[:10] + (["..."] if len(extras) > 10 else []),
        )


def _align_features_series(model: lgb.Booster, features: pd.Series) -> np.ndarray:
    """Reorder a single-row feature Series to match the model's training schema."""
    names = model.feature_name()
    if _is_default_feature_names(names):
        return features.values.reshape(1, -1)
    missing = [n for n in names if n not in features.index]
    if missing:
        raise ValueError(
            f"Feature schema mismatch: model expects {names}, missing from input: {missing}"
        )
    _warn_on_extra_features(names, list(features.index))
    return features.reindex(names).values.reshape(1, -1)


def _align_features_df(model: lgb.Booster, features_df: pd.DataFrame) -> np.ndarray:
    """Reorder a feature DataFrame to match the model's training schema."""
    names = model.feature_name()
    if _is_default_feature_names(names):
        return features_df.values
    missing = [n for n in names if n not in features_df.columns]
    if missing:
        raise ValueError(
            f"Feature schema mismatch: model expects {names}, missing from input: {missing}"
        )
    _warn_on_extra_features(names, list(features_df.columns))
    return features_df[names].values


def predict_signal(model_path: str, features: pd.Series) -> float:
    """Predict signal score for a single row of features.

    The input Series is reindexed against the model's ``feature_name()`` so a
    silent column reorder or missing feature becomes a loud ``ValueError``
    instead of a corrupted prediction.

    Args:
        model_path: Path to saved LightGBM model file.
        features: Series whose index carries the feature names.

    Returns:
        Signal score in [-1, +1].
    """
    model = _get_model(model_path)
    X = _align_features_series(model, features)
    proba = model.predict(X)[0]
    return signal_score_from_proba(proba)


def predict_batch(model_path: str, features_df: pd.DataFrame) -> list[float]:
    """Predict signal scores for multiple rows.

    Columns are reindexed against the model's ``feature_name()`` for the same
    reason as ``predict_signal`` — drift between config and model is caught
    before it can produce wrong signals.

    Args:
        model_path: Path to saved LightGBM model file.
        features_df: DataFrame whose columns carry the feature names.

    Returns:
        List of signal scores in [-1, +1].
    """
    model = _get_model(model_path)
    X = _align_features_df(model, features_df)
    proba_matrix = model.predict(X)
    return [signal_score_from_proba(row) for row in proba_matrix]
