from __future__ import annotations

import numpy as np
import pandas as pd
import lightgbm as lgb

_model_cache: dict[str, lgb.Booster] = {}


def _get_model(model_path: str) -> lgb.Booster:
    if model_path not in _model_cache:
        _model_cache[model_path] = lgb.Booster(model_file=model_path)
    return _model_cache[model_path]


def invalidate_model_cache(model_path: str | None = None) -> None:
    """Clear cached model(s). Called after model reload."""
    if model_path is None:
        _model_cache.clear()
    else:
        _model_cache.pop(model_path, None)


def signal_score_from_proba(proba: np.ndarray) -> float:
    """Convert 3-class probabilities to signal score.

    Args:
        proba: Array of [P(DOWN), P(FLAT), P(UP)] — class order 0,1,2.

    Returns:
        Signal score in [-1, +1]: P(UP) - P(DOWN).
    """
    return float(proba[2] - proba[0])


def predict_signal(model_path: str, features: pd.Series) -> float:
    """Predict signal score for a single row of features.

    Args:
        model_path: Path to saved LightGBM model file.
        features: Series with 12 feature values.

    Returns:
        Signal score in [-1, +1].
    """
    model = _get_model(model_path)
    X = features.values.reshape(1, -1)
    proba = model.predict(X)[0]
    return signal_score_from_proba(proba)


def predict_batch(model_path: str, features_df: pd.DataFrame) -> list[float]:
    """Predict signal scores for multiple rows.

    Args:
        model_path: Path to saved LightGBM model file.
        features_df: DataFrame with 12 feature columns.

    Returns:
        List of signal scores in [-1, +1].
    """
    model = _get_model(model_path)
    proba_matrix = model.predict(features_df.values)
    return [signal_score_from_proba(row) for row in proba_matrix]
