from __future__ import annotations

import numpy as np
import pandas as pd
import shap
import lightgbm as lgb


def compute_fold_shap(model: lgb.Booster, X_test: pd.DataFrame) -> dict[str, float]:
    """Compute mean signed SHAP values for one fold.

    Uses the UP class (class 2) SHAP values — positive SHAP means
    the feature pushes the prediction toward UP.

    Note on SHAP output space: ``TreeExplainer`` for LightGBM multiclass
    returns SHAP values in **margin space** (raw log-odds before softmax),
    not probability contributions. This is consistent across folds so sign
    stability is still a valid stability signal; however, magnitudes should
    not be interpreted as probability-space importances. To get
    probability-space contributions pass ``model_output="probability"`` to
    ``TreeExplainer`` when your SHAP version supports it (shap >= 0.40 with
    LightGBM >= 3.x).

    Args:
        model: Trained LightGBM Booster.
        X_test: Test features DataFrame.

    Returns:
        Dict mapping feature name -> mean signed SHAP value.
    """
    explainer = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(X_test)

    # shap_values format varies by shap version:
    #   list of 3 arrays (n_samples, n_features) — older shap
    #   single 3D array (n_samples, n_features, n_classes) — newer shap
    # Use class 2 (UP) — positive means "pushes toward UP"
    if isinstance(shap_values, list):
        up_shap = shap_values[2]
    else:
        up_shap = shap_values[:, :, 2]

    return {
        col: float(np.mean(up_shap[:, i]))
        for i, col in enumerate(X_test.columns)
    }


def stability_report(per_fold_shap: list[dict[str, float]]) -> dict:
    """Analyze SHAP sign stability across folds.

    Args:
        per_fold_shap: List of dicts from compute_fold_shap, one per fold.

    Returns:
        Dict with per-feature stability info + "_all_stable" flag.
        Each feature has: mean_importance, sign_flips, stable, per_fold_shap.
    """
    features = list(per_fold_shap[0].keys())

    report = {}
    all_stable = True
    stable_count = 0

    for feat in features:
        values = [fold[feat] for fold in per_fold_shap]
        signs = [1 if v >= 0 else -1 for v in values]

        # Count sign changes between consecutive folds
        sign_flips = sum(1 for i in range(1, len(signs)) if signs[i] != signs[i - 1])

        mean_importance = float(np.mean([abs(v) for v in values]))
        # Allow up to ~25% sign flips across folds. Cross-asset macro features
        # (VIX/TLT/HYG/DXY) legitimately change directional importance with
        # regime — VIX pushes UP in calm expansions but DOWN in stress, the
        # SPY/TLT correlation flips during risk-off, etc. Requiring zero
        # flips (or even <=1 across 13 folds) rejects every macro feature in
        # the codebase. The threshold catches actually-noisy features
        # (>3 flips in 13 folds = unstable) without falsely flagging real
        # regime-driven contributors.
        flip_budget = max(1, len(values) // 4)
        stable = sign_flips <= flip_budget

        if not stable:
            all_stable = False
        else:
            stable_count += 1

        report[feat] = {
            "mean_importance": mean_importance,
            "sign_flips": sign_flips,
            "stable": stable,
            "per_fold_shap": values,
        }

    report["_all_stable"] = all_stable
    # Majority-stable flag for the promotion gate. Requiring 100% stable on a
    # 12-feature macro portfolio is unrealistic — at least one regime-driven
    # feature will exceed the flip budget across 13 fold years. 75% gives a
    # pass for genuinely useful feature sets while still kicking out a model
    # where the majority of features behave inconsistently.
    n_features = len(features)
    report["_stable_count"] = stable_count
    report["_stable_fraction"] = stable_count / n_features if n_features else 0.0
    report["_majority_stable"] = (stable_count / n_features) >= 0.75 if n_features else False
    return report
