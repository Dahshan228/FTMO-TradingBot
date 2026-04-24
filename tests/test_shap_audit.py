import numpy as np
import pandas as pd
import lightgbm as lgb
import pytest

from src.model.shap_audit import compute_fold_shap, stability_report


class TestComputeFoldShap:
    """Test SHAP value computation for a single fold."""

    def test_returns_mean_shap_per_feature(self):
        """Should return one signed mean SHAP value per feature."""
        X_train = pd.DataFrame(np.random.randn(200, 3), columns=["a", "b", "c"])
        y_train = np.random.choice([0, 1, 2], 200)
        train_data = lgb.Dataset(X_train, label=y_train)
        params = {"objective": "multiclass", "num_class": 3,
                  "verbosity": -1, "num_leaves": 4}
        model = lgb.train(params, train_data, num_boost_round=10)

        X_test = pd.DataFrame(np.random.randn(50, 3), columns=["a", "b", "c"])
        shap_values = compute_fold_shap(model, X_test)

        assert isinstance(shap_values, dict)
        assert set(shap_values.keys()) == {"a", "b", "c"}
        for v in shap_values.values():
            assert isinstance(v, float)


class TestStabilityReport:
    """Test cross-fold stability analysis."""

    def test_stable_features(self):
        """Features with consistent sign across folds are stable."""
        per_fold = [
            {"a": 0.5, "b": -0.3, "c": 0.1},
            {"a": 0.4, "b": -0.2, "c": 0.2},
            {"a": 0.6, "b": -0.4, "c": 0.15},
        ]
        report = stability_report(per_fold)
        assert report["a"]["stable"] is True
        assert report["b"]["stable"] is True
        assert report["a"]["sign_flips"] == 0

    def test_unstable_feature_detected(self):
        """Feature flipping sign in >1 fold is flagged unstable."""
        per_fold = [
            {"a": 0.5, "b": -0.3},
            {"a": -0.4, "b": -0.2},
            {"a": -0.6, "b": -0.4},
            {"a": 0.3, "b": -0.1},
        ]
        report = stability_report(per_fold)
        assert report["a"]["stable"] is False
        assert report["a"]["sign_flips"] >= 2

    def test_single_sign_flip_now_fails(self):
        """A feature with exactly 1 sign flip must now be marked unstable.

        Previously stable = sign_flips <= 1 let a single flip pass. The tightened
        threshold (sign_flips == 0) closes that gap so any directional inconsistency
        across folds is caught.
        """
        per_fold = [
            {"a": 0.5, "b": -0.3},
            {"a": -0.2, "b": -0.2},  # 'a' flips once here
            {"a": 0.4, "b": -0.1},   # 'a' flips back — 2 flips total, but test 1-flip case below
        ]
        # Build a clean 1-flip case: positive then negative, no further change
        one_flip = [
            {"x": 0.3},
            {"x": -0.1},  # flips sign once
            {"x": -0.4},  # stays negative — only 1 flip total
        ]
        report = stability_report(one_flip)
        assert report["x"]["sign_flips"] == 1
        # With the tightened threshold this MUST be unstable (was passing before)
        assert report["x"]["stable"] is False

    def test_report_has_mean_importance(self):
        """Report should include mean absolute SHAP importance."""
        per_fold = [
            {"a": 0.5, "b": -0.3},
            {"a": 0.4, "b": -0.2},
        ]
        report = stability_report(per_fold)
        assert report["a"]["mean_importance"] == pytest.approx(0.45, abs=0.01)
        assert report["b"]["mean_importance"] == pytest.approx(0.25, abs=0.01)

    def test_all_stable_flag(self):
        """Report should include an all_stable boolean."""
        per_fold = [
            {"a": 0.5, "b": -0.3},
            {"a": 0.4, "b": -0.2},
        ]
        report = stability_report(per_fold)
        assert report["_all_stable"] is True
