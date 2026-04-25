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

    def test_regime_aware_flip_tolerance(self):
        """Stability allows ~40% sign flips so regime-driven features pass.

        Cross-asset macro features (VIX, TLT correlation, DXY momentum,
        SKEW/VVIX) can legitimately flip directional importance across
        multi-year regime shifts. A zero-flip rule rejected every macro
        feature in walk-forward training; the relaxed rule allows up to
        max(1, int(n_folds * 0.4)) flips.
        """
        # 3-fold case: budget = max(1, int(3*0.4)=1) = 1, so 1 flip is acceptable.
        one_flip_3 = [
            {"x": 0.3},
            {"x": -0.1},
            {"x": -0.4},
        ]
        report = stability_report(one_flip_3)
        assert report["x"]["sign_flips"] == 1
        assert report["x"]["stable"] is True

        # 13-fold case: budget = max(1, int(13*0.4)=5) = 5 flips. A regime feature
        # with up to 5 flips passes; 6+ flips fails.
        # 5 flips: + + + - - + + - + + - - -  (sign change at idx 3, 5, 7, 8, 10)
        five_flips = [{"x": v} for v in
                      [0.5, 0.4, 0.3, -0.2, -0.3, 0.2, 0.4, -0.1, 0.3, 0.5, -0.1, -0.2, -0.3]]
        report = stability_report(five_flips)
        assert report["x"]["sign_flips"] == 5
        assert report["x"]["stable"] is True

        # 6+ flips (exceeds budget of 5): nearly-alternating, near random
        six_flips = [{"x": v} for v in
                     [0.5, -0.2, 0.4, -0.3, 0.5, -0.1, 0.3, -0.4, 0.2, 0.1, 0.3, 0.4, 0.5]]
        report = stability_report(six_flips)
        assert report["x"]["sign_flips"] >= 6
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
