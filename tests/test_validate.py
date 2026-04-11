import pytest

from src.model.validate import run_promotion_gate


class TestPromotionGate:
    """Test all 6 promotion criteria."""

    def _passing_metrics(self):
        """Fold metrics that should pass the gate."""
        return [
            {"net_return": 0.05, "sharpe": 0.6, "max_drawdown": 0.08,
             "win_rate": 0.55, "payoff_ratio": 2.0, "profit_factor": 1.5,
             "num_trades": 20, "test_year": 2013 + i * 2}
            for i in range(7)
        ]

    def _passing_shap(self):
        """SHAP report that should pass."""
        return {
            "f0": {"stable": True, "sign_flips": 0},
            "f1": {"stable": True, "sign_flips": 1},
            "_all_stable": True,
        }

    def test_all_pass(self):
        """All criteria met should pass."""
        result = run_promotion_gate(self._passing_metrics(), self._passing_shap())
        assert result["passed"] is True
        assert all(v for k, v in result["criteria"].items())

    def test_fail_insufficient_profitable_folds(self):
        """Fewer than 5 profitable folds should fail."""
        metrics = self._passing_metrics()
        for i in range(3):
            metrics[i]["net_return"] = -0.01
        result = run_promotion_gate(metrics, self._passing_shap())
        assert result["passed"] is False
        assert result["criteria"]["folds_profitable"] is False

    def test_fail_low_sharpe(self):
        """Median Sharpe below 0.4 should fail."""
        metrics = self._passing_metrics()
        for m in metrics:
            m["sharpe"] = 0.2
        result = run_promotion_gate(metrics, self._passing_shap())
        assert result["passed"] is False
        assert result["criteria"]["sharpe_adequate"] is False

    def test_fail_high_drawdown(self):
        """Max drawdown above 15% should fail."""
        metrics = self._passing_metrics()
        metrics[3]["max_drawdown"] = 0.20
        result = run_promotion_gate(metrics, self._passing_shap())
        assert result["passed"] is False
        assert result["criteria"]["drawdown_acceptable"] is False

    def test_fail_negative_edge(self):
        """Win rate x payoff ratio <= 1.0 should fail."""
        metrics = self._passing_metrics()
        for m in metrics:
            m["win_rate"] = 0.4
            m["payoff_ratio"] = 1.0  # 0.4 * 1.0 = 0.4 < 1.0
        result = run_promotion_gate(metrics, self._passing_shap())
        assert result["passed"] is False
        assert result["criteria"]["positive_edge"] is False

    def test_fail_low_profit_factor(self):
        """Profit factor below 1.2 should fail."""
        metrics = self._passing_metrics()
        for m in metrics:
            m["profit_factor"] = 1.1
        result = run_promotion_gate(metrics, self._passing_shap())
        assert result["passed"] is False
        assert result["criteria"]["profit_factor_adequate"] is False

    def test_fail_unstable_shap(self):
        """Unstable SHAP features should fail."""
        shap = self._passing_shap()
        shap["_all_stable"] = False
        shap["f0"]["stable"] = False
        shap["f0"]["sign_flips"] = 3
        result = run_promotion_gate(self._passing_metrics(), shap)
        assert result["passed"] is False
        assert result["criteria"]["shap_stable"] is False

    def test_result_includes_details(self):
        """Result should include metric details for diagnostics."""
        result = run_promotion_gate(self._passing_metrics(), self._passing_shap())
        assert "details" in result
        assert "median_sharpe" in result["details"]
        assert "folds_profitable_count" in result["details"]
