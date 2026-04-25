import pytest

from src.model.validate import run_promotion_gate


class TestPromotionGate:
    """Test all 6 promotion criteria."""

    def _passing_metrics(self):
        """Fold metrics that should pass the gate.

        avg_win/avg_loss are required since the gate now computes per-trade
        expected value directly. Values chosen so EV =
        0.55 * 0.024 - 0.45 * 0.010 = 0.0132 - 0.0045 = 0.0087 per trade,
        well above the 0.005 minimum.
        """
        return [
            {"net_return": 0.05, "sharpe": 0.6, "max_drawdown": 0.08,
             "win_rate": 0.55, "payoff_ratio": 2.4, "profit_factor": 1.5,
             "avg_win": 0.024, "avg_loss": 0.010,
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
        """Per-trade expected value below MIN_EXPECTED_VALUE_PER_TRADE (50bps) fails.

        EV = WR * avg_win - (1-WR) * avg_loss. With WR=0.55, avg_win=0.010,
        avg_loss=0.010: EV = 0.0055 - 0.0045 = 0.0010 = 10bps, well under
        the 50bps minimum.
        """
        metrics = self._passing_metrics()
        for m in metrics:
            m["win_rate"] = 0.55
            m["avg_win"] = 0.010
            m["avg_loss"] = 0.010
            m["payoff_ratio"] = 1.0  # diagnostic only now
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

    def test_profitable_folds_threshold_is_ratio_not_absolute(self):
        """If fold count grows beyond 7, the gate must scale by ratio.
        5/7 ≈ 71% pass-rate. With 9 folds, only 5 profitable (55%) must FAIL."""
        metrics = []
        for i in range(9):
            m = {"net_return": 0.05, "sharpe": 0.6, "max_drawdown": 0.08,
                 "win_rate": 0.55, "payoff_ratio": 2.4, "profit_factor": 1.5,
                 "avg_win": 0.024, "avg_loss": 0.010,
                 "num_trades": 20, "test_year": 2013 + i * 2}
            if i < 4:  # 4 unprofitable, 5 profitable → 5/9 = 55%
                m["net_return"] = -0.01
            metrics.append(m)
        result = run_promotion_gate(metrics, self._passing_shap())
        assert result["criteria"]["folds_profitable"] is False, (
            "5 profitable out of 9 folds (55%) is below the original 5/7 (71%) bar"
        )

    def test_profitable_folds_passes_at_ratio_with_more_folds(self):
        """7/9 (78%) clears the 71% bar."""
        metrics = []
        for i in range(9):
            m = {"net_return": 0.05, "sharpe": 0.6, "max_drawdown": 0.08,
                 "win_rate": 0.55, "payoff_ratio": 2.4, "profit_factor": 1.5,
                 "avg_win": 0.024, "avg_loss": 0.010,
                 "num_trades": 20, "test_year": 2013 + i * 2}
            if i < 2:
                m["net_return"] = -0.01
            metrics.append(m)
        result = run_promotion_gate(metrics, self._passing_shap())
        assert result["criteria"]["folds_profitable"] is True
