import json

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
        """Per-trade expected value below MIN_EXPECTED_VALUE_PER_TRADE (30bps) fails.

        EV = WR * avg_win - (1-WR) * avg_loss. With WR=0.55, avg_win=0.010,
        avg_loss=0.010: EV = 0.0055 - 0.0045 = 0.0010 = 10bps, well under
        the 30bps minimum.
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


class TestPromotionGateCPCV:
    """Promotion gate must honour the CPCV report's verdict when present.

    scripts/cpcv_validation.py writes ``cpcv_report.json`` alongside the
    production model with a ``verdict`` field in {"ROBUST", "CAUTION",
    "FRAGILE"}. The promotion gate MUST consult that file: FRAGILE blocks
    promotion, CAUTION warns but passes, and a missing report warns that
    CPCV was not run.
    """

    def _passing_metrics(self):
        return [
            {"net_return": 0.05, "sharpe": 0.6, "max_drawdown": 0.08,
             "win_rate": 0.55, "payoff_ratio": 2.4, "profit_factor": 1.5,
             "avg_win": 0.024, "avg_loss": 0.010,
             "num_trades": 20, "test_year": 2013 + i * 2}
            for i in range(7)
        ]

    def _passing_shap(self):
        return {
            "f0": {"stable": True, "sign_flips": 0},
            "f1": {"stable": True, "sign_flips": 1},
            "_all_stable": True,
        }

    def _write_cpcv_report(self, model_dir, verdict: str):
        (model_dir / "cpcv_report.json").write_text(
            json.dumps({"verdict": verdict, "pbo": {"value": 0.4}})
        )

    def test_fragile_cpcv_blocks_promotion(self, tmp_path):
        """A FRAGILE verdict must fail the gate with reason 'cpcv_fragile'."""
        self._write_cpcv_report(tmp_path, "FRAGILE")
        result = run_promotion_gate(
            self._passing_metrics(),
            self._passing_shap(),
            model_dir=str(tmp_path),
        )
        assert result["passed"] is False
        # A criterion named after the failure reason should be present and False.
        assert result["criteria"].get("cpcv_robust") is False, (
            "FRAGILE CPCV verdict must surface as a failed gate criterion"
        )

    def test_caution_cpcv_passes_with_warning(self, tmp_path, caplog):
        """CAUTION verdict must NOT block promotion but should warn."""
        import logging

        self._write_cpcv_report(tmp_path, "CAUTION")
        with caplog.at_level(logging.WARNING):
            result = run_promotion_gate(
                self._passing_metrics(),
                self._passing_shap(),
                model_dir=str(tmp_path),
            )
        assert result["passed"] is True
        assert result["criteria"].get("cpcv_robust") is True
        # Warning must mention CPCV / caution so the operator can act.
        warnings = " ".join(r.getMessage().lower() for r in caplog.records)
        assert "cpcv" in warnings or "caution" in warnings

    def test_robust_cpcv_passes_silently(self, tmp_path):
        """ROBUST verdict passes the criterion cleanly."""
        self._write_cpcv_report(tmp_path, "ROBUST")
        result = run_promotion_gate(
            self._passing_metrics(),
            self._passing_shap(),
            model_dir=str(tmp_path),
        )
        assert result["passed"] is True
        assert result["criteria"].get("cpcv_robust") is True

    def test_missing_cpcv_warns_but_passes(self, tmp_path, caplog):
        """No cpcv_report.json present: warn that CPCV was not run; gate still
        passes on its 6 original criteria so existing pipelines keep working."""
        import logging

        with caplog.at_level(logging.WARNING):
            result = run_promotion_gate(
                self._passing_metrics(),
                self._passing_shap(),
                model_dir=str(tmp_path),
            )
        assert result["passed"] is True
        warnings = " ".join(r.getMessage().lower() for r in caplog.records)
        assert "cpcv" in warnings, "missing CPCV must produce a warning"

    def test_no_model_dir_still_works(self):
        """Back-compat: callers that don't pass model_dir get a default-OK
        gate decision (no CPCV check). Existing tests rely on this."""
        result = run_promotion_gate(self._passing_metrics(), self._passing_shap())
        assert result["passed"] is True
