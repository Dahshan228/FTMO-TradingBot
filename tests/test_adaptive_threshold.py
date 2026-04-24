from __future__ import annotations

"""Tests for src/execution/sizing.py::AdaptiveThreshold."""

import math

import pytest

from src.execution.sizing import AdaptiveThreshold


def _pnls_with_sharpe(target_sharpe: float, n: int = 50, std: float = 0.01) -> list[float]:
    """Generate a pnl list whose sample Sharpe ≈ target_sharpe.

    Uses ``mean = sharpe * std / sqrt(252)`` so the live calc lands on the target.
    Alternates ±std so std() is close to ``std`` regardless of n."""
    mean = target_sharpe * std / math.sqrt(252.0)
    pnls = []
    for i in range(n):
        offset = std if i % 2 == 0 else -std
        pnls.append(mean + offset)
    return pnls


class TestAdaptiveThresholdWidening:
    def test_widens_when_sharpe_below_trigger(self):
        adapter = AdaptiveThreshold(
            base_threshold=0.3,
            baseline_sharpe=1.0,
            degradation_trigger=0.5,
            widen_multiplier=1.5,
            min_trades=10,
        )
        # Sharpe well below 1.0 × 0.5 = 0.5 trigger.
        adapter.update(_pnls_with_sharpe(0.2, n=40))
        assert adapter.current_multiplier == pytest.approx(1.5)
        assert adapter.threshold == pytest.approx(0.45)

    def test_recovers_when_sharpe_returns(self):
        adapter = AdaptiveThreshold(
            base_threshold=0.3,
            baseline_sharpe=1.0,
            degradation_trigger=0.5,
            widen_multiplier=1.5,
            min_trades=10,
        )
        # First widen
        adapter.update(_pnls_with_sharpe(0.1, n=40))
        assert adapter.current_multiplier == pytest.approx(1.5)

        # Sharpe recovers → snap back to base.
        adapter.update(_pnls_with_sharpe(1.2, n=40))
        assert adapter.current_multiplier == pytest.approx(1.0)
        assert adapter.threshold == pytest.approx(0.3)

    def test_hard_cap_respected(self):
        """widen_multiplier above max_multiplier must be clamped on construction."""
        adapter = AdaptiveThreshold(
            base_threshold=0.3,
            widen_multiplier=5.0,
            max_multiplier=2.0,
            min_trades=10,
        )
        assert adapter.widen_multiplier == 2.0

    def test_min_trades_is_noop(self):
        """Too few samples → preserve prior multiplier (no update)."""
        adapter = AdaptiveThreshold(base_threshold=0.3, min_trades=30)
        adapter.current_multiplier = 1.5  # simulate prior widen

        adapter.update([0.01] * 10)  # only 10 samples
        assert adapter.current_multiplier == 1.5  # unchanged

    def test_zero_std_is_noop(self):
        """Constant-pnl window → std=0, can't compute Sharpe — preserve state."""
        adapter = AdaptiveThreshold(base_threshold=0.3, min_trades=10)
        adapter.current_multiplier = 1.5
        adapter.update([0.005] * 40)  # all identical
        assert adapter.current_multiplier == 1.5

    def test_reset_clears_state(self):
        adapter = AdaptiveThreshold(base_threshold=0.3, min_trades=10)
        adapter.update(_pnls_with_sharpe(0.1, n=40))
        assert adapter.current_multiplier > 1.0

        adapter.reset()
        assert adapter.current_multiplier == 1.0
        assert math.isnan(adapter.last_sharpe)

    def test_invalid_max_multiplier_raises(self):
        with pytest.raises(ValueError):
            AdaptiveThreshold(base_threshold=0.3, max_multiplier=0.8)

    def test_invalid_widen_multiplier_raises(self):
        with pytest.raises(ValueError):
            AdaptiveThreshold(base_threshold=0.3, widen_multiplier=0.8)

    def test_threshold_property_uses_current_multiplier(self):
        adapter = AdaptiveThreshold(base_threshold=0.3)
        assert adapter.threshold == pytest.approx(0.3)
        adapter.current_multiplier = 2.0
        assert adapter.threshold == pytest.approx(0.6)
