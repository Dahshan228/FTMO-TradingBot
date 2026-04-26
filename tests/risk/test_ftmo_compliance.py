"""FTMOCompliance — daily / overall / consistency rule logic."""
from __future__ import annotations

import pytest

from src.risk.ftmo_compliance import FTMOCompliance


def test_daily_limit_uses_max_of_prev_close_and_initial_balance():
    fc = FTMOCompliance(initial_balance=100_000.0, profit_target_pct=0.10)
    # No prev-day close yet — baseline = initial_balance
    assert fc.daily_loss_baseline == 100_000.0
    # 5% below initial = $95k floor
    assert fc.check_daily_limit(equity=95_001.0) is True
    assert fc.check_daily_limit(equity=94_999.0) is False


def test_daily_baseline_uses_higher_of_two_after_winning_day():
    fc = FTMOCompliance(initial_balance=100_000.0, profit_target_pct=0.10)
    fc.update_daily_baseline(close_equity=105_000.0)
    # Now baseline = max(105_000, 100_000) = 105_000
    assert fc.daily_loss_baseline == 105_000.0
    # 5% below 105k = $99,750 floor
    assert fc.check_daily_limit(equity=99_751.0) is True
    assert fc.check_daily_limit(equity=99_749.0) is False


def test_daily_baseline_uses_initial_after_losing_day():
    fc = FTMOCompliance(initial_balance=100_000.0, profit_target_pct=0.10)
    fc.update_daily_baseline(close_equity=98_000.0)
    # Baseline = max(98_000, 100_000) = 100_000
    assert fc.daily_loss_baseline == 100_000.0


def test_overall_limit_always_against_initial_balance():
    fc = FTMOCompliance(initial_balance=100_000.0, profit_target_pct=0.10)
    # 10% drawdown from initial = $90k floor
    assert fc.check_overall_limit(equity=90_001.0) is True
    assert fc.check_overall_limit(equity=89_999.0) is False
    # Even after a winning streak, the overall limit doesn't move up
    fc.update_daily_baseline(close_equity=130_000.0)
    assert fc.check_overall_limit(equity=89_999.0) is False


def test_consistency_rule_warns_only():
    """The consistency rule never blocks; it only reports a violation."""
    fc = FTMOCompliance(initial_balance=100_000.0, profit_target_pct=0.10)
    # Total profit = $4000; today made $2500 (62.5%) — violates the 50% rule
    assert fc.check_consistency(today_pnl=2_500.0, total_profit=4_000.0) is False
    # Today made $1500 (37.5%) — OK
    assert fc.check_consistency(today_pnl=1_500.0, total_profit=4_000.0) is True
    # No total profit yet — vacuously true (avoids div-by-zero)
    assert fc.check_consistency(today_pnl=0.0, total_profit=0.0) is True


def test_progress_reports_distance_to_targets():
    fc = FTMOCompliance(initial_balance=100_000.0, profit_target_pct=0.10)
    fc.update_daily_baseline(close_equity=103_000.0)

    progress = fc.progress(equity=102_500.0)
    assert progress["distance_to_daily_loss_pct"] == pytest.approx(
        (102_500.0 - 103_000.0 * 0.95) / 102_500.0, rel=1e-6
    )
    assert progress["distance_to_overall_loss_pct"] == pytest.approx(
        (102_500.0 - 100_000.0 * 0.90) / 102_500.0, rel=1e-6
    )
    assert progress["profit_to_target_pct"] == pytest.approx(
        (102_500.0 - 100_000.0) / (100_000.0 * 0.10), rel=1e-6
    )
