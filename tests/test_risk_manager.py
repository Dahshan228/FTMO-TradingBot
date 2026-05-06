from __future__ import annotations

from datetime import datetime, timedelta

import pytest

from src.risk.risk_manager import RiskManager


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

BASE_TIME = datetime(2024, 1, 15, 9, 30, 0)

def make_manager(
    circuit_breaker_count: int = 3,
    circuit_breaker_window_min: int = 60,
    kill_switch_pct: float = 0.20,
    daily_loss_limit_pct: float = 0.15,
) -> RiskManager:
    return RiskManager(
        circuit_breaker_count=circuit_breaker_count,
        circuit_breaker_window_min=circuit_breaker_window_min,
        kill_switch_pct=kill_switch_pct,
        daily_loss_limit_pct=daily_loss_limit_pct,
    )


# ---------------------------------------------------------------------------
# TestCircuitBreaker
# ---------------------------------------------------------------------------

class TestCircuitBreaker:
    def test_allows_after_two_stops(self):
        rm = make_manager()
        t = BASE_TIME
        rm.record_exit(-0.01, "stop_loss", t)
        rm.record_exit(-0.01, "stop_loss", t + timedelta(minutes=10))
        allowed, reason = rm.can_trade(t + timedelta(minutes=20))
        assert allowed is True
        assert reason == ""

    def test_blocks_after_three_stops_in_window(self):
        rm = make_manager()
        t = BASE_TIME
        rm.record_exit(-0.01, "stop_loss", t)
        rm.record_exit(-0.01, "stop_loss", t + timedelta(minutes=10))
        rm.record_exit(-0.01, "stop_loss", t + timedelta(minutes=20))
        allowed, reason = rm.can_trade(t + timedelta(minutes=25))
        assert allowed is False
        assert reason == "circuit_breaker"

    def test_unblocks_after_cooldown(self):
        rm = make_manager()
        t = BASE_TIME
        rm.record_exit(-0.01, "stop_loss", t)
        rm.record_exit(-0.01, "stop_loss", t + timedelta(minutes=10))
        rm.record_exit(-0.01, "stop_loss", t + timedelta(minutes=20))
        # 160 minutes after the last stop-loss — well past 2-hour cooldown
        allowed, reason = rm.can_trade(t + timedelta(minutes=20 + 160))
        assert allowed is True
        assert reason == ""

    def test_take_profit_doesnt_trigger_breaker(self):
        rm = make_manager()
        t = BASE_TIME
        rm.record_exit(0.02, "take_profit", t)
        rm.record_exit(0.02, "take_profit", t + timedelta(minutes=10))
        rm.record_exit(0.02, "take_profit", t + timedelta(minutes=20))
        allowed, reason = rm.can_trade(t + timedelta(minutes=25))
        assert allowed is True
        assert reason == ""

    def test_broker_stop_loss_counts_toward_breaker(self):
        """When MT5 fires a broker-attached SL autonomously, the close handler
        books the exit with reason=``broker_stop_loss`` (not ``stop_loss``).
        The circuit breaker MUST count these — otherwise a streak of
        broker-side stop-outs leaves the counter at zero and never trips,
        defeating the purpose of the breaker entirely."""
        rm = make_manager()
        t = BASE_TIME
        rm.record_exit(-0.01, "broker_stop_loss", t)
        rm.record_exit(-0.01, "broker_stop_loss", t + timedelta(minutes=10))
        rm.record_exit(-0.01, "broker_stop_loss", t + timedelta(minutes=20))
        allowed, reason = rm.can_trade(t + timedelta(minutes=25))
        assert allowed is False
        assert reason == "circuit_breaker"

    def test_broker_take_profit_doesnt_trigger_breaker(self):
        """``broker_take_profit`` is a winning exit (TP hit) — must not count
        toward the breaker."""
        rm = make_manager()
        t = BASE_TIME
        rm.record_exit(0.02, "broker_take_profit", t)
        rm.record_exit(0.02, "broker_take_profit", t + timedelta(minutes=10))
        rm.record_exit(0.02, "broker_take_profit", t + timedelta(minutes=20))
        allowed, reason = rm.can_trade(t + timedelta(minutes=25))
        assert allowed is True
        assert reason == ""


# ---------------------------------------------------------------------------
# TestKillSwitch
# ---------------------------------------------------------------------------

class TestKillSwitch:
    def test_allows_under_limit(self):
        # Use a high daily limit so only kill switch is in play
        rm = make_manager(kill_switch_pct=0.06, daily_loss_limit_pct=0.15)
        rm.record_exit(-0.05, "stop_loss", BASE_TIME)
        allowed, reason = rm.can_trade(BASE_TIME + timedelta(minutes=5))
        assert allowed is True
        assert reason == ""

    def test_blocks_at_limit(self):
        # From inception (peak=0), losing 6% should trip the kill switch.
        rm = make_manager(kill_switch_pct=0.06, daily_loss_limit_pct=0.15)
        rm.record_exit(-0.04, "stop_loss", BASE_TIME)
        rm.record_exit(-0.03, "stop_loss", BASE_TIME + timedelta(minutes=5))
        allowed, reason = rm.can_trade(BASE_TIME + timedelta(minutes=10))
        assert allowed is False
        assert reason == "kill_switch"

    def test_kill_switch_not_reset_by_daily(self):
        rm = make_manager(kill_switch_pct=0.06, daily_loss_limit_pct=0.15)
        rm.record_exit(-0.04, "stop_loss", BASE_TIME)
        rm.record_exit(-0.03, "stop_loss", BASE_TIME + timedelta(minutes=5))
        rm.reset_daily()
        allowed, reason = rm.can_trade(BASE_TIME + timedelta(hours=24))
        assert allowed is False
        assert reason == "kill_switch"

    def test_kill_switch_peak_relative_fires_after_profitable_run(self):
        """Kill switch must fire when drawdown from peak exceeds threshold,
        even when net cumulative P&L is still positive.

        Scenario: earn +8%, then lose 7% from that peak → net is +1% but
        drawdown from peak is 7% which exceeds the 6% kill switch.
        Old from-inception logic would NOT fire here (net is positive).
        """
        rm = make_manager(kill_switch_pct=0.06, daily_loss_limit_pct=0.50)
        # Profitable run: peak rises to +8%
        rm.record_exit(0.08, "take_profit", BASE_TIME)
        assert rm._peak_cumulative_pnl == pytest.approx(0.08)
        # Trade allowed; net is +8%, drawdown from peak = 0
        allowed, _ = rm.can_trade(BASE_TIME + timedelta(minutes=5))
        assert allowed is True
        # Drawdown: lose 7% realized → cumulative is +1%, peak is still +8%
        # drawdown = 0.01 - 0.08 = -0.07 which exceeds -0.06 threshold
        rm.record_exit(-0.07, "stop_loss", BASE_TIME + timedelta(minutes=10))
        allowed, reason = rm.can_trade(BASE_TIME + timedelta(minutes=15))
        assert allowed is False
        assert reason == "kill_switch"

    def test_kill_switch_peak_not_ratcheted_by_unrealized_spike(self):
        """Transient unrealized gains must NOT advance the peak used in the
        kill-switch calculation.

        Scenario: account earns +2% realized (peak = 0.02), then an open
        position shows +10% unrealized (spike). If the spike were to set
        peak=0.12 and then unwinds to -0.03 unrealized, the kill-switch
        would see drawdown = (0.02 + -0.03) - 0.12 = -0.13, far exceeding
        the 6% threshold and falsely halting the bot.
        """
        rm = make_manager(kill_switch_pct=0.06, daily_loss_limit_pct=0.50)
        # Realized gain: peak should be set to 0.02
        rm.record_exit(0.02, "take_profit", BASE_TIME)
        assert rm._peak_cumulative_pnl == pytest.approx(0.02)
        # Transient unrealized spike — must NOT change peak
        rm.update_unrealized(0.10)
        assert rm._peak_cumulative_pnl == pytest.approx(0.02), (
            "peak must not advance due to unrealized P&L"
        )
        # Spike retraces to a modest unrealized loss
        rm.update_unrealized(-0.03)
        # drawdown = (0.02 + -0.03) - 0.02 = -0.03, within 6% threshold → allowed
        allowed, reason = rm.can_trade(BASE_TIME + timedelta(minutes=5))
        assert allowed is True
        assert reason == ""

    def test_peak_drawdown_method_returns_correct_value(self):
        """peak_drawdown() must return signed fraction relative to realized peak."""
        rm = make_manager(kill_switch_pct=0.20, daily_loss_limit_pct=0.50)
        rm.record_exit(0.10, "take_profit", BASE_TIME)
        rm.update_unrealized(-0.04)
        # drawdown = (0.10 + -0.04) - 0.10 = -0.04
        assert rm.peak_drawdown() == pytest.approx(-0.04)


class TestPctValidation:
    """Constructor must reject misconfigured pct values to prevent the kill
    switch becoming unreachable. Fractions are configured as 0.06 / 0.03;
    a stray 6.0 / 3.0 from a unit migration must surface as an error, not
    silently make the limits infinite."""

    def test_kill_switch_pct_above_one_raises(self):
        with pytest.raises(ValueError):
            RiskManager(
                circuit_breaker_count=3, circuit_breaker_window_min=60,
                kill_switch_pct=6.0, daily_loss_limit_pct=0.03,
            )

    def test_daily_loss_limit_pct_above_one_raises(self):
        with pytest.raises(ValueError):
            RiskManager(
                circuit_breaker_count=3, circuit_breaker_window_min=60,
                kill_switch_pct=0.06, daily_loss_limit_pct=3.0,
            )

    def test_legitimate_fractions_accepted(self):
        # Sanity: production values must still construct cleanly.
        RiskManager(
            circuit_breaker_count=3, circuit_breaker_window_min=60,
            kill_switch_pct=0.06, daily_loss_limit_pct=0.03,
        )


# ---------------------------------------------------------------------------
# TestDailyLossLimit
# ---------------------------------------------------------------------------

class TestDailyLossLimit:
    def test_allows_under_daily_limit(self):
        rm = make_manager(daily_loss_limit_pct=0.03)
        rm.record_exit(-0.02, "stop_loss", BASE_TIME)
        allowed, reason = rm.can_trade(BASE_TIME + timedelta(minutes=5))
        assert allowed is True
        assert reason == ""

    def test_blocks_at_daily_limit(self):
        rm = make_manager(daily_loss_limit_pct=0.03)
        rm.record_exit(-0.02, "stop_loss", BASE_TIME)
        rm.record_exit(-0.02, "take_profit", BASE_TIME + timedelta(minutes=5))
        allowed, reason = rm.can_trade(BASE_TIME + timedelta(minutes=10))
        assert allowed is False
        assert reason == "daily_loss"

    def test_reset_daily_clears_daily_pnl(self):
        rm = make_manager(kill_switch_pct=0.06, daily_loss_limit_pct=0.03)
        rm.record_exit(-0.035, "stop_loss", BASE_TIME)
        # blocked before reset
        allowed, _ = rm.can_trade(BASE_TIME + timedelta(minutes=5))
        assert allowed is False
        rm.reset_daily()
        # cumulative is -3.5% which is under kill switch (6%), so allowed after reset
        allowed, reason = rm.can_trade(BASE_TIME + timedelta(hours=24))
        assert allowed is True
        assert reason == ""


# ---------------------------------------------------------------------------
# TestCanTrade
# ---------------------------------------------------------------------------

class TestCanTrade:
    def test_fresh_manager_allows(self):
        rm = make_manager()
        allowed, reason = rm.can_trade(BASE_TIME)
        assert allowed is True
        assert reason == ""


class TestUnrealizedPnL:
    """MTM checks: intraday drawdown on an open position must trip limits
    before the stop fires or the exit is recorded."""

    def test_unrealized_drawdown_trips_daily_loss(self):
        rm = make_manager(kill_switch_pct=0.10, daily_loss_limit_pct=0.03)
        rm.update_unrealized(-0.04)
        allowed, reason = rm.can_trade(BASE_TIME)
        assert allowed is False
        assert reason == "daily_loss"

    def test_unrealized_drawdown_trips_kill_switch(self):
        rm = make_manager(kill_switch_pct=0.06, daily_loss_limit_pct=0.10)
        rm.update_unrealized(-0.07)
        allowed, reason = rm.can_trade(BASE_TIME)
        assert allowed is False
        assert reason == "kill_switch"

    def test_combined_realized_and_unrealized(self):
        """Realized + unrealized together exceed limit even if each is fine alone."""
        rm = make_manager(kill_switch_pct=0.10, daily_loss_limit_pct=0.03)
        rm.record_exit(-0.02, "stop_loss", BASE_TIME)
        # record_exit clears unrealized — re-arm it after the realized hit
        rm.update_unrealized(-0.02)
        allowed, reason = rm.can_trade(BASE_TIME + timedelta(minutes=5))
        assert allowed is False
        assert reason == "daily_loss"

    def test_update_unrealized_reversible(self):
        """Unrealized recovering back above the limit re-allows trading."""
        rm = make_manager(kill_switch_pct=0.10, daily_loss_limit_pct=0.03)
        rm.update_unrealized(-0.04)
        assert rm.can_trade(BASE_TIME)[0] is False
        rm.update_unrealized(-0.01)
        assert rm.can_trade(BASE_TIME)[0] is True

    def test_record_exit_clears_unrealized(self):
        """Closing the position zeroes unrealized so it doesn't double-count."""
        rm = make_manager()
        rm.update_unrealized(-0.02)
        rm.record_exit(-0.02, "stop_loss", BASE_TIME)
        assert rm._unrealized_pnl == 0.0
