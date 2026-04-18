from __future__ import annotations

"""Tests for control command dispatch in LiveTradingLoop."""

import tempfile
from datetime import datetime
from unittest.mock import MagicMock

import pandas as pd
import pytest

from src.broker.control_bus import ControlBus
from src.broker.discord import DiscordNotifier
from src.broker.live_loop import LiveTradingLoop
from src.broker.adapter import BrokerPosition
from src.broker.mock_adapter import MockAdapter
from src.broker.news_gate import NewsGate
from src.broker.state import StateManager
from src.data.database import Database
from src.execution.engine import ExecutionEngine, TradeAction


def _make_config() -> dict:
    return {
        "broker": {
            "provider": "mock",
            "base_url": "https://paper-api.alpaca.markets",
            "timeframe": "15Min",
            "symbol": "SPY",
            "retry_attempts": 3,
            "retry_backoff_base": 1.0,
        },
        "execution": {
            "kelly_fraction": 0.10,
            "max_position_pct": 0.10,
            "atr_stop_loss_mult": 1.5,
            "atr_take_profit_mult": 3.0,
            "trailing_stop_pct": 0.015,
            "partial_profit_pct": 0.50,
            "partial_profit_threshold": 0.04,
            "cooldown_bars": 8,
            "cooldown_minutes": 120,
        },
        "model": {"signal_threshold": 0.3},
        "risk": {
            "circuit_breaker_count": 3,
            "circuit_breaker_window_min": 60,
            "kill_switch_pct": 0.06,
            "daily_loss_limit_pct": 0.03,
        },
        "news": {
            "enabled": False,
            "block_minutes_before": 30,
            "block_minutes_after": 15,
            "calendar_path": "/nonexistent.json",
        },
        "live": {
            "bar_interval_minutes": 15,
            "market_open": "09:30",
            "market_close": "16:00",
            "timezone": "US/Eastern",
            "feature_lookback_days": 60,
            "force_close_eod": True,
        },
        "data": {
            "tickers": ["SPY"],
        },
    }


@pytest.fixture
def loop_with_bus():
    config = _make_config()
    tmp = tempfile.NamedTemporaryFile(suffix=".db", delete=False)
    tmp.close()
    db = Database(tmp.name)
    db.create_tables()
    bus = ControlBus(db)
    adapter = MockAdapter(equity=100_000, fill_price=470.0)
    loop = LiveTradingLoop(
        config=config,
        broker=adapter,
        engine=ExecutionEngine(config, win_rate=0.55, avg_win=0.02, avg_loss=0.015),
        news_gate=NewsGate("/nonexistent.json", 30, 15),
        state_manager=StateManager(db),
        notifier=DiscordNotifier(webhook_url=None),
        control_bus=bus,
    )
    return loop, bus, adapter, db


class TestPollControl:
    def test_no_pending_is_noop(self, loop_with_bus):
        loop, bus, _, _ = loop_with_bus
        loop._poll_control()  # should not raise

    def test_unknown_command_marks_failed(self, loop_with_bus):
        loop, bus, _, _ = loop_with_bus
        cid = bus.submit("frobnicate")
        loop._poll_control()
        cmd = bus.get(cid)
        assert cmd.status == "failed"
        assert "unknown command" in cmd.result.lower()

    def test_handler_exception_marks_failed(self, loop_with_bus):
        loop, bus, adapter, _ = loop_with_bus
        adapter.get_position = MagicMock(side_effect=RuntimeError("boom"))
        cid = bus.submit("close_position")
        loop._poll_control()
        cmd = bus.get(cid)
        assert cmd.status == "failed"
        assert "boom" in cmd.result


class TestPauseResume:
    def test_pause_sets_flag(self, loop_with_bus):
        loop, bus, _, _ = loop_with_bus
        cid = bus.submit("pause")
        loop._poll_control()
        assert loop._paused is True
        assert bus.get(cid).status == "completed"

    def test_resume_clears_flag(self, loop_with_bus):
        loop, bus, _, _ = loop_with_bus
        loop._paused = True
        cid = bus.submit("resume")
        loop._poll_control()
        assert loop._paused is False
        assert bus.get(cid).status == "completed"

    def test_paused_blocks_entries(self, loop_with_bus):
        loop, bus, adapter, _ = loop_with_bus
        loop._paused = True
        loop._execute_action(TradeAction(action="buy", size=0.05, reason="signal", price=470.0), 470.0)
        # No order submitted
        assert len(adapter.order_history) == 0

    def test_paused_does_not_block_exits(self, loop_with_bus):
        loop, bus, adapter, _ = loop_with_bus
        adapter._positions["SPY"] = BrokerPosition(symbol="SPY", qty=10, side="long", avg_entry_price=470.0, current_price=470.0, unrealized_pnl=0.0)
        loop._paused = True
        loop._execute_action(TradeAction(action="close", size=1.0, reason="kill", price=471.0), 471.0)
        # Exit went through despite pause
        assert len(adapter.order_history) == 1


class TestKillSwitch:
    def test_kill_switch_flattens_and_pauses(self, loop_with_bus):
        loop, bus, adapter, _ = loop_with_bus
        adapter._positions["SPY"] = BrokerPosition(symbol="SPY", qty=10, side="long", avg_entry_price=470.0, current_price=470.0, unrealized_pnl=0.0)
        cid = bus.submit("kill_switch")
        loop._poll_control()
        assert loop._paused is True
        # Order was submitted to flatten
        assert any(o.side == "sell" and o.qty == 10 for o in adapter.order_history)
        assert bus.get(cid).status == "completed"

    def test_kill_switch_no_position_still_pauses(self, loop_with_bus):
        loop, bus, adapter, _ = loop_with_bus
        cid = bus.submit("kill_switch")
        loop._poll_control()
        assert loop._paused is True
        assert bus.get(cid).status == "completed"

    def test_kill_switch_does_not_clear_state_on_rejected_order(self, loop_with_bus):
        """A rejected flatten order must leave engine state intact so reconcile catches it."""
        from src.execution.engine import Position
        from src.execution.stops import StopState

        loop, bus, adapter, _ = loop_with_bus
        loop._fill_timeout_s = 0.1
        loop._fill_poll_s = 0.01
        adapter._submit_status = "rejected"
        adapter._fill_on_get = False
        adapter._positions["SPY"] = BrokerPosition(
            symbol="SPY", qty=10, side="long",
            avg_entry_price=470.0, current_price=470.0, unrealized_pnl=0.0,
        )
        stop = StopState.from_entry(
            side="long", entry_price=470.0, atr=2.0,
            atr_stop_loss_mult=1.5, atr_take_profit_mult=3.0,
            trailing_stop_pct=0.015, partial_profit_pct=0.5,
            partial_profit_threshold=0.04, time_stop_bars=20, entry_bar=0,
        )
        loop._engine.position = Position(
            side="long", entry_price=470.0, entry_bar=0,
            entry_time=datetime(2026, 4, 16, 10, 30), size=0.08, stop_state=stop,
        )

        cid = bus.submit("kill_switch")
        loop._poll_control()

        assert loop._paused is True
        # Engine state NOT cleared — reconcile must catch the orphan
        assert loop._engine.position is not None
        cmd = bus.get(cid)
        assert cmd.status == "completed"
        assert "MANUAL INTERVENTION" in cmd.result

    def test_kill_switch_clears_stale_engine_state_when_broker_flat(self, loop_with_bus):
        """Broker flat but engine has a stale position → clear engine state."""
        from src.execution.engine import Position
        from src.execution.stops import StopState

        loop, bus, adapter, _ = loop_with_bus
        stop = StopState.from_entry(
            side="long", entry_price=470.0, atr=2.0,
            atr_stop_loss_mult=1.5, atr_take_profit_mult=3.0,
            trailing_stop_pct=0.015, partial_profit_pct=0.5,
            partial_profit_threshold=0.04, time_stop_bars=20, entry_bar=0,
        )
        loop._engine.position = Position(
            side="long", entry_price=470.0, entry_bar=0,
            entry_time=datetime(2026, 4, 16, 10, 30), size=0.08, stop_state=stop,
        )

        cid = bus.submit("kill_switch")
        loop._poll_control()

        assert loop._paused is True
        assert loop._engine.position is None


class TestClosePosition:
    def test_close_when_position_exists(self, loop_with_bus):
        loop, bus, adapter, _ = loop_with_bus
        adapter._positions["SPY"] = BrokerPosition(symbol="SPY", qty=5, side="long", avg_entry_price=470.0, current_price=470.0, unrealized_pnl=0.0)
        cid = bus.submit("close_position")
        loop._poll_control()
        assert any(o.side == "sell" and o.qty == 5 for o in adapter.order_history)
        assert bus.get(cid).status == "completed"

    def test_close_when_no_position(self, loop_with_bus):
        loop, bus, adapter, _ = loop_with_bus
        cid = bus.submit("close_position")
        loop._poll_control()
        cmd = bus.get(cid)
        assert cmd.status == "completed"
        assert "no position" in cmd.result.lower()
        assert loop._paused is False  # close alone does not pause


class TestRefreshCalendar:
    def test_calls_updater(self, loop_with_bus):
        loop, bus, _, _ = loop_with_bus
        updater = MagicMock()
        updater.update.return_value = 7
        loop._calendar_updater = updater
        cid = bus.submit("refresh_calendar")
        loop._poll_control()
        updater.update.assert_called_once()
        cmd = bus.get(cid)
        assert cmd.status == "completed"
        assert "7" in cmd.result

    def test_no_updater_marks_failed(self, loop_with_bus):
        loop, bus, _, _ = loop_with_bus
        cid = bus.submit("refresh_calendar")
        loop._poll_control()
        cmd = bus.get(cid)
        assert cmd.status == "failed"


class TestReconcile:
    def test_reconcile_in_sync(self, loop_with_bus):
        loop, bus, adapter, _ = loop_with_bus
        cid = bus.submit("reconcile")
        loop._poll_control()
        cmd = bus.get(cid)
        assert cmd.status == "completed"
        assert "in sync" in cmd.result.lower()

    def test_reconcile_broker_has_db_does_not(self, loop_with_bus):
        loop, bus, adapter, _ = loop_with_bus
        adapter._positions["SPY"] = BrokerPosition(symbol="SPY", qty=3, side="long", avg_entry_price=470.0, current_price=470.0, unrealized_pnl=0.0)
        loop._engine.position = None
        cid = bus.submit("reconcile")
        loop._poll_control()
        cmd = bus.get(cid)
        assert cmd.status == "completed"
        assert "broker" in cmd.result.lower()


class TestReloadModel:
    def test_reload_clears_cached_signal(self, loop_with_bus):
        loop, bus, _, _ = loop_with_bus
        loop._signal_cache_score = 0.42
        loop._signal_cache_date = datetime.now().date()
        cid = bus.submit("reload_model")
        loop._poll_control()
        assert loop._signal_cache_score is None
        assert loop._signal_cache_date is None
        assert bus.get(cid).status == "completed"

    def test_reload_with_new_path(self, loop_with_bus, tmp_path):
        loop, bus, _, _ = loop_with_bus
        new_model = tmp_path / "new.lgb"
        new_model.write_text("dummy")
        cid = bus.submit("reload_model", args={"path": str(new_model)})
        loop._poll_control()
        assert loop._model_path == str(new_model)
        assert bus.get(cid).status == "completed"

    def test_reload_with_missing_path_fails(self, loop_with_bus):
        loop, bus, _, _ = loop_with_bus
        cid = bus.submit("reload_model", args={"path": "/nonexistent.lgb"})
        loop._poll_control()
        cmd = bus.get(cid)
        assert cmd.status == "failed"
        assert "not found" in cmd.result.lower()


class TestShutdown:
    def test_shutdown_marks_running_false(self, loop_with_bus):
        loop, bus, _, _ = loop_with_bus
        loop._running = True
        cid = bus.submit("shutdown")
        loop._poll_control()
        assert loop._stop_requested is True
        assert bus.get(cid).status == "completed"
