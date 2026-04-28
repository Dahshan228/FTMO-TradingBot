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


class TestResumeHealthGate:
    """Operator resume must not silently clear a tripped fetch circuit unless
    upstream is actually healthy — otherwise the loop happily resumes trading
    on whatever the (still-broken) fetcher serves next tick."""

    def test_resume_with_tripped_circuit_probes_fetcher(self, loop_with_bus):
        loop, bus, _, _ = loop_with_bus
        loop._paused = True
        loop._fetch_circuit_tripped = True
        loop._fetcher = MagicMock()
        loop._fetcher.fetch.return_value = {"SPY": object()}  # truthy = healthy

        cid = bus.submit("resume")
        loop._poll_control()

        loop._fetcher.fetch.assert_called_once()
        assert loop._fetch_circuit_tripped is False
        assert loop._paused is False
        assert bus.get(cid).status == "completed"

    def test_resume_with_failing_probe_keeps_circuit_tripped(self, loop_with_bus):
        loop, bus, _, _ = loop_with_bus
        loop._paused = True
        loop._fetch_circuit_tripped = True
        loop._fetcher = MagicMock()
        loop._fetcher.fetch.return_value = {}  # empty = unhealthy

        cid = bus.submit("resume")
        loop._poll_control()

        # Circuit stays tripped + still paused — operator must investigate.
        assert loop._fetch_circuit_tripped is True
        assert loop._paused is True
        cmd = bus.get(cid)
        assert cmd.status == "failed"
        assert "fetch" in cmd.result.lower() or "probe" in cmd.result.lower()

    def test_resume_force_overrides_failing_probe(self, loop_with_bus):
        """Operator can force-clear with explicit args={'force': true} when
        they have out-of-band evidence the data path is healthy."""
        loop, bus, _, _ = loop_with_bus
        loop._paused = True
        loop._fetch_circuit_tripped = True
        loop._fetcher = MagicMock()
        loop._fetcher.fetch.return_value = {}

        cid = bus.submit("resume", args={"force": True})
        loop._poll_control()

        assert loop._fetch_circuit_tripped is False
        assert loop._paused is False
        assert bus.get(cid).status == "completed"

    def test_resume_without_tripped_circuit_skips_probe(self, loop_with_bus):
        """If the circuit was never tripped, no probe is needed."""
        loop, bus, _, _ = loop_with_bus
        loop._paused = True
        loop._fetch_circuit_tripped = False
        loop._fetcher = MagicMock()

        cid = bus.submit("resume")
        loop._poll_control()

        loop._fetcher.fetch.assert_not_called()
        assert loop._paused is False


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

    def test_reconcile_qty_mismatch_flagged(self, loop_with_bus):
        from src.execution.engine import Position
        from src.execution.stops import StopState
        loop, bus, adapter, _ = loop_with_bus
        adapter._positions["SPY"] = BrokerPosition(
            symbol="SPY", qty=5, side="long", avg_entry_price=470.0,
            current_price=470.0, unrealized_pnl=0.0,
        )
        stop = StopState.from_entry(
            side="long", entry_price=470.0, atr=2.0,
            atr_stop_loss_mult=1.5, atr_take_profit_mult=3.0,
            trailing_stop_pct=0.015, partial_profit_pct=0.5,
            partial_profit_threshold=0.04, time_stop_bars=20, entry_bar=0,
        )
        loop._engine.position = Position(
            side="long", entry_price=470.0, entry_bar=0,
            entry_time=datetime(2026, 4, 16, 10, 30), size=0.08,
            stop_state=stop, qty=10,
        )
        cid = bus.submit("reconcile")
        loop._poll_control()
        cmd = bus.get(cid)
        assert cmd.status == "completed"
        assert "qty mismatch" in cmd.result.lower()
        assert "5" in cmd.result and "10" in cmd.result

    def test_reconcile_entry_price_mismatch_flagged(self, loop_with_bus):
        from src.execution.engine import Position
        from src.execution.stops import StopState
        loop, bus, adapter, _ = loop_with_bus
        adapter._positions["SPY"] = BrokerPosition(
            symbol="SPY", qty=10, side="long", avg_entry_price=480.0,
            current_price=480.0, unrealized_pnl=0.0,
        )
        stop = StopState.from_entry(
            side="long", entry_price=470.0, atr=2.0,
            atr_stop_loss_mult=1.5, atr_take_profit_mult=3.0,
            trailing_stop_pct=0.015, partial_profit_pct=0.5,
            partial_profit_threshold=0.04, time_stop_bars=20, entry_bar=0,
        )
        loop._engine.position = Position(
            side="long", entry_price=470.0, entry_bar=0,
            entry_time=datetime(2026, 4, 16, 10, 30), size=0.08,
            stop_state=stop, qty=10,
        )
        cid = bus.submit("reconcile")
        loop._poll_control()
        cmd = bus.get(cid)
        assert cmd.status == "completed"
        assert "entry price" in cmd.result.lower()

    def test_reconcile_in_sync_with_qty_and_price(self, loop_with_bus):
        from src.execution.engine import Position
        from src.execution.stops import StopState
        loop, bus, adapter, _ = loop_with_bus
        adapter._positions["SPY"] = BrokerPosition(
            symbol="SPY", qty=10, side="long", avg_entry_price=470.0,
            current_price=470.0, unrealized_pnl=0.0,
        )
        stop = StopState.from_entry(
            side="long", entry_price=470.0, atr=2.0,
            atr_stop_loss_mult=1.5, atr_take_profit_mult=3.0,
            trailing_stop_pct=0.015, partial_profit_pct=0.5,
            partial_profit_threshold=0.04, time_stop_bars=20, entry_bar=0,
        )
        loop._engine.position = Position(
            side="long", entry_price=470.0, entry_bar=0,
            entry_time=datetime(2026, 4, 16, 10, 30), size=0.08,
            stop_state=stop, qty=10,
        )
        cid = bus.submit("reconcile")
        loop._poll_control()
        cmd = bus.get(cid)
        assert cmd.status == "completed"
        assert "in sync" in cmd.result.lower()


class TestReentryFreshnessGuard:
    def test_first_entry_allowed(self, loop_with_bus):
        loop, _, _, _ = loop_with_bus
        loop._last_signal_score = 0.5
        assert loop._entry_allowed_by_freshness_guard() is True

    def test_second_entry_blocked_at_default_cap(self, loop_with_bus):
        loop, _, _, _ = loop_with_bus
        loop._last_signal_score = 0.5
        assert loop._entry_allowed_by_freshness_guard() is True
        loop._record_entry_for_freshness_guard()
        # Default max_entries_per_day=1; second entry same day is blocked
        assert loop._entry_allowed_by_freshness_guard() is False

    def test_counter_rolls_on_new_day(self, loop_with_bus):
        loop, _, _, _ = loop_with_bus
        loop._last_signal_score = 0.5
        loop._record_entry_for_freshness_guard()
        assert loop._entries_today == 1
        # Pretend the next tick is tomorrow
        from datetime import timedelta
        loop._entries_today_date = (loop._now().date() - timedelta(days=1))
        assert loop._entry_allowed_by_freshness_guard() is True
        assert loop._entries_today == 0

    def test_delta_requirement_blocks_stale_score(self, loop_with_bus):
        loop, _, _, _ = loop_with_bus
        loop._max_entries_per_day = 5
        loop._reentry_signal_delta = 0.1
        loop._last_signal_score = 0.5
        loop._record_entry_for_freshness_guard()
        # Same-day, score unchanged → blocked even though cap allows more
        loop._last_signal_score = 0.52
        assert loop._entry_allowed_by_freshness_guard() is False

    def test_delta_requirement_allows_moved_score(self, loop_with_bus):
        loop, _, _, _ = loop_with_bus
        loop._max_entries_per_day = 5
        loop._reentry_signal_delta = 0.1
        loop._last_signal_score = 0.5
        loop._record_entry_for_freshness_guard()
        loop._last_signal_score = 0.7  # moved 0.2 > 0.1
        assert loop._entry_allowed_by_freshness_guard() is True

    def test_daily_reset_clears_counter(self, loop_with_bus):
        loop, _, _, _ = loop_with_bus
        loop._last_signal_score = 0.5
        loop._record_entry_for_freshness_guard()
        assert loop._entries_today == 1
        loop._daily_reset()
        assert loop._entries_today == 0
        assert loop._last_entry_signal_score is None


class TestRollingKelly:
    def _seed_exits(self, loop, db, pnls):
        from src.broker.metrics import TradeMetrics
        if loop._metrics is None:
            loop._metrics = TradeMetrics(db)
        for i, pnl in enumerate(pnls):
            loop._metrics.record_exit(
                timestamp=datetime(2026, 4, 20, 10, i % 60),
                symbol="SPY",
                side="sell",
                expected_price=470.0,
                fill_price=470.0 * (1 + pnl),
                qty=10,
                exit_reason="take_profit" if pnl > 0 else "stop_loss",
                pnl_pct=pnl,
            )

    def test_rolling_kelly_stats_returns_none_when_empty(self, loop_with_bus):
        from src.broker.metrics import TradeMetrics
        loop, _, _, db = loop_with_bus
        metrics = TradeMetrics(db)
        assert metrics.rolling_kelly_stats(n_trades=10) is None

    def test_rolling_kelly_stats_reads_from_metrics(self, loop_with_bus):
        loop, _, _, db = loop_with_bus
        self._seed_exits(loop, db, [0.02, -0.01, 0.03, -0.015, 0.025, -0.02])
        # E9 fix raised the production min_trades to 30 (sample noise
        # dominates Kelly under that). Override here so the test still
        # exercises the win/loss arithmetic with its small synthetic set.
        stats = loop._metrics.rolling_kelly_stats(n_trades=6, min_trades=1)
        assert stats is not None
        assert stats["n"] == 6
        assert 0.49 < stats["win_rate"] < 0.51  # 3/6
        assert stats["avg_win"] == pytest.approx((0.02 + 0.03 + 0.025) / 3)
        assert stats["avg_loss"] == pytest.approx((0.01 + 0.015 + 0.02) / 3)

    def test_update_sizing_stats_applies_when_valid(self, loop_with_bus):
        loop, _, _, _ = loop_with_bus
        loop._engine.update_sizing_stats(win_rate=0.6, avg_win=0.025, avg_loss=0.012)
        assert loop._engine._win_rate == 0.6
        assert loop._engine._avg_win == 0.025
        assert loop._engine._avg_loss == 0.012

    def test_update_sizing_stats_rejects_garbage(self, loop_with_bus):
        loop, _, _, _ = loop_with_bus
        before = (loop._engine._win_rate, loop._engine._avg_win, loop._engine._avg_loss)
        loop._engine.update_sizing_stats(win_rate=0.0, avg_win=0.02, avg_loss=0.01)
        loop._engine.update_sizing_stats(win_rate=0.6, avg_win=0.0, avg_loss=0.01)
        loop._engine.update_sizing_stats(win_rate=0.6, avg_win=0.02, avg_loss=0.0)
        after = (loop._engine._win_rate, loop._engine._avg_win, loop._engine._avg_loss)
        assert before == after

    def test_maybe_recalibrate_triggers_after_window(self, loop_with_bus):
        loop, _, _, db = loop_with_bus
        loop._kelly_recalibrate_every = 3
        loop._kelly_window_trades = 10
        self._seed_exits(loop, db, [0.02, -0.01, 0.03, -0.015])
        loop._exits_since_kelly_update = 3
        loop._maybe_recalibrate_kelly()
        assert loop._exits_since_kelly_update == 0
        # Stats should have been applied
        assert 0.0 < loop._engine._win_rate < 1.0

    def test_maybe_recalibrate_noop_when_disabled(self, loop_with_bus):
        loop, _, _, db = loop_with_bus
        loop._kelly_recalibrate_every = 0  # disabled
        before = (loop._engine._win_rate, loop._engine._avg_win, loop._engine._avg_loss)
        self._seed_exits(loop, db, [0.02, -0.01] * 10)
        loop._exits_since_kelly_update = 100
        loop._maybe_recalibrate_kelly()
        after = (loop._engine._win_rate, loop._engine._avg_win, loop._engine._avg_loss)
        assert before == after


class TestVixCache:
    def test_update_vix_cache_picks_up_caret_vix(self, loop_with_bus):
        loop, _, _, _ = loop_with_bus
        multi = {
            "^VIX": pd.DataFrame({"close": [14.2, 15.1, 16.3]}),
            "SPY": pd.DataFrame({"close": [470.0]}),
        }
        loop._update_vix_cache(multi)
        assert loop._last_vix_close == 16.3

    def test_update_vix_cache_falls_back_to_bare_vix_key(self, loop_with_bus):
        loop, _, _, _ = loop_with_bus
        multi = {"VIX": pd.DataFrame({"close": [22.5]})}
        loop._update_vix_cache(multi)
        assert loop._last_vix_close == 22.5

    def test_update_vix_cache_noop_when_missing(self, loop_with_bus):
        loop, _, _, _ = loop_with_bus
        loop._last_vix_close = 18.0
        loop._update_vix_cache({"SPY": pd.DataFrame({"close": [470.0]})})
        assert loop._last_vix_close == 18.0  # preserved

    def test_update_vix_cache_ignores_nonpositive(self, loop_with_bus):
        loop, _, _, _ = loop_with_bus
        loop._last_vix_close = 19.0
        loop._update_vix_cache({"^VIX": pd.DataFrame({"close": [0.0]})})
        assert loop._last_vix_close == 19.0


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


class TestManualCloseBooksPnL:
    """Manual close / kill switch must route through engine._close_position so
    the risk manager and trade log see the realized P&L. Without this, daily
    loss limits / cumulative drawdown drift from reality after operator action."""

    def _seed_engine_position(self, loop, side: str = "long", entry: float = 470.0):
        from src.execution.engine import Position
        from src.execution.stops import StopState
        stop = StopState.from_entry(
            side=side, entry_price=entry, atr=2.0,
            atr_stop_loss_mult=1.5, atr_take_profit_mult=3.0,
            trailing_stop_pct=0.015, partial_profit_pct=0.5,
            partial_profit_threshold=0.04, time_stop_bars=20, entry_bar=0,
        )
        loop._engine.position = Position(
            side=side, entry_price=entry, entry_bar=0,
            entry_time=datetime(2026, 4, 16, 10, 30), size=0.08, stop_state=stop,
        )

    def test_close_position_books_pnl_through_engine(self, loop_with_bus):
        loop, bus, adapter, _ = loop_with_bus
        # Broker fills at 469 — long entry 470 → -0.21% raw, -0.017% account
        adapter.fill_price = 469.0
        adapter._positions["SPY"] = BrokerPosition(
            symbol="SPY", qty=10, side="long",
            avg_entry_price=470.0, current_price=469.0, unrealized_pnl=-10.0,
        )
        self._seed_engine_position(loop, side="long", entry=470.0)

        cid = bus.submit("close_position")
        loop._poll_control()

        assert bus.get(cid).status == "completed"
        # Engine is flat
        assert loop._engine.position is None
        # Trade log got a manual_close entry
        assert len(loop._engine.trade_log) == 1
        t = loop._engine.trade_log[0]
        assert t["exit_reason"] == "manual_close"
        # Risk manager saw the loss (account-weighted, so small but negative)
        rm = loop._engine._risk_manager
        assert rm._daily_pnl < 0
        assert rm._cumulative_pnl < 0

    def test_kill_switch_books_pnl_through_engine(self, loop_with_bus):
        loop, bus, adapter, _ = loop_with_bus
        adapter.fill_price = 465.0
        adapter._positions["SPY"] = BrokerPosition(
            symbol="SPY", qty=10, side="long",
            avg_entry_price=470.0, current_price=465.0, unrealized_pnl=-50.0,
        )
        self._seed_engine_position(loop, side="long", entry=470.0)

        cid = bus.submit("kill_switch")
        loop._poll_control()

        assert bus.get(cid).status == "completed"
        assert loop._paused is True
        assert loop._engine.position is None
        assert len(loop._engine.trade_log) == 1
        assert loop._engine.trade_log[0]["exit_reason"] == "manual_kill_switch"
        rm = loop._engine._risk_manager
        assert rm._daily_pnl < 0


class TestShutdown:
    def test_shutdown_marks_running_false(self, loop_with_bus):
        loop, bus, _, _ = loop_with_bus
        loop._running = True
        cid = bus.submit("shutdown")
        loop._poll_control()
        assert loop._stop_requested is True
        assert bus.get(cid).status == "completed"
