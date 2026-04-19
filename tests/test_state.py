from __future__ import annotations

"""Tests for src/broker/state.py."""

import tempfile
from datetime import datetime
from pathlib import Path

import pytest

from src.broker.state import StateManager
from src.data.database import Database
from src.execution.engine import Position
from src.execution.stops import StopState


def _make_db() -> Database:
    tmp = tempfile.NamedTemporaryFile(suffix=".db", delete=False)
    tmp.close()
    db = Database(tmp.name)
    db.create_tables()
    return db


def _make_position() -> Position:
    stop_state = StopState.from_entry(
        side="long",
        entry_price=450.0,
        atr=5.0,
        atr_stop_loss_mult=1.5,
        atr_take_profit_mult=3.0,
        trailing_stop_pct=0.015,
        partial_profit_pct=0.50,
        partial_profit_threshold=0.04,
        time_stop_bars=20,
        entry_bar=42,
    )
    return Position(
        side="long",
        entry_price=450.0,
        entry_bar=42,
        entry_time=datetime(2026, 4, 15, 10, 30),
        size=0.08,
        stop_state=stop_state,
    )


class TestPositionPersistence:
    def test_save_and_load_position(self):
        db = _make_db()
        mgr = StateManager(db)
        pos = _make_position()
        mgr.save_position(pos)
        loaded = mgr.load_position()
        assert loaded is not None
        assert loaded.side == "long"
        assert loaded.entry_price == 450.0
        assert loaded.entry_bar == 42
        assert loaded.size == 0.08
        assert loaded.stop_state.stop_loss_price == pos.stop_state.stop_loss_price

    def test_save_none_clears_position(self):
        db = _make_db()
        mgr = StateManager(db)
        mgr.save_position(_make_position())
        mgr.save_position(None)
        loaded = mgr.load_position()
        assert loaded is None

    def test_load_position_when_none_saved(self):
        db = _make_db()
        mgr = StateManager(db)
        loaded = mgr.load_position()
        assert loaded is None


class TestRiskStatePersistence:
    def test_save_and_load_risk_state(self):
        db = _make_db()
        mgr = StateManager(db)
        mgr.save_risk_state(cumulative_pnl=-0.02, daily_pnl=-0.01)
        cum, daily = mgr.load_risk_state()
        assert cum == pytest.approx(-0.02)
        assert daily == pytest.approx(-0.01)

    def test_load_risk_state_defaults(self):
        db = _make_db()
        mgr = StateManager(db)
        cum, daily = mgr.load_risk_state()
        assert cum == 0.0
        assert daily == 0.0


class TestLastTradeTimePersistence:
    def test_save_and_load_last_trade_time(self):
        db = _make_db()
        mgr = StateManager(db)
        ts = datetime(2026, 4, 15, 14, 30, 0)
        mgr.save_last_trade_time(ts)
        loaded = mgr.load_last_trade_time()
        assert loaded == ts

    def test_save_none_clears(self):
        db = _make_db()
        mgr = StateManager(db)
        mgr.save_last_trade_time(datetime(2026, 4, 15, 14, 30))
        mgr.save_last_trade_time(None)
        loaded = mgr.load_last_trade_time()
        assert loaded is None

    def test_load_when_none_saved(self):
        db = _make_db()
        mgr = StateManager(db)
        loaded = mgr.load_last_trade_time()
        assert loaded is None


class TestHaltFlagPersistence:
    def test_round_trip_all_flags(self):
        db = _make_db()
        mgr = StateManager(db)
        mgr.save_halt_flags(
            paused=True, killed=True, fetch_circuit_tripped=True, manual_pause=True,
        )
        assert mgr.load_halt_flags() == (True, True, True, True)

    def test_defaults_when_missing(self):
        db = _make_db()
        mgr = StateManager(db)
        assert mgr.load_halt_flags() == (False, False, False, False)

    def test_mixed_flags_persist_independently(self):
        db = _make_db()
        mgr = StateManager(db)
        mgr.save_halt_flags(paused=True, killed=False, fetch_circuit_tripped=True)
        assert mgr.load_halt_flags() == (True, False, True, False)
        mgr.save_halt_flags(paused=False, killed=False, fetch_circuit_tripped=False)
        assert mgr.load_halt_flags() == (False, False, False, False)

    def test_manual_pause_flag_persists(self):
        db = _make_db()
        mgr = StateManager(db)
        mgr.save_halt_flags(
            paused=True, killed=False, fetch_circuit_tripped=False, manual_pause=True,
        )
        paused, killed, fetch, manual = mgr.load_halt_flags()
        assert paused and manual
        assert not killed and not fetch
