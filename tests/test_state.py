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

    def test_qty_round_trips(self):
        # qty drives reconcile_startup's MTM-insensitive path; must survive
        # save/load cleanly.
        db = _make_db()
        mgr = StateManager(db)
        pos = _make_position()
        pos.qty = 17
        mgr.save_position(pos)
        loaded = mgr.load_position()
        assert loaded is not None
        assert loaded.qty == 17

    def test_qty_defaults_to_zero_for_legacy_rows(self):
        # Legacy rows written before the qty field was added have no "qty"
        # key — load must default to 0 so reconcile falls back to the equity
        # formula instead of crashing.
        import json
        db = _make_db()
        mgr = StateManager(db)
        pos = _make_position()
        mgr.save_position(pos)
        # Strip qty from the persisted JSON to simulate a legacy row.
        raw = db.get_state("open_position")
        data = json.loads(raw)
        data.pop("qty", None)
        db.set_state("open_position", json.dumps(data))
        loaded = mgr.load_position()
        assert loaded is not None
        assert loaded.qty == 0


class TestRiskStatePersistence:
    def test_save_and_load_risk_state(self):
        db = _make_db()
        mgr = StateManager(db)
        mgr.save_risk_state(cumulative_pnl=-0.02, daily_pnl=-0.01)
        cum, daily, unreal, peak = mgr.load_risk_state()
        assert cum == pytest.approx(-0.02)
        assert daily == pytest.approx(-0.01)
        # defaults when not supplied
        assert unreal == pytest.approx(0.0)
        assert peak == pytest.approx(0.0)

    def test_load_risk_state_defaults(self):
        db = _make_db()
        mgr = StateManager(db)
        cum, daily, unreal, peak = mgr.load_risk_state()
        assert cum == 0.0
        assert daily == 0.0
        assert unreal == 0.0
        assert peak == 0.0

    def test_all_four_values_round_trip(self):
        """unrealized_pnl and peak_cumulative_pnl must survive save/load."""
        db = _make_db()
        mgr = StateManager(db)
        mgr.save_risk_state(
            cumulative_pnl=0.05,
            daily_pnl=0.02,
            unrealized_pnl=-0.03,
            peak_cumulative_pnl=0.08,
        )
        cum, daily, unreal, peak = mgr.load_risk_state()
        assert cum == pytest.approx(0.05)
        assert daily == pytest.approx(0.02)
        assert unreal == pytest.approx(-0.03)
        assert peak == pytest.approx(0.08)

    def test_legacy_db_missing_new_fields_defaults_to_zero(self):
        """Databases written before unrealized/peak fields were added must load
        without error and default both new fields to 0.0."""
        db = _make_db()
        mgr = StateManager(db)
        # Simulate legacy write: only the original two fields present.
        db.set_state_many({
            "risk_cumulative_pnl": "-0.04",
            "risk_daily_pnl": "-0.01",
        })
        cum, daily, unreal, peak = mgr.load_risk_state()
        assert cum == pytest.approx(-0.04)
        assert daily == pytest.approx(-0.01)
        assert unreal == pytest.approx(0.0)
        assert peak == pytest.approx(0.0)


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


class TestAtomicMultiKeyWrites:
    """Multi-key state writes (save_risk_state, save_halt_flags, save_circuit_breaker)
    must be transactional. A crash mid-batch shouldn't leave half-written state."""

    def test_set_state_many_writes_all_keys(self):
        db = _make_db()
        db.set_state_many({"a": "1", "b": "2", "c": "3"})
        assert db.get_state("a") == "1"
        assert db.get_state("b") == "2"
        assert db.get_state("c") == "3"

    def test_set_state_many_rolls_back_on_failure(self):
        """If any write fails, no key is persisted."""
        db = _make_db()
        db.set_state("existing", "before")
        # Force a failure inside the batch by passing a non-string value that
        # SQLite can't bind. The pre-existing key must remain untouched, and
        # the partial new keys must not be visible.
        with pytest.raises(Exception):
            db.set_state_many({
                "new_a": "1",
                "new_b": object(),  # cannot bind
                "new_c": "3",
            })
        assert db.get_state("existing") == "before"
        assert db.get_state("new_a") is None
        assert db.get_state("new_c") is None

    def test_save_risk_state_uses_set_state_many(self):
        """Multi-key writes must go through set_state_many (single transaction),
        not separate set_state calls. All four fields must be present."""
        db = _make_db()
        mgr = StateManager(db)
        single_calls = []
        batch_calls = []
        db.set_state = lambda k, v: single_calls.append((k, v))
        db.set_state_many = lambda d: batch_calls.append(dict(d))
        mgr.save_risk_state(
            cumulative_pnl=-0.05,
            daily_pnl=-0.02,
            unrealized_pnl=-0.01,
            peak_cumulative_pnl=0.03,
        )
        assert single_calls == [], f"expected batched write, got {single_calls}"
        assert len(batch_calls) == 1
        assert batch_calls[0]["risk_cumulative_pnl"] == "-0.05"
        assert batch_calls[0]["risk_daily_pnl"] == "-0.02"
        assert batch_calls[0]["risk_unrealized_pnl"] == "-0.01"
        assert batch_calls[0]["risk_peak_cumulative_pnl"] == "0.03"

    def test_save_halt_flags_uses_set_state_many(self):
        db = _make_db()
        mgr = StateManager(db)
        single_calls = []
        batch_calls = []
        db.set_state = lambda k, v: single_calls.append((k, v))
        db.set_state_many = lambda d: batch_calls.append(dict(d))
        mgr.save_halt_flags(
            paused=True, killed=False, fetch_circuit_tripped=True, manual_pause=False,
        )
        assert single_calls == []
        assert len(batch_calls) == 1
        assert batch_calls[0]["halt_paused"] == "1"
        assert batch_calls[0]["halt_fetch_circuit"] == "1"

    def test_save_circuit_breaker_uses_set_state_many(self):
        db = _make_db()
        mgr = StateManager(db)
        single_calls = []
        batch_calls = []
        db.set_state = lambda k, v: single_calls.append((k, v))
        db.set_state_many = lambda d: batch_calls.append(dict(d))
        mgr.save_circuit_breaker(
            stop_loss_times=[datetime(2026, 4, 23, 10, 0)],
            cooldown_until=datetime(2026, 4, 23, 11, 0),
        )
        assert single_calls == []
        assert len(batch_calls) == 1
        assert "cb_stop_loss_times" in batch_calls[0]
        assert "cb_cooldown_until" in batch_calls[0]
