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
        # Legacy rows written before the qty field was added stored qty=0
        # or NULL — load must default to 0 so reconcile falls back to the
        # equity formula instead of crashing.
        db = _make_db()
        mgr = StateManager(db)
        pos = _make_position()
        mgr.save_position(pos)
        # Simulate a legacy row by zeroing out qty directly in the DB.
        with db.get_connection() as conn:
            conn.execute("UPDATE positions SET qty = 0")
            conn.commit()
        loaded = mgr.load_position()
        assert loaded is not None
        assert loaded.qty == 0


class TestSavePositionAtomicity:
    """save_position's DELETE + INSERT must be transactional.

    The Database connection runs in autocommit mode (isolation_level=None),
    so a bare DELETE followed by INSERT is two independent committed
    statements. A crash (or any exception) between the two leaves the
    positions table empty even though a real broker position is still open
    — invisible to load_position on restart.

    The fix wraps DELETE+INSERT in an explicit BEGIN IMMEDIATE / COMMIT
    (with ROLLBACK on exception), matching the pattern used in
    set_state_many and Database.insert_bars.
    """

    def test_exception_between_delete_and_insert_rolls_back(self):
        """If the INSERT raises, the prior position row must remain intact.

        Without an explicit transaction, the DELETE auto-commits and the
        old row is lost forever — the bot wakes up on restart thinking it
        has no position while MT5 still shows one open.
        """
        db = _make_db()
        mgr = StateManager(db)

        # Persist an initial position.
        original = _make_position()
        mgr.save_position(original)
        assert mgr.load_position() is not None

        # Now attempt to overwrite with a new position, but force the INSERT
        # to fail. We monkey-patch cursor.execute so BEGIN and DELETE run
        # normally but the INSERT raises. ROLLBACK must still be executable
        # on the cursor (it's part of save_position's exception handler).
        real_get_connection = db.get_connection

        class _FailingCursor:
            def __init__(self, real_cursor):
                self._real = real_cursor

            def execute(self, sql, *args, **kwargs):
                sql_upper = sql.strip().upper()
                if sql_upper.startswith("INSERT"):
                    raise RuntimeError("simulated crash mid-INSERT")
                return self._real.execute(sql, *args, **kwargs)

        class _WrappingConn:
            def __init__(self, real_conn):
                self._real = real_conn

            def cursor(self):
                return _FailingCursor(self._real.cursor())

            def __enter__(self):
                return self

            def __exit__(self, *args):
                return False

            def __getattr__(self, name):
                return getattr(self._real, name)

        db.get_connection = lambda: _WrappingConn(real_get_connection())

        new_position = _make_position()
        new_position.entry_price = 999.99  # distinguishable from original
        with pytest.raises(RuntimeError, match="simulated crash"):
            mgr.save_position(new_position)

        # Restore real connection accessor and verify the ORIGINAL row
        # survived: the DELETE must have rolled back.
        db.get_connection = real_get_connection
        loaded = mgr.load_position()
        assert loaded is not None, (
            "save_position is not atomic: DELETE committed before INSERT failed, "
            "leaving the positions table empty after a mid-batch crash."
        )
        assert loaded.entry_price == original.entry_price, (
            "Expected the original position row to survive the failed write."
        )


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
        without error and default both new fields to 0.0.

        Since provider scoping was added, risk state keys are prefixed with the
        provider name (e.g. ``"alpaca:risk_cumulative_pnl"``). A legacy DB that
        only has the first two fields (no unrealized/peak) must still load the
        two present fields and default the missing ones to 0.0.
        """
        db = _make_db()
        mgr = StateManager(db)
        # Simulate legacy write: only the original two fields present,
        # with the provider prefix that the current implementation uses.
        db.set_state_many({
            "alpaca:risk_cumulative_pnl": "-0.04",
            "alpaca:risk_daily_pnl": "-0.01",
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
        not separate set_state calls. All four fields must be present (keys are
        provider-prefixed since provider scoping was added)."""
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
        # Keys are provider-prefixed (default provider="alpaca").
        assert batch_calls[0]["alpaca:risk_cumulative_pnl"] == "-0.05"
        assert batch_calls[0]["alpaca:risk_daily_pnl"] == "-0.02"
        assert batch_calls[0]["alpaca:risk_unrealized_pnl"] == "-0.01"
        assert batch_calls[0]["alpaca:risk_peak_cumulative_pnl"] == "0.03"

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
        # Keys are provider-prefixed.
        assert batch_calls[0]["alpaca:halt_paused"] == "1"
        assert batch_calls[0]["alpaca:halt_fetch_circuit"] == "1"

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
        # Keys are provider-prefixed.
        assert "alpaca:cb_stop_loss_times" in batch_calls[0]
        assert "alpaca:cb_cooldown_until" in batch_calls[0]
