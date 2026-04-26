"""Stop state must round-trip through save/load with all fields preserved.

Regression test: an earlier migration to a flat table silently dropped
trailing_active / highest_price / partial_taken etc. — losing trailing-stop
high-water marks across restarts.
"""
from __future__ import annotations

from datetime import datetime, timezone

import pytest

from src.broker.state import StateManager
from src.data.database import Database
from src.execution.engine import Position
from src.execution.stops import StopState


@pytest.fixture
def db(tmp_path):
    d = Database(str(tmp_path / "test.db"))
    d.create_tables()
    return d


def test_full_stop_state_round_trips(db):
    sm = StateManager(db, provider="mt5")

    # Build a StopState with non-default values for every field
    stop = StopState(
        side="long",
        entry_price=400.0,
        entry_bar=10,
        stop_loss_price=397.0,
        take_profit_price=406.0,
        trailing_stop_pct=0.03,
        trailing_active=False,
        trailing_stop_price=0.0,
        highest_price=400.0,
        lowest_price=400.0,
        partial_profit_pct=0.5,
        partial_profit_threshold=0.02,
        partial_taken=False,
        time_stop_bars=5,
    )
    # Mutate runtime fields to non-defaults
    stop.trailing_active = True
    stop.highest_price = 405.5
    stop.partial_taken = True
    stop.trailing_stop_price = 402.0

    pos = Position(
        side="long",
        entry_price=400.0,
        entry_bar=10,
        entry_time=datetime(2026, 4, 25, 14, 30, tzinfo=timezone.utc),
        size=0.05,
        stop_state=stop,
        qty=0.10,
        broker_ref="ticket-123",
    )
    sm.save_position(pos)

    loaded = sm.load_position()
    assert loaded is not None
    assert loaded.stop_state.trailing_active is True
    assert loaded.stop_state.highest_price == pytest.approx(405.5)
    assert loaded.stop_state.partial_taken is True
    assert loaded.stop_state.trailing_stop_price == pytest.approx(402.0)
    assert loaded.stop_state.stop_loss_price == pytest.approx(397.0)
    assert loaded.stop_state.take_profit_price == pytest.approx(406.0)
    # Verify all other fields survive round-trip
    assert loaded.stop_state.side == "long"
    assert loaded.stop_state.entry_price == pytest.approx(400.0)
    assert loaded.stop_state.entry_bar == 10
    assert loaded.stop_state.trailing_stop_pct == pytest.approx(0.03)
    assert loaded.stop_state.lowest_price == pytest.approx(400.0)
    assert loaded.stop_state.partial_profit_pct == pytest.approx(0.5)
    assert loaded.stop_state.partial_profit_threshold == pytest.approx(0.02)
    assert loaded.stop_state.time_stop_bars == 5
    # Position metadata also survives
    assert loaded.broker_ref == "ticket-123"
    assert loaded.qty == pytest.approx(0.10)


def test_legacy_position_without_stop_state_json_still_loads(db):
    """A row written before this fix has stop_state_json=NULL. Load should
    fall back to reconstructing the 3 columnar fields and accept defaults
    for the rest, NOT raise."""
    with db.get_connection() as conn:
        cursor = conn.cursor()
        cursor.execute("PRAGMA table_info(positions)")
        cols = [row[1] for row in cursor.fetchall()]
        # Build INSERT excluding stop_state_json (simulate legacy row)
        insert_cols = [c for c in cols if c not in ("id", "stop_state_json")]
        placeholders = ",".join(["?"] * len(insert_cols))
        cols_csv = ",".join(insert_cols)
        defaults = {
            "side": "long", "entry_price": 400.0, "entry_bar": 0,
            "entry_time": "2026-04-25T14:30:00+00:00", "size": 0.05,
            "qty": 10, "sl_price": 397.0, "tp_price": 406.0, "atr": 2.0,
            "broker_ref": None, "provider": "alpaca",
        }
        values = [defaults.get(c) for c in insert_cols]
        cursor.execute(
            f"INSERT INTO positions ({cols_csv}) VALUES ({placeholders})",
            values,
        )
        conn.commit()

    sm = StateManager(db, provider="alpaca")
    loaded = sm.load_position()
    assert loaded is not None
    assert loaded.stop_state.stop_loss_price == pytest.approx(397.0)
    assert loaded.stop_state.take_profit_price == pytest.approx(406.0)
    # Defaults for the missing fields — don't raise
    assert loaded.stop_state.trailing_active is False
