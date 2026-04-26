"""Dashboard must not display a phantom position from stale pre-migration KV state."""
from __future__ import annotations

import json

import pytest

from src.broker.dashboard_data import open_position_summary
from src.data.database import Database


@pytest.fixture
def db(tmp_path):
    d = Database(str(tmp_path / "test.db"))
    d.create_tables()
    return d


def test_no_phantom_position_when_positions_table_empty_but_legacy_kv_present(db):
    # Simulate a pre-migration DB by writing a stale 'open_position' KV entry
    db.set_state("open_position", json.dumps({
        "side": "long", "entry_price": 400.0, "entry_bar": 0,
        "entry_time": "2026-04-25T14:30:00+00:00", "size": 0.05, "qty": 10,
        "stop_loss_price": 397.0, "take_profit_price": 406.0,
    }))

    # New positions table exists (create_tables was called) but is empty for "alpaca".
    summary = open_position_summary(db, provider="alpaca")
    assert summary is None, "Should not surface phantom position from legacy KV"
