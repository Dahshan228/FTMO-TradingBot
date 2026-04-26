"""dashboard_data.load_ftmo_progress — pure data function for FTMO panel."""
from __future__ import annotations

import pytest

from src.broker.dashboard_data import load_ftmo_progress
from src.data.database import Database
from src.risk.ftmo_compliance import FTMOStateStore


@pytest.fixture
def db(tmp_path):
    d = Database(str(tmp_path / "test.db"))
    d.create_tables()
    return d


def test_load_ftmo_progress_with_no_state(db):
    progress = load_ftmo_progress(
        db=db, provider="mt5", current_equity=100_000.0,
        initial_balance=100_000.0, profit_target_pct=0.10,
    )
    assert progress["daily_loss_baseline"] == 100_000.0
    # 5% below 100k = 95k floor; distance = (100k - 95k) / 100k = 0.05
    assert progress["distance_to_daily_loss_pct"] == pytest.approx(0.05, rel=1e-3)


def test_load_ftmo_progress_with_winning_streak(db):
    store = FTMOStateStore(db, provider="mt5")
    store.save_prev_day_close(108_000.0)

    progress = load_ftmo_progress(
        db=db, provider="mt5", current_equity=110_000.0,
        initial_balance=100_000.0, profit_target_pct=0.10,
    )
    assert progress["daily_loss_baseline"] == 108_000.0
    # Profit target = 10% of 100k = 10k; current profit = 110k - 100k = 10k; ratio = 1.0
    assert progress["profit_to_target_pct"] == pytest.approx(1.0, rel=1e-3)
