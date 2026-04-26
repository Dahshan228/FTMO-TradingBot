"""FTMOStateStore — persist FTMO compliance state to SQLite."""
from __future__ import annotations

import pytest

from src.data.database import Database
from src.risk.ftmo_compliance import FTMOCompliance, FTMOStateStore


@pytest.fixture
def db(tmp_path):
    d = Database(str(tmp_path / "test.db"))
    d.create_tables()
    return d


def test_save_and_load_prev_day_close(db):
    store = FTMOStateStore(db, provider="mt5")
    store.save_prev_day_close(98_500.0)
    assert store.load_prev_day_close() == 98_500.0


def test_load_returns_none_when_unset(db):
    store = FTMOStateStore(db, provider="mt5")
    assert store.load_prev_day_close() is None


def test_save_and_load_daily_pnl_history(db):
    store = FTMOStateStore(db, provider="mt5")
    history = [("2026-04-22", 250.0), ("2026-04-23", -100.0), ("2026-04-24", 800.0)]
    store.save_daily_pnl_history(history)
    loaded = store.load_daily_pnl_history()
    assert loaded == history


def test_state_isolated_per_provider(db):
    s_mt5 = FTMOStateStore(db, provider="mt5")
    s_alpaca = FTMOStateStore(db, provider="alpaca")
    s_mt5.save_prev_day_close(98_500.0)
    assert s_alpaca.load_prev_day_close() is None


def test_compliance_loads_state_on_init(db):
    store = FTMOStateStore(db, provider="mt5")
    store.save_prev_day_close(105_000.0)

    fc = FTMOCompliance.from_store(
        initial_balance=100_000.0, profit_target_pct=0.10, store=store,
    )
    assert fc.daily_loss_baseline == 105_000.0
