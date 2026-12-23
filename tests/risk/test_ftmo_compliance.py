"""FTMOCompliance — daily / overall / consistency rule logic."""
from __future__ import annotations

import json
import sqlite3
import tempfile
from pathlib import Path

import pytest

from src.risk.ftmo_compliance import FTMOCompliance


def test_daily_limit_default_baseline_is_initial():
    fc = FTMOCompliance(initial_balance=100_000.0, profit_target_pct=0.10)
    # No day-start balance yet — baseline = initial_balance.
    assert fc.daily_loss_baseline == 100_000.0
    # FTMO floor = baseline - 5% of INITIAL = 100k - 5k = 95k. 1-cent buffer.
    assert fc.check_daily_limit(equity=95_001.0) is True
    assert fc.check_daily_limit(equity=94_999.0) is False
    assert fc.check_daily_limit(equity=95_000.005) is False
    assert fc.check_daily_limit(equity=95_000.01) is False   # exactly at buffer boundary


def test_daily_limit_is_5pct_of_initial_not_of_baseline_when_in_profit():
    """FTMO Swing: daily floor = day-start balance - 5% of INITIAL capital
    (a fixed $ amount), NOT 5% of the (higher) day-start balance. Getting this
    wrong is the dangerous direction — it lets the account drop PAST FTMO's
    real floor when in profit. (Audit 2026-06-02.)
    """
    fc = FTMOCompliance(initial_balance=100_000.0, profit_target_pct=0.10)
    fc.update_daily_baseline(day_start_balance=105_000.0)
    assert fc.daily_loss_baseline == 105_000.0
    # FTMO floor = 105k - 5%*100k = 100,000  (NOT 105k*0.95 = 99,750).
    assert fc.check_daily_limit(equity=100_001.0) is True
    assert fc.check_daily_limit(equity=99_999.0) is False
    # The old buggy floor (99,750) would have PASSED 99,999 — that's the breach.


def test_daily_baseline_tracks_actual_balance_no_clamp_to_initial():
    """FTMO references the actual day-start balance, even below initial — it does
    NOT clamp to initial. (The old max(prev, initial) clamp was over-strict when
    down; the overall 10% floor is the real backstop in drawdown.)
    """
    fc = FTMOCompliance(initial_balance=100_000.0, profit_target_pct=0.10)
    fc.update_daily_baseline(day_start_balance=98_000.0)
    assert fc.daily_loss_baseline == 98_000.0
    # Floor = 98k - 5%*100k = 93k.
    assert fc.check_daily_limit(equity=93_001.0) is True
    assert fc.check_daily_limit(equity=92_999.0) is False


def test_overall_limit_always_against_initial_balance():
    fc = FTMOCompliance(initial_balance=100_000.0, profit_target_pct=0.10)
    # 10% drawdown from initial = $90k floor
    assert fc.check_overall_limit(equity=90_001.0) is True
    assert fc.check_overall_limit(equity=89_999.0) is False
    # Even after a winning streak, the overall limit doesn't move up
    fc.update_daily_baseline(day_start_balance=130_000.0)
    assert fc.check_overall_limit(equity=89_999.0) is False


def test_consistency_rule_warns_only():
    """The consistency rule never blocks; it only reports a violation."""
    fc = FTMOCompliance(initial_balance=100_000.0, profit_target_pct=0.10)
    # Total profit = $4000; today made $2500 (62.5%) — violates the 50% rule
    assert fc.check_consistency(today_pnl=2_500.0, total_profit=4_000.0) is False
    # Today made $1500 (37.5%) — OK
    assert fc.check_consistency(today_pnl=1_500.0, total_profit=4_000.0) is True
    # No total profit yet — vacuously true (avoids div-by-zero)
    assert fc.check_consistency(today_pnl=0.0, total_profit=0.0) is True


def test_progress_reports_distance_to_targets():
    fc = FTMOCompliance(initial_balance=100_000.0, profit_target_pct=0.10)
    fc.update_daily_baseline(day_start_balance=103_000.0)

    progress = fc.progress(equity=102_500.0)
    # FTMO daily floor = day-start balance - 5% of INITIAL = 103_000 - 5_000 = 98_000.
    # Distance denominators are initial_balance for BOTH daily and overall, so the
    # identity drawdown + headroom == FTMO limit (5% / 10%) holds exactly.
    assert progress["daily_loss_floor"] == pytest.approx(98_000.0, rel=1e-6)
    assert progress["distance_to_daily_loss_pct"] == pytest.approx(
        (102_500.0 - 98_000.0) / 100_000.0, rel=1e-6
    )
    assert progress["distance_to_overall_loss_pct"] == pytest.approx(
        (102_500.0 - 100_000.0 * 0.90) / 100_000.0, rel=1e-6
    )
    assert progress["profit_to_target_pct"] == pytest.approx(
        (102_500.0 - 100_000.0) / (100_000.0 * 0.10), rel=1e-6
    )


# ---------------------------------------------------------------------------
# H2 — Consistency tracking: FTMOStateStore round-trips + load_ftmo_progress
# ---------------------------------------------------------------------------

def _make_test_db(tmp_path: Path):
    """Return a minimal Database with ftmo_state table for store tests."""
    from src.data.database import Database
    db = Database(str(tmp_path / "test.db"))
    db.create_tables()
    return db


def test_ftmo_state_store_daily_pnl_history_round_trips(tmp_path):
    """FTMOStateStore must persist and reload the daily PnL history correctly."""
    from src.risk.ftmo_compliance import FTMOStateStore
    db = _make_test_db(tmp_path)
    store = FTMOStateStore(db, provider="mt5")

    # Initially empty.
    assert store.load_daily_pnl_history() == []

    # Save a two-day history.
    history = [("2026-04-24", 500.0), ("2026-04-25", 300.0)]
    store.save_daily_pnl_history(history)

    loaded = store.load_daily_pnl_history()
    loaded_dict = dict(loaded)
    assert loaded_dict["2026-04-24"] == pytest.approx(500.0)
    assert loaded_dict["2026-04-25"] == pytest.approx(300.0)


def test_load_ftmo_progress_surfaces_consistency_status(tmp_path):
    """load_ftmo_progress must compute consistency fields from daily history."""
    from src.data.database import Database
    from src.risk.ftmo_compliance import FTMOStateStore
    from src.broker.dashboard_data import load_ftmo_progress

    db = _make_test_db(tmp_path)
    store = FTMOStateStore(db, provider="mt5")

    # Day 1: $1000, day 2: $600 (60% of $1600 total — violates 50% rule)
    from datetime import date
    today = date.today().isoformat()
    yesterday = "2026-04-24"
    store.save_daily_pnl_history([(yesterday, 1000.0), (today, 600.0)])

    progress = load_ftmo_progress(
        db=db,
        provider="mt5",
        current_equity=101_600.0,
        initial_balance=100_000.0,
        profit_target_pct=0.10,
    )

    assert "today_realized_pnl" in progress
    assert "total_profit" in progress
    assert "largest_day_pct_of_total" in progress
    assert "consistency_violation" in progress
    assert progress["total_profit"] == pytest.approx(1600.0)
    assert progress["today_realized_pnl"] == pytest.approx(600.0)
    # largest_day_pct_of_total: $1000 / $1600 = 62.5%
    assert progress["largest_day_pct_of_total"] == pytest.approx(1000.0 / 1600.0)
    # today (600) > 50% of 1600 (800) is False, so no violation on today alone.
    # But the check uses today_realized_pnl vs total_profit:
    # 600 > 0.5 * 1600 = 800? No. So consistency_violation should be False.
    assert progress["consistency_violation"] is False


def test_load_ftmo_progress_consistency_violation_flagged(tmp_path):
    """When today's PnL exceeds 50% of total, consistency_violation must be True."""
    from src.data.database import Database
    from src.risk.ftmo_compliance import FTMOStateStore
    from src.broker.dashboard_data import load_ftmo_progress

    db = _make_test_db(tmp_path)
    store = FTMOStateStore(db, provider="mt5")

    from datetime import date
    today = date.today().isoformat()
    # Total $1000, today $600 -> 600/1000 = 60% > 50%.
    store.save_daily_pnl_history([("2026-04-24", 400.0), (today, 600.0)])

    progress = load_ftmo_progress(
        db=db,
        provider="mt5",
        current_equity=101_000.0,
        initial_balance=100_000.0,
        profit_target_pct=0.10,
    )

    assert progress["consistency_violation"] is True
    assert progress["today_realized_pnl"] == pytest.approx(600.0)
    assert progress["total_profit"] == pytest.approx(1000.0)


# ---------------------------------------------------------------------------
# Fix 4 — from_store staleness guard on prev_day_close_equity
# ---------------------------------------------------------------------------


def _backdate_prev_day_close(db, provider: str, hours: float) -> None:
    """Force the persisted prev_day_close_equity row's updated_at into the past."""
    from datetime import datetime, timedelta, timezone
    past = (datetime.now(timezone.utc) - timedelta(hours=hours)).isoformat()
    with db.get_connection() as conn:
        conn.execute(
            "UPDATE ftmo_state SET updated_at = ? "
            "WHERE provider = ? AND key = ?",
            (past, provider, "prev_day_close_equity"),
        )
        conn.commit()


def test_from_store_ignores_stale_prev_day_close(tmp_path, caplog):
    """A prev_day_close older than max_age_hours falls back to initial_balance.

    A multi-day process outage must not rehydrate a stale "yesterday close"
    that locks the daily-loss floor to a number unrelated to today's reality.
    """
    import logging

    from src.risk.ftmo_compliance import FTMOCompliance, FTMOStateStore

    db = _make_test_db(tmp_path)
    store = FTMOStateStore(db, provider="mt5")
    store.save_prev_day_close(108_500.0)
    _backdate_prev_day_close(db, "mt5", hours=72)  # 3 days old

    with caplog.at_level(logging.WARNING, logger="src.risk.ftmo_compliance"):
        fc = FTMOCompliance.from_store(
            initial_balance=100_000.0,
            profit_target_pct=0.10,
            store=store,
        )

    # Stale value ignored: baseline reverts to initial_balance.
    assert fc.daily_loss_baseline == 100_000.0
    # Warning must mention staleness.
    stale_warnings = [
        rec for rec in caplog.records
        if rec.levelno == logging.WARNING and "stale" in rec.getMessage().lower()
    ]
    assert stale_warnings, "expected a staleness warning on rehydration"


def test_from_store_uses_fresh_prev_day_close(tmp_path):
    """A fresh prev_day_close (newer than max_age_hours) is used normally."""
    from src.risk.ftmo_compliance import FTMOCompliance, FTMOStateStore

    db = _make_test_db(tmp_path)
    store = FTMOStateStore(db, provider="mt5")
    store.save_prev_day_close(108_500.0)

    fc = FTMOCompliance.from_store(
        initial_balance=100_000.0,
        profit_target_pct=0.10,
        store=store,
    )
    assert fc.daily_loss_baseline == 108_500.0


def test_from_store_respects_custom_max_age_hours(tmp_path):
    """The max_age_hours parameter is honored when overridden."""
    from src.risk.ftmo_compliance import FTMOCompliance, FTMOStateStore

    db = _make_test_db(tmp_path)
    store = FTMOStateStore(db, provider="mt5")
    store.save_prev_day_close(108_500.0)
    _backdate_prev_day_close(db, "mt5", hours=5)  # 5 hours old

    # Default 26h would keep this; explicit 4h must reject it.
    fc = FTMOCompliance.from_store(
        initial_balance=100_000.0,
        profit_target_pct=0.10,
        store=store,
        max_age_hours=4,
    )
    assert fc.daily_loss_baseline == 100_000.0


def test_from_store_handles_missing_age_metadata(tmp_path):
    """Rows with no recoverable age still rehydrate without crashing.

    If the helper can't determine age (None), we treat the value as fresh
    rather than dropping it. This matches the pre-fix behavior for stores
    that don't carry timestamps.
    """
    from src.risk.ftmo_compliance import FTMOCompliance, FTMOStateStore

    db = _make_test_db(tmp_path)
    store = FTMOStateStore(db, provider="mt5")
    store.save_prev_day_close(108_500.0)
    # Corrupt the updated_at to an unparseable string.
    with db.get_connection() as conn:
        conn.execute(
            "UPDATE ftmo_state SET updated_at = ? "
            "WHERE provider = ? AND key = ?",
            ("not-a-timestamp", "mt5", "prev_day_close_equity"),
        )
        conn.commit()

    fc = FTMOCompliance.from_store(
        initial_balance=100_000.0,
        profit_target_pct=0.10,
        store=store,
    )
    # Age unknown -> use the value (don't blindly discard).
    assert fc.daily_loss_baseline == 108_500.0


def test_three_percent_daily_limit_trips_before_five():
    fc = FTMOCompliance(initial_balance=100_000.0, profit_target_pct=0.10,
                        daily_loss_pct=0.03)
    assert fc.check_daily_limit(97_001.0)
    assert not fc.check_daily_limit(96_999.0)


@pytest.mark.parametrize("bad", [5, 3.0, 0, -0.05])
def test_daily_loss_typed_as_percent_is_rejected(bad):
    """5 instead of 0.05 would silently switch the daily gate off."""
    with pytest.raises(ValueError, match="daily_loss_pct"):
        FTMOCompliance(initial_balance=100_000.0, profit_target_pct=0.10,
                       daily_loss_pct=bad)


@pytest.mark.parametrize("module", ["main", "btc_main", "forex_main"])
def test_every_bot_reads_daily_loss_from_settings(module):
    import inspect
    import importlib
    src = inspect.getsource(importlib.import_module(f"src.broker.{module}"))
    assert 'daily_loss_pct=float(mt5_cfg.get("daily_loss_pct"' in src
