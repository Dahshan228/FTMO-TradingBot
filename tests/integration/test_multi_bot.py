from __future__ import annotations

"""M3: Multi-bot integration smoke test.

Exercises concurrent SQLite writes, shared state table, and combined exposure
check — the cross-bot interaction surface that has zero coverage in unit tests.

Marked ``pytest.mark.integration`` so CI can optionally skip heavy tests,
but the test itself is fast (no real broker, no real MT5, in-memory or tmp DB).
"""

import threading
import time
from datetime import datetime, timezone
from unittest.mock import MagicMock

import pytest


pytestmark = pytest.mark.integration


def _make_config(db_path: str) -> dict:
    return {
        "broker": {
            "provider": "mt5",
            "mt5": {
                "symbol": "US500.sim",
                "timeframe": "M15",
                "challenge_initial_balance": 100_000,
                "profit_target_pct": 0.10,
            },
            "btc": {
                "symbol": "BTCUSD.sim",
                "timeframe": "D1",
                "position_size_pct": 0.10,
                "atr_stop_mult": 3.0,
                "fast_ma_window": 50,
                "slow_ma_window": 200,
                "signal_check_hour_utc": 0,
                "signal_check_minute_utc": 15,
                "monitoring_interval_min": 5,
                "inner_kill_pct": 0.04,
            },
        },
        "data": {"db_path": db_path},
        "risk": {
            "daily_loss_limit_pct": 0.03,
            "kill_switch_pct": 0.06,
            "combined_exposure_cap_pct": 0.40,
        },
    }


def _make_btc_runner(db_path: str, price: float = 50_000.0):
    from src.broker.mock_mt5_adapter import MockMT5Adapter
    from src.broker.state import StateManager
    from src.data.database import Database
    from src.strategies.btc_runner import BTCTrendRunner

    db = Database(db_path)
    db.create_tables()
    state = StateManager(db, provider="mt5_btc")
    broker = MockMT5Adapter(
        symbol="BTCUSD.sim",
        initial_equity=100_000.0,
        price=price,
        volume_min=0.01,
        volume_step=0.01,
        contract_size_per_lot=1.0,
    )
    config = _make_config(db_path)
    return BTCTrendRunner(
        config=config,
        broker=broker,
        state_manager=state,
        notifier=MagicMock(),
    )


# ---------------------------------------------------------------------------
# SQLite coexistence: two bots can write to the same DB without collisions
# ---------------------------------------------------------------------------


def test_both_bots_state_rows_coexist(tmp_path):
    """BTC bot KV writes and equity bot KV writes live under different keys."""
    from src.data.database import Database

    db_path = str(tmp_path / "shared.db")
    db = Database(db_path)
    db.create_tables()

    # Equity bot state (use db.set_state with full provider-prefixed key).
    db.set_state("mt5:risk_daily_pnl", "-0.005")

    # BTC bot state.
    db.set_state("mt5_btc:risk_daily_pnl", "-0.010")

    # Both keys coexist; neither overwrites the other.
    assert db.get_state("mt5:risk_daily_pnl") == "-0.005"
    assert db.get_state("mt5_btc:risk_daily_pnl") == "-0.010"


def test_btc_runner_persists_without_overwriting_equity_state(tmp_path):
    """BTCTrendRunner._persist_position does not overwrite equity bot KV keys."""
    from src.broker.state import StateManager
    from src.data.database import Database

    db_path = str(tmp_path / "shared.db")
    db = Database(db_path)
    db.create_tables()

    # Seed equity-bot position key.
    db.set_state("mt5:risk_cumulative_pnl", "0.05")

    runner = _make_btc_runner(db_path, price=50_000.0)
    runner._position = {
        "entry_price": 50_000.0,
        "entry_atr_price": 1_000.0,
        "lots": 0.01,
        "broker_ref": "abc",
        "entry_time": datetime.now(timezone.utc),
        "sl_price": 47_000.0,
    }
    runner._persist_position()

    # Equity bot's key must be untouched.
    assert db.get_state("mt5:risk_cumulative_pnl") == "0.05"
    # BTC bot's position key must be set.
    assert db.get_state("mt5_btc:btc_position") is not None


# ---------------------------------------------------------------------------
# Concurrent write safety: two threads writing simultaneously must not corrupt
# ---------------------------------------------------------------------------


def test_concurrent_state_writes_no_corruption(tmp_path):
    """Two threads each with their own DB connection writing simultaneously must not raise.

    In production each bot process has its own Database instance (its own
    sqlite3 connection). Within one process (integration test), the correct
    pattern is also one Database per thread. SQLite WAL mode allows concurrent
    writes from different connections — the WAL file serialises commits.
    """
    from src.data.database import Database

    db_path = str(tmp_path / "concurrent.db")
    # Create tables once before threads start.
    setup_db = Database(db_path)
    setup_db.create_tables()
    setup_db.close()

    errors: list[Exception] = []
    barrier = threading.Barrier(2)

    def write_equity():
        # Each thread opens its own connection.
        try:
            db = Database(db_path)
            barrier.wait()
            for i in range(20):
                db.set_state("mt5:risk_daily_pnl", str(-i * 0.001))
                time.sleep(0.001)
            db.close()
        except Exception as exc:
            errors.append(exc)

    def write_btc():
        try:
            db = Database(db_path)
            barrier.wait()
            for i in range(20):
                db.set_state("mt5_btc:risk_daily_pnl", str(-i * 0.002))
                time.sleep(0.001)
            db.close()
        except Exception as exc:
            errors.append(exc)

    t1 = threading.Thread(target=write_equity, daemon=True)
    t2 = threading.Thread(target=write_btc, daemon=True)
    t1.start()
    t2.start()
    t1.join(timeout=5)
    t2.join(timeout=5)

    assert errors == [], f"Concurrent writes raised: {errors}"


# ---------------------------------------------------------------------------
# Combined exposure: M3 + H4 integration
# ---------------------------------------------------------------------------


def test_combined_exposure_blocks_btc_entry_when_equity_bot_full(tmp_path):
    """If equity bot holds a large position, BTC entry is blocked by combined cap.

    Equity bot persists its position to the SQL ``positions`` table via
    StateManager.save_position (NOT a KV row).  combined_exposure must read
    from that table, not assume a KV pattern.  This test exercises the
    actual production storage path.
    """
    from src.broker.state import StateManager
    from src.data.database import Database
    from src.execution.engine import Position
    from src.execution.stops import StopState
    from datetime import datetime, timezone

    db_path = str(tmp_path / "exp.db")
    db = Database(db_path)
    db.create_tables()

    # Use the REAL production save path: StateManager(provider="mt5").save_position.
    eq_state = StateManager(db, provider="mt5")
    pos = Position(
        side="long",
        entry_price=5500.0,
        entry_bar=0,
        entry_time=datetime.now(timezone.utc),
        size=0.35,         # equity bot holds 35% of equity
        qty=6.36,
        stop_state=StopState(
            side="long", entry_price=5500.0, entry_bar=0,
            stop_loss_price=5400.0, take_profit_price=5700.0,
            trailing_stop_pct=0.015, trailing_active=False,
            trailing_stop_price=0.0, highest_price=5500.0, lowest_price=5500.0,
            partial_profit_pct=0.5, partial_profit_threshold=0.04,
            partial_taken=False, time_stop_bars=104, atr=50.0,
        ),
        broker_ref="ticket123",
    )
    eq_state.save_position(pos)

    # BTC bot wants to enter 10%.
    from src.risk.combined_exposure import check_combined_exposure
    allowed, combined = check_combined_exposure(
        db=db, equity=100_000.0, this_provider="mt5_btc",
        this_size_pct=0.10, cap_pct=0.40,
    )

    # combined = 0.10 (proposed BTC) + 0.35 (equity bot) = 0.45 > 0.40 cap
    assert not allowed, f"Expected blocked, got allowed=True combined={combined:.4f}"
    assert combined == pytest.approx(0.45)


def test_combined_exposure_allows_entry_when_under_cap(tmp_path):
    """When other bot's position is small, entry is allowed."""
    from src.broker.state import StateManager
    from src.data.database import Database
    from src.execution.engine import Position
    from src.execution.stops import StopState
    from src.risk.combined_exposure import check_combined_exposure
    from datetime import datetime, timezone

    db_path = str(tmp_path / "exp2.db")
    db = Database(db_path)
    db.create_tables()

    eq_state = StateManager(db, provider="mt5")
    pos = Position(
        side="long", entry_price=5500.0, entry_bar=0,
        entry_time=datetime.now(timezone.utc),
        size=0.05,         # tiny position
        qty=0.91,
        stop_state=StopState(
            side="long", entry_price=5500.0, entry_bar=0,
            stop_loss_price=5400.0, take_profit_price=5700.0,
            trailing_stop_pct=0.015, trailing_active=False,
            trailing_stop_price=0.0, highest_price=5500.0, lowest_price=5500.0,
            partial_profit_pct=0.5, partial_profit_threshold=0.04,
            partial_taken=False, time_stop_bars=104, atr=50.0,
        ),
        broker_ref="t",
    )
    eq_state.save_position(pos)

    allowed, combined = check_combined_exposure(
        db=db, equity=100_000.0, this_provider="mt5_btc",
        this_size_pct=0.10, cap_pct=0.40,
    )

    assert allowed, f"Expected allowed but allowed=False combined={combined:.4f}"
    assert combined == pytest.approx(0.15)  # 0.05 (equity) + 0.10 (proposed BTC)
