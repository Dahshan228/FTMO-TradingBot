from __future__ import annotations

"""Tests for BTCTrendRunner.

All tests use MockMT5Adapter (no real MT5 connection) and an in-memory
SQLite database.  APScheduler is never started -- scheduled methods are
called directly to keep tests fast and deterministic.
"""

import json
import tempfile
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import numpy as np
import pandas as pd
import pytest


# ---------------------------------------------------------------------------
# Fixtures and helpers
# ---------------------------------------------------------------------------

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
                "signal_check_minute_utc": 5,
                "monitoring_interval_min": 5,
            },
        },
        "data": {"db_path": db_path},
        "risk": {"daily_loss_limit_pct": 0.03, "kill_switch_pct": 0.06},
    }


def _make_daily_bars(n: int = 250, trend: str = "up") -> pd.DataFrame:
    """Return n daily bars.  trend='up' creates a golden-cross scenario,
    trend='flat' keeps fast < slow (no cross)."""
    np.random.seed(42)
    if trend == "up":
        # Steadily rising price so 50d MA > 200d MA after the slow MA warms up.
        close = 30_000 + np.arange(n) * 50.0 + np.random.randn(n) * 100
    else:
        # Flat / declining price so fast MA stays below slow MA.
        close = 30_000 - np.arange(n) * 10.0 + np.random.randn(n) * 100
    high = close + np.random.rand(n) * 200
    low = close - np.random.rand(n) * 200
    return pd.DataFrame(
        {
            "timestamp": pd.date_range("2022-01-01", periods=n, freq="D"),
            "open": close - np.random.rand(n) * 100,
            "high": high,
            "low": low,
            "close": close,
            "volume": np.ones(n, dtype=int) * 1000,
        }
    )


@pytest.fixture
def tmp_db_path(tmp_path):
    return str(tmp_path / "test.db")


@pytest.fixture
def mock_notifier():
    return MagicMock()


@pytest.fixture
def mock_ftmo():
    ftmo = MagicMock()
    ftmo.check_daily_limit.return_value = True
    ftmo.check_overall_limit.return_value = True
    return ftmo


def _make_runner(
    db_path: str,
    broker=None,
    notifier=None,
    ftmo=None,
    bars=None,
    position=None,
    news_gate=None,
):
    from src.broker.mock_mt5_adapter import MockMT5Adapter
    from src.broker.state import StateManager
    from src.data.database import Database
    from src.strategies.btc_runner import BTCTrendRunner

    if broker is None:
        broker = MockMT5Adapter(
            symbol="BTCUSD.sim",
            initial_equity=100_000.0,
            price=50_000.0,
            volume_min=0.01,
            volume_step=0.01,
            contract_size_per_lot=1.0,
        )
    if notifier is None:
        notifier = MagicMock()

    db = Database(db_path)
    db.create_tables()
    state = StateManager(db, provider="mt5_btc")
    config = _make_config(db_path)

    runner = BTCTrendRunner(
        config=config,
        broker=broker,
        state_manager=state,
        notifier=notifier,
        ftmo_compliance=ftmo,
        news_gate=news_gate,
    )
    if bars is not None:
        runner._fetch_daily_bars = lambda: bars
        runner._fetch_daily_bars_with_source = lambda: (bars, False)
    if position is not None:
        runner._position = position
    return runner


# ---------------------------------------------------------------------------
# Construction tests
# ---------------------------------------------------------------------------


def test_runner_construction(tmp_db_path):
    """Runner can be instantiated with mock dependencies."""
    runner = _make_runner(tmp_db_path)
    assert runner._symbol == "BTCUSD.sim"
    assert runner._fast_window == 50
    assert runner._slow_window == 200
    assert runner._position_size_pct == pytest.approx(0.10)
    assert runner._atr_stop_mult == pytest.approx(3.0)
    assert runner._position is None


def test_runner_construction_respects_config(tmp_db_path):
    """Custom config values are picked up correctly."""
    from src.broker.mock_mt5_adapter import MockMT5Adapter
    from src.broker.state import StateManager
    from src.data.database import Database
    from src.strategies.btc_runner import BTCTrendRunner

    config = _make_config(tmp_db_path)
    config["broker"]["btc"]["fast_ma_window"] = 20
    config["broker"]["btc"]["slow_ma_window"] = 100
    config["broker"]["btc"]["atr_stop_mult"] = 2.0
    config["broker"]["btc"]["position_size_pct"] = 0.05

    db = Database(tmp_db_path)
    db.create_tables()
    state = StateManager(db, provider="mt5_btc")
    broker = MockMT5Adapter(price=50_000.0)

    runner = BTCTrendRunner(config=config, broker=broker,
                            state_manager=state, notifier=MagicMock())
    assert runner._fast_window == 20
    assert runner._slow_window == 100
    assert runner._atr_stop_mult == pytest.approx(2.0)
    assert runner._position_size_pct == pytest.approx(0.05)


# ---------------------------------------------------------------------------
# Golden-cross signal detection
# ---------------------------------------------------------------------------


def test_check_signal_enters_on_golden_cross(tmp_db_path):
    """When bars show golden cross, runner enters a long position."""
    from src.broker.mock_mt5_adapter import MockMT5Adapter

    bars = _make_daily_bars(n=250, trend="up")
    broker = MockMT5Adapter(
        symbol="BTCUSD.sim",
        initial_equity=100_000.0,
        price=float(bars["close"].iloc[-1]),
        volume_min=0.01,
        volume_step=0.01,
        contract_size_per_lot=1.0,
    )
    broker.seed_bars(bars)

    notifier = MagicMock()
    runner = _make_runner(tmp_db_path, broker=broker, notifier=notifier)

    # Stub _fetch_daily_bars to return our synthetic bars.
    runner._fetch_daily_bars = lambda: bars

    assert runner._position is None
    runner._check_signal()
    assert runner._position is not None
    assert runner._position["lots"] > 0


def test_check_signal_stays_flat_on_no_cross(tmp_db_path):
    """When fast MA < slow MA (downtrend), runner stays flat."""
    from src.broker.mock_mt5_adapter import MockMT5Adapter

    bars = _make_daily_bars(n=250, trend="flat")
    broker = MockMT5Adapter(
        symbol="BTCUSD.sim",
        initial_equity=100_000.0,
        price=float(bars["close"].iloc[-1]),
    )

    runner = _make_runner(tmp_db_path, broker=broker, bars=bars)

    runner._check_signal()
    assert runner._position is None


def test_check_signal_exits_on_death_cross(tmp_db_path):
    """When position is open and signal turns to 0, runner closes."""
    from src.broker.mock_mt5_adapter import MockMT5Adapter

    bars_down = _make_daily_bars(n=250, trend="flat")
    broker = MockMT5Adapter(
        symbol="BTCUSD.sim",
        initial_equity=100_000.0,
        price=float(bars_down["close"].iloc[-1]),
        volume_min=0.01,
        volume_step=0.01,
        contract_size_per_lot=1.0,
    )

    # bars= stubs _fetch_daily_bars_with_source, the seam _check_signal
    # calls; stubbing _fetch_daily_bars alone fell through to live yfinance.
    runner = _make_runner(tmp_db_path, broker=broker, bars=bars_down)

    # Manually seed an open position.
    runner._position = {
        "entry_price": 50_000.0,
        "entry_atr_price": 1_000.0,
        "lots": 0.01,
        "broker_ref": "ticket123",
        "entry_time": datetime.now(timezone.utc),
        "sl_price": 47_000.0,
    }

    runner._check_signal()
    # Position should be closed.
    assert runner._position is None


# ---------------------------------------------------------------------------
# ATR stop logic
# ---------------------------------------------------------------------------


def test_atr_stop_fires_when_price_below_threshold(tmp_db_path):
    """_check_atr_stop closes position when price <= sl_price."""
    from src.broker.mock_mt5_adapter import MockMT5Adapter

    broker = MockMT5Adapter(
        symbol="BTCUSD.sim",
        initial_equity=100_000.0,
        price=44_000.0,  # below sl of 47_000
    )
    notifier = MagicMock()
    runner = _make_runner(tmp_db_path, broker=broker, notifier=notifier)

    # Broker holds the tracked position so the close path closes it (rather
    # than the running-loop reconcile clearing an in-memory phantom).
    broker.submit_order(
        side="buy", qty=0.01, symbol="BTCUSD.sim", order_type="market",
    )

    runner._position = {
        "entry_price": 50_000.0,
        "entry_atr_price": 1_000.0,
        "lots": 0.01,
        "broker_ref": "abc",
        "entry_time": datetime.now(timezone.utc),
        "sl_price": 47_000.0,
    }

    runner._check_atr_stop(current_price=44_000.0)
    assert runner._position is None
    notifier.send_trade.assert_called_once()
    trade_call = notifier.send_trade.call_args[0][0]
    assert trade_call["exit_reason"] == "atr_stop"


def test_atr_stop_does_not_fire_when_price_above_threshold(tmp_db_path):
    """_check_atr_stop leaves position open when price is above stop."""
    from src.broker.mock_mt5_adapter import MockMT5Adapter

    broker = MockMT5Adapter(price=51_000.0)
    runner = _make_runner(tmp_db_path, broker=broker)

    runner._position = {
        "entry_price": 50_000.0,
        "entry_atr_price": 1_000.0,
        "lots": 0.01,
        "broker_ref": "abc",
        "entry_time": datetime.now(timezone.utc),
        "sl_price": 47_000.0,
    }

    runner._check_atr_stop(current_price=51_000.0)
    assert runner._position is not None


def test_atr_stop_computed_from_atr_when_sl_missing(tmp_db_path):
    """When sl_price is absent from position dict, stop is computed on the fly."""
    from src.broker.mock_mt5_adapter import MockMT5Adapter

    broker = MockMT5Adapter(price=43_000.0)
    runner = _make_runner(tmp_db_path, broker=broker)

    # sl_price not set; atr_stop_mult=3.0 * atr_price=2000 -> stop at 44_000
    runner._position = {
        "entry_price": 50_000.0,
        "entry_atr_price": 2_000.0,
        "lots": 0.01,
        "broker_ref": "abc",
        "entry_time": datetime.now(timezone.utc),
    }

    runner._check_atr_stop(current_price=43_000.0)
    # 50_000 - 3.0*2_000 = 44_000; current 43_000 < 44_000 -> stop fires
    assert runner._position is None


# ---------------------------------------------------------------------------
# FTMO gate integration
# ---------------------------------------------------------------------------


def test_ftmo_overall_limit_closes_position(tmp_db_path, mock_ftmo):
    """When FTMO overall limit is breached, open position is closed."""
    from src.broker.mock_mt5_adapter import MockMT5Adapter

    mock_ftmo.check_overall_limit.return_value = False
    mock_ftmo.check_daily_limit.return_value = True

    broker = MockMT5Adapter(
        initial_equity=89_000.0,  # below 90_000 overall floor (10% of 100k)
        price=50_000.0,
        volume_min=0.01,
        volume_step=0.01,
        contract_size_per_lot=1.0,
    )
    notifier = MagicMock()
    runner = _make_runner(tmp_db_path, broker=broker, notifier=notifier, ftmo=mock_ftmo)

    runner._position = {
        "entry_price": 50_000.0,
        "entry_atr_price": 1_000.0,
        "lots": 0.01,
        "broker_ref": "abc",
        "entry_time": datetime.now(timezone.utc),
        "sl_price": 47_000.0,
    }

    result = runner._enforce_ftmo()
    assert result is False
    assert runner._position is None


def test_ftmo_daily_limit_closes_position(tmp_db_path, mock_ftmo):
    """When FTMO daily limit is breached, open position is closed."""
    from src.broker.mock_mt5_adapter import MockMT5Adapter

    mock_ftmo.check_overall_limit.return_value = True
    mock_ftmo.check_daily_limit.return_value = False

    broker = MockMT5Adapter(
        initial_equity=94_000.0,
        price=50_000.0,
        volume_min=0.01,
        volume_step=0.01,
        contract_size_per_lot=1.0,
    )
    notifier = MagicMock()
    runner = _make_runner(tmp_db_path, broker=broker, notifier=notifier, ftmo=mock_ftmo)

    runner._position = {
        "entry_price": 50_000.0,
        "entry_atr_price": 1_000.0,
        "lots": 0.01,
        "broker_ref": "abc",
        "entry_time": datetime.now(timezone.utc),
        "sl_price": 47_000.0,
    }

    result = runner._enforce_ftmo()
    assert result is False
    assert runner._position is None


def test_ftmo_ok_does_not_close_position(tmp_db_path, mock_ftmo):
    """When FTMO limits are fine, position is left open."""
    from src.broker.mock_mt5_adapter import MockMT5Adapter

    mock_ftmo.check_overall_limit.return_value = True
    mock_ftmo.check_daily_limit.return_value = True

    broker = MockMT5Adapter(initial_equity=100_000.0, price=50_000.0)
    runner = _make_runner(tmp_db_path, broker=broker, ftmo=mock_ftmo)

    runner._position = {
        "entry_price": 50_000.0,
        "entry_atr_price": 1_000.0,
        "lots": 0.01,
        "broker_ref": "abc",
        "entry_time": datetime.now(timezone.utc),
        "sl_price": 47_000.0,
    }

    result = runner._enforce_ftmo()
    assert result is True
    assert runner._position is not None


def test_ftmo_none_always_returns_true(tmp_db_path):
    """When no FTMOCompliance is wired, _enforce_ftmo returns True (no gate)."""
    runner = _make_runner(tmp_db_path, ftmo=None)
    assert runner._enforce_ftmo() is True


# ---------------------------------------------------------------------------
# State persistence
# ---------------------------------------------------------------------------


def test_position_persists_across_runner_restart(tmp_db_path):
    """Position written by one runner instance is restored by a new instance."""
    from src.broker.mock_mt5_adapter import MockMT5Adapter
    from src.broker.state import StateManager
    from src.data.database import Database
    from src.strategies.btc_runner import BTCTrendRunner

    db = Database(tmp_db_path)
    db.create_tables()
    config = _make_config(tmp_db_path)

    broker = MockMT5Adapter(price=50_000.0)
    state = StateManager(db, provider="mt5_btc")

    runner1 = BTCTrendRunner(config=config, broker=broker,
                             state_manager=state, notifier=MagicMock())
    runner1._position = {
        "entry_price": 48_000.0,
        "entry_atr_price": 1_500.0,
        "lots": 0.05,
        "broker_ref": "ticket99",
        "entry_time": datetime.now(timezone.utc),
        "sl_price": 43_500.0,
    }
    runner1._persist_position()

    # New runner on the same DB should restore the position.
    state2 = StateManager(db, provider="mt5_btc")
    runner2 = BTCTrendRunner(config=config, broker=broker,
                             state_manager=state2, notifier=MagicMock())
    assert runner2._position is not None
    assert runner2._position["entry_price"] == pytest.approx(48_000.0)
    assert runner2._position["lots"] == pytest.approx(0.05)


def test_position_cleared_on_close(tmp_db_path):
    """After _close_position, position is cleared from the KV store."""
    from src.broker.mock_mt5_adapter import MockMT5Adapter
    from src.broker.state import StateManager
    from src.data.database import Database
    from src.strategies.btc_runner import BTCTrendRunner

    db = Database(tmp_db_path)
    db.create_tables()
    config = _make_config(tmp_db_path)

    broker = MockMT5Adapter(
        price=50_000.0,
        volume_min=0.01,
        volume_step=0.01,
    )
    state = StateManager(db, provider="mt5_btc")
    runner = BTCTrendRunner(config=config, broker=broker,
                            state_manager=state, notifier=MagicMock())

    runner._position = {
        "entry_price": 50_000.0,
        "entry_atr_price": 1_000.0,
        "lots": 0.01,
        "broker_ref": "ticket55",
        "entry_time": datetime.now(timezone.utc),
        "sl_price": 47_000.0,
    }
    runner._persist_position()

    runner._close_position(price=51_000.0, reason="death_cross")

    # Restore in a fresh runner -- should have no position.
    state2 = StateManager(db, provider="mt5_btc")
    runner2 = BTCTrendRunner(config=config, broker=broker,
                             state_manager=state2, notifier=MagicMock())
    assert runner2._position is None


# ---------------------------------------------------------------------------
# Entry sizing edge case
# ---------------------------------------------------------------------------


def test_enter_long_skipped_when_min_lot_not_reached(tmp_db_path):
    """_enter_long skips entry if quantize_size returns 0.0."""
    from src.broker.mock_mt5_adapter import MockMT5Adapter

    # Very small equity so lot size < volume_min.
    broker = MockMT5Adapter(
        initial_equity=1.0,   # effectively zero buying power
        price=50_000.0,
        volume_min=0.01,
        volume_step=0.01,
        contract_size_per_lot=1.0,
    )
    notifier = MagicMock()
    runner = _make_runner(tmp_db_path, broker=broker, notifier=notifier)

    runner._enter_long(price=50_000.0, atr_price=1_000.0)

    assert runner._position is None
    # No trade notification should have been sent.
    notifier.send_trade.assert_not_called()


# ---------------------------------------------------------------------------
# News gate
# ---------------------------------------------------------------------------


def test_enter_long_blocked_by_news_gate(tmp_db_path):
    """When the news gate says block, _enter_long must not call submit_order.
    Audit found BTC bot was unprotected against Fed/CPI/NFP days; this test
    pins the protection in place so a future regression fails CI.
    """
    notifier = MagicMock()
    broker = MagicMock()
    # Mock a calendar-loaded gate that blocks the entry.
    gate = MagicMock()
    gate.should_block.return_value = (True, "FOMC Decision")

    runner = _make_runner(
        tmp_db_path, broker=broker, notifier=notifier, news_gate=gate,
    )
    runner._enter_long(price=50_000.0, atr_price=1_000.0)

    # Gate was consulted, broker was NOT called.
    gate.should_block.assert_called_once()
    broker.get_account.assert_not_called()
    broker.submit_order.assert_not_called()
    assert runner._position is None


def test_enter_long_proceeds_when_news_gate_clear(tmp_db_path):
    """When the gate is clear, entry proceeds normally (regression: ensure
    we don't accidentally early-return when no event is firing)."""
    from src.broker.mock_mt5_adapter import MockMT5Adapter
    broker = MockMT5Adapter(
        symbol="BTCUSD.sim", initial_equity=100_000.0, price=50_000.0,
        volume_min=0.01, volume_step=0.01, contract_size_per_lot=1.0,
    )
    notifier = MagicMock()
    gate = MagicMock()
    gate.should_block.return_value = (False, "")

    runner = _make_runner(
        tmp_db_path, broker=broker, notifier=notifier, news_gate=gate,
    )
    runner._enter_long(price=50_000.0, atr_price=1_000.0)

    gate.should_block.assert_called_once()
    # Position was opened (broker accepted the order)
    assert runner._position is not None


# ---------------------------------------------------------------------------
# Import smoke test
# ---------------------------------------------------------------------------


def test_import():
    """BTCTrendRunner can be imported without a live MT5 connection."""
    from src.strategies.btc_runner import BTCTrendRunner  # noqa: F401
    assert BTCTrendRunner is not None


# ---------------------------------------------------------------------------
# BLOCKING-1: FTMO halt persistence
# ---------------------------------------------------------------------------


def test_btc_runner_halts_on_ftmo_overall_limit(tmp_db_path, mock_ftmo):
    """_enforce_ftmo sets _halted=True when overall limit trips."""
    mock_ftmo.check_overall_limit.return_value = False
    mock_ftmo.check_daily_limit.return_value = True

    runner = _make_runner(tmp_db_path, ftmo=mock_ftmo)
    assert runner._halted is False

    runner._enforce_ftmo()

    assert runner._halted is True


def test_btc_runner_halts_on_ftmo_daily_limit(tmp_db_path, mock_ftmo):
    """_enforce_ftmo sets _halted=True when daily limit trips."""
    mock_ftmo.check_overall_limit.return_value = True
    mock_ftmo.check_daily_limit.return_value = False

    runner = _make_runner(tmp_db_path, ftmo=mock_ftmo)
    assert runner._halted is False

    runner._enforce_ftmo()

    assert runner._halted is True


def test_btc_runner_halt_persists_across_restart(tmp_db_path, mock_ftmo):
    """Halt flag written to KV store is rehydrated on a new BTCTrendRunner instance."""
    from src.broker.mock_mt5_adapter import MockMT5Adapter
    from src.broker.state import StateManager
    from src.data.database import Database
    from src.strategies.btc_runner import BTCTrendRunner

    db = Database(tmp_db_path)
    db.create_tables()
    config = _make_config(tmp_db_path)

    broker = MockMT5Adapter(price=50_000.0)
    state = StateManager(db, provider="mt5_btc")

    mock_ftmo.check_overall_limit.return_value = False
    mock_ftmo.check_daily_limit.return_value = True

    runner1 = BTCTrendRunner(
        config=config, broker=broker,
        state_manager=state, notifier=MagicMock(),
        ftmo_compliance=mock_ftmo,
    )
    runner1._enforce_ftmo()
    assert runner1._halted is True

    # New runner on same DB — should rehydrate halt flag.
    state2 = StateManager(db, provider="mt5_btc")
    runner2 = BTCTrendRunner(
        config=config, broker=broker,
        state_manager=state2, notifier=MagicMock(),
    )
    assert runner2._halted is True


def test_btc_runner_skips_check_signal_when_halted(tmp_db_path):
    """When _halted=True, _check_signal returns early without attempting entry."""
    from src.broker.mock_mt5_adapter import MockMT5Adapter

    bars = _make_daily_bars(n=250, trend="up")
    broker = MockMT5Adapter(price=float(bars["close"].iloc[-1]))
    notifier = MagicMock()
    runner = _make_runner(tmp_db_path, broker=broker, notifier=notifier)

    runner._halted = True
    runner._fetch_daily_bars = lambda: bars

    runner._check_signal()

    # No entry should have been attempted.
    assert runner._position is None
    notifier.send_trade.assert_not_called()


def test_btc_runner_skips_daily_signal_when_halted(tmp_db_path):
    """When _halted=True, _daily_signal_check returns early."""
    bars = _make_daily_bars(n=250, trend="up")
    notifier = MagicMock()
    runner = _make_runner(tmp_db_path, notifier=notifier)

    runner._halted = True
    runner._fetch_daily_bars = lambda: bars

    runner._daily_signal_check()

    assert runner._position is None
    notifier.send_trade.assert_not_called()


def test_btc_runner_halt_flag_persisted_to_kv(tmp_db_path, mock_ftmo):
    """After _enforce_ftmo trips, the halt key is in the KV store."""
    from src.broker.mock_mt5_adapter import MockMT5Adapter
    from src.broker.state import StateManager
    from src.data.database import Database

    mock_ftmo.check_overall_limit.return_value = False
    mock_ftmo.check_daily_limit.return_value = True

    db = Database(tmp_db_path)
    db.create_tables()
    state = StateManager(db, provider="mt5_btc")
    broker = MockMT5Adapter(price=50_000.0)
    notifier = MagicMock()

    from src.strategies.btc_runner import BTCTrendRunner, _HALTED_KEY
    runner = BTCTrendRunner(
        config=_make_config(tmp_db_path),
        broker=broker,
        state_manager=state,
        notifier=notifier,
        ftmo_compliance=mock_ftmo,
    )
    runner._enforce_ftmo()

    assert db.get_state(_HALTED_KEY) == "1"


# ---------------------------------------------------------------------------
# BLOCKING-2: startup reconciliation
# ---------------------------------------------------------------------------


def _make_runner_and_db(tmp_db_path, broker=None, position=None):
    """Helper: return (runner, db) with optional seeded position."""
    from src.broker.mock_mt5_adapter import MockMT5Adapter
    from src.broker.state import StateManager
    from src.data.database import Database
    from src.strategies.btc_runner import BTCTrendRunner

    db = Database(tmp_db_path)
    db.create_tables()
    state = StateManager(db, provider="mt5_btc")

    if broker is None:
        broker = MockMT5Adapter(price=50_000.0)
    config = _make_config(tmp_db_path)
    runner = BTCTrendRunner(
        config=config, broker=broker,
        state_manager=state, notifier=MagicMock(),
    )
    if position is not None:
        runner._position = position
        runner._persist_position()
    return runner, db


def test_btc_reconcile_startup_both_flat_returns_ok(tmp_db_path):
    """Both DB and broker flat => ok."""
    from src.strategies.btc_runner import reconcile_btc_startup
    from src.broker.mock_mt5_adapter import MockMT5Adapter

    broker = MockMT5Adapter(price=50_000.0)
    runner, _ = _make_runner_and_db(tmp_db_path, broker=broker)

    status, msg = reconcile_btc_startup(runner)
    assert status == "ok"
    assert msg == ""


def test_btc_reconcile_startup_broker_has_orphan_position_returns_halt(tmp_db_path):
    """Broker has position but DB is empty => halt."""
    from src.strategies.btc_runner import reconcile_btc_startup
    from src.broker.mock_mt5_adapter import MockMT5Adapter
    from src.broker.adapter import Order

    broker = MockMT5Adapter(
        price=50_000.0,
        volume_min=0.01,
        volume_step=0.01,
        contract_size_per_lot=1.0,
    )
    # Submit a buy so broker has a position.
    broker.submit_order(side="buy", qty=0.01, symbol="BTCUSD.sim")

    runner, _ = _make_runner_and_db(tmp_db_path, broker=broker)
    # DB has no position.
    runner._position = None
    runner._persist_position()

    status, msg = reconcile_btc_startup(runner)
    assert status == "halt"
    assert "DB has no BTC position" in msg


def test_btc_reconcile_startup_db_has_position_broker_flat_clears_db(tmp_db_path):
    """DB has position but broker is flat => clear_db."""
    from src.strategies.btc_runner import reconcile_btc_startup
    from src.broker.mock_mt5_adapter import MockMT5Adapter

    broker = MockMT5Adapter(price=50_000.0)

    seeded_pos = {
        "entry_price": 50_000.0,
        "entry_atr_price": 1_000.0,
        "lots": 0.01,
        "broker_ref": "abc",
        "entry_time": datetime.now(timezone.utc),
        "sl_price": 47_000.0,
    }
    runner, _ = _make_runner_and_db(tmp_db_path, broker=broker, position=seeded_pos)

    status, msg = reconcile_btc_startup(runner)
    assert status == "clear_db"
    assert "clearing DB position" in msg


def test_btc_reconcile_startup_qty_mismatch_returns_halt(tmp_db_path):
    """Broker qty differs from DB by more than tolerance => halt."""
    from src.strategies.btc_runner import reconcile_btc_startup
    from src.broker.mock_mt5_adapter import MockMT5Adapter

    broker = MockMT5Adapter(
        price=50_000.0,
        volume_min=0.01,
        volume_step=0.01,
        contract_size_per_lot=1.0,
    )
    # Broker has 0.05 lots.
    broker.submit_order(side="buy", qty=0.05, symbol="BTCUSD.sim")

    # DB says 0.01 lots — significant mismatch.
    seeded_pos = {
        "entry_price": 50_000.0,
        "entry_atr_price": 1_000.0,
        "lots": 0.01,
        "broker_ref": "abc",
        "entry_time": datetime.now(timezone.utc),
        "sl_price": 47_000.0,
    }
    runner, _ = _make_runner_and_db(tmp_db_path, broker=broker, position=seeded_pos)

    status, msg = reconcile_btc_startup(runner)
    assert status == "halt"
    assert "lots mismatch" in msg


# ---------------------------------------------------------------------------
# BLOCKING-4: yfinance fallback skips entry when MT5 history insufficient
# ---------------------------------------------------------------------------


def test_btc_signal_skipped_when_insufficient_mt5_history(tmp_db_path):
    """When _fetch_daily_bars falls back to yfinance, new entries are blocked."""
    from src.broker.mock_mt5_adapter import MockMT5Adapter

    bars = _make_daily_bars(n=250, trend="up")
    broker = MockMT5Adapter(price=float(bars["close"].iloc[-1]))
    notifier = MagicMock()
    runner = _make_runner(tmp_db_path, broker=broker, notifier=notifier)

    # Simulate _fetch_daily_bars_with_source returning yfinance data.
    runner._fetch_daily_bars_with_source = lambda: (bars, True)

    runner._check_signal()

    # Entry must be blocked because source was yfinance.
    assert runner._position is None
    notifier.send_trade.assert_not_called()


def test_btc_signal_runs_when_mt5_has_enough_bars(tmp_db_path):
    """When MT5 returns enough bars (no fallback), entry is allowed."""
    from src.broker.mock_mt5_adapter import MockMT5Adapter

    bars = _make_daily_bars(n=250, trend="up")
    broker = MockMT5Adapter(
        price=float(bars["close"].iloc[-1]),
        volume_min=0.01,
        volume_step=0.01,
        contract_size_per_lot=1.0,
    )
    runner = _make_runner(tmp_db_path, broker=broker)

    # Simulate _fetch_daily_bars_with_source returning MT5 data.
    runner._fetch_daily_bars_with_source = lambda: (bars, False)

    runner._check_signal()

    # Entry should proceed.
    assert runner._position is not None


# ---------------------------------------------------------------------------
# BLOCKING-5: control-bus wiring
# ---------------------------------------------------------------------------


def _make_runner_with_control_bus(tmp_db_path, broker=None, notifier=None):
    """Helper: return (runner, control_bus) with a live ControlBus."""
    from src.broker.control_bus import ControlBus
    from src.broker.mock_mt5_adapter import MockMT5Adapter
    from src.broker.state import StateManager
    from src.data.database import Database
    from src.strategies.btc_runner import BTCTrendRunner

    if broker is None:
        broker = MockMT5Adapter(price=50_000.0)
    if notifier is None:
        notifier = MagicMock()

    db = Database(tmp_db_path)
    db.create_tables()
    state = StateManager(db, provider="mt5_btc")
    config = _make_config(tmp_db_path)
    control_bus = ControlBus(db)

    runner = BTCTrendRunner(
        config=config,
        broker=broker,
        state_manager=state,
        notifier=notifier,
        control_bus=control_bus,
    )
    return runner, control_bus


def test_btc_processes_control_kill_switch(tmp_db_path):
    """kill_switch command sets _halted=True."""
    runner, cb = _make_runner_with_control_bus(tmp_db_path)

    cb.submit("kill_switch", target="btc")
    runner._poll_control()

    assert runner._halted is True


def test_btc_ignores_command_targeted_at_other_bot(tmp_db_path):
    """A command targeted at the equity bot must NOT trigger the BTC bot."""
    runner, cb = _make_runner_with_control_bus(tmp_db_path)

    cb.submit("kill_switch", target="equity")
    runner._poll_control()

    assert runner._halted is False


def test_btc_processes_control_close_position(tmp_db_path):
    """close_position command closes an open position."""
    from src.broker.mock_mt5_adapter import MockMT5Adapter

    broker = MockMT5Adapter(
        price=50_000.0,
        volume_min=0.01,
        volume_step=0.01,
        contract_size_per_lot=1.0,
    )
    notifier = MagicMock()
    runner, cb = _make_runner_with_control_bus(tmp_db_path, broker=broker, notifier=notifier)

    runner._position = {
        "entry_price": 50_000.0,
        "entry_atr_price": 1_000.0,
        "lots": 0.01,
        "broker_ref": "abc",
        "entry_time": datetime.now(timezone.utc),
        "sl_price": 47_000.0,
    }

    cb.submit("close_position", target="btc")
    runner._poll_control()

    assert runner._position is None


def test_btc_processes_control_shutdown(tmp_db_path):
    """shutdown command calls scheduler.shutdown when scheduler is set."""
    runner, cb = _make_runner_with_control_bus(tmp_db_path)

    mock_scheduler = MagicMock()
    runner._scheduler = mock_scheduler

    cb.submit("shutdown", target="btc")
    runner._poll_control()

    mock_scheduler.shutdown.assert_called_once_with(wait=False)


def test_btc_unknown_command_marks_failed(tmp_db_path):
    """Unknown control command is marked as failed, not silently dropped."""
    runner, cb = _make_runner_with_control_bus(tmp_db_path)

    cmd_id = cb.submit("nonexistent_command", target="btc")
    runner._poll_control()

    cmd = cb.get(cmd_id)
    assert cmd.status == "failed"
    assert "unknown command" in cmd.result


# ---------------------------------------------------------------------------
# HIGH-bonus-1: FTMO daily baseline reset
# ---------------------------------------------------------------------------


def test_btc_ftmo_baseline_reset_persists_to_store(tmp_db_path, mock_ftmo):
    """_ftmo_daily_baseline_reset calls save_prev_day_close and update_daily_baseline."""
    from src.broker.mock_mt5_adapter import MockMT5Adapter
    from src.broker.state import StateManager
    from src.data.database import Database
    from src.strategies.btc_runner import BTCTrendRunner

    db = Database(tmp_db_path)
    db.create_tables()
    state = StateManager(db, provider="mt5_btc")
    broker = MockMT5Adapter(initial_equity=105_000.0, price=50_000.0)
    notifier = MagicMock()
    ftmo_store = MagicMock()

    runner = BTCTrendRunner(
        config=_make_config(tmp_db_path),
        broker=broker,
        state_manager=state,
        notifier=notifier,
        ftmo_compliance=mock_ftmo,
        ftmo_store=ftmo_store,
    )

    runner._ftmo_daily_baseline_reset()

    ftmo_store.save_prev_day_close.assert_called_once_with(105_000.0)
    mock_ftmo.update_daily_baseline.assert_called_once_with(105_000.0)


def test_btc_ftmo_baseline_reset_noop_when_no_ftmo(tmp_db_path):
    """_ftmo_daily_baseline_reset is a no-op when ftmo is None."""
    runner = _make_runner(tmp_db_path)
    # Should not raise.
    runner._ftmo_daily_baseline_reset()


# ---------------------------------------------------------------------------
# HIGH-bonus-2: Discord trade disambiguation
# ---------------------------------------------------------------------------


def test_btc_enter_long_sends_bot_field(tmp_db_path):
    """Trade notification from _enter_long includes bot='BTC'."""
    from src.broker.mock_mt5_adapter import MockMT5Adapter

    bars = _make_daily_bars(n=250, trend="up")
    broker = MockMT5Adapter(
        price=float(bars["close"].iloc[-1]),
        volume_min=0.01,
        volume_step=0.01,
        contract_size_per_lot=1.0,
    )
    notifier = MagicMock()
    runner = _make_runner(tmp_db_path, broker=broker, notifier=notifier)

    runner._enter_long(price=50_000.0, atr_price=1_000.0)

    notifier.send_trade.assert_called_once()
    trade_dict = notifier.send_trade.call_args[0][0]
    assert trade_dict.get("bot") == "BTC"


def test_btc_close_position_sends_bot_field(tmp_db_path):
    """Trade notification from _close_position includes bot='BTC'."""
    from src.broker.mock_mt5_adapter import MockMT5Adapter

    broker = MockMT5Adapter(
        price=50_000.0,
        volume_min=0.01,
        volume_step=0.01,
        contract_size_per_lot=1.0,
    )
    notifier = MagicMock()
    runner = _make_runner(tmp_db_path, broker=broker, notifier=notifier)

    # Broker holds the tracked position so the close path closes it (rather
    # than the running-loop reconcile clearing an in-memory phantom).
    broker.submit_order(
        side="buy", qty=0.01, symbol="BTCUSD.sim", order_type="market",
    )

    runner._position = {
        "entry_price": 50_000.0,
        "entry_atr_price": 1_000.0,
        "lots": 0.01,
        "broker_ref": "abc",
        "entry_time": datetime.now(timezone.utc),
        "sl_price": 47_000.0,
    }

    runner._close_position(price=51_000.0, reason="test")

    notifier.send_trade.assert_called_once()
    trade_dict = notifier.send_trade.call_args[0][0]
    assert trade_dict.get("bot") == "BTC"


# ---------------------------------------------------------------------------
# H2: Inner-ring per-position kill switch
# ---------------------------------------------------------------------------


def test_inner_kill_fires_on_large_unrealized_loss(tmp_db_path):
    """_check_stops_and_ftmo fires inner_kill_switch when loss >= inner_kill_pct."""
    from src.broker.mock_mt5_adapter import MockMT5Adapter
    from src.broker.state import StateManager
    from src.data.database import Database
    from src.strategies.btc_runner import BTCTrendRunner

    db = Database(tmp_db_path)
    db.create_tables()
    config = _make_config(tmp_db_path)
    config["broker"]["btc"]["inner_kill_pct"] = 0.04  # 4% threshold

    notifier = MagicMock()
    broker = MockMT5Adapter(
        price=47_000.0,
        volume_min=0.01,
        volume_step=0.01,
        contract_size_per_lot=1.0,
    )
    state = StateManager(db, provider="mt5_btc")
    runner = BTCTrendRunner(
        config=config, broker=broker,
        state_manager=state, notifier=notifier,
    )

    # The broker actually holds the position the bot is tracking. Without a
    # matching broker position the running-loop reconcile (audit 2026-05-28)
    # treats the in-memory dict as a phantom and clears it before inner-kill
    # could fire — so this test must reflect the real broker-held invariant.
    broker.submit_order(
        side="buy", qty=0.01, symbol="BTCUSD.sim", order_type="market",
    )

    runner._position = {
        "entry_price": 50_000.0,
        "entry_atr_price": 1_000.0,
        "lots": 0.01,
        "broker_ref": "abc",
        "entry_time": datetime.now(timezone.utc),
        "sl_price": 44_000.0,  # ATR stop is lower; inner_kill fires first
    }

    # Override _get_current_price to return a controlled value.
    # entry=50_000, current=47_000 → loss=6% > 4%
    runner._get_current_price = lambda: 47_000.0

    runner._check_stops_and_ftmo()

    # Position must be closed by inner_kill_switch.
    assert runner._position is None
    notifier.send_error.assert_called()
    error_ctx = notifier.send_error.call_args[1].get("context", "")
    assert error_ctx == "btc_inner_kill"


def test_inner_kill_does_not_fire_when_loss_below_threshold(tmp_db_path):
    """inner_kill_switch must NOT fire when unrealized loss < inner_kill_pct."""
    from src.broker.mock_mt5_adapter import MockMT5Adapter
    from src.broker.state import StateManager
    from src.data.database import Database
    from src.strategies.btc_runner import BTCTrendRunner

    db = Database(tmp_db_path)
    db.create_tables()
    config = _make_config(tmp_db_path)
    config["broker"]["btc"]["inner_kill_pct"] = 0.04  # 4%

    broker = MockMT5Adapter(price=49_000.0)
    state = StateManager(db, provider="mt5_btc")
    runner = BTCTrendRunner(
        config=config, broker=broker,
        state_manager=state, notifier=MagicMock(),
    )

    # Broker holds the tracked position (see inner-kill-fires test): the
    # running-loop reconcile would otherwise clear the in-memory phantom.
    broker.submit_order(
        side="buy", qty=0.01, symbol="BTCUSD.sim", order_type="market",
    )

    runner._position = {
        "entry_price": 50_000.0,
        "entry_atr_price": 1_000.0,
        "lots": 0.01,
        "broker_ref": "abc",
        "entry_time": datetime.now(timezone.utc),
        "sl_price": 44_000.0,
    }

    # Override _get_current_price: entry=50_000, current=49_000 → loss=2% < 4%
    runner._get_current_price = lambda: 49_000.0

    runner._check_stops_and_ftmo()

    # Position should still be open (loss too small to trigger inner_kill).
    assert runner._position is not None


def test_price_fetch_fail_with_broker_flat_reconciles_to_flat(tmp_db_path):
    """When the price fetch fails AND the broker reports flat, the position
    was closed externally (server-side SL or manual close). The bot must
    reconcile to flat instead of counting toward a fail-closed halt -- there
    is no open position left to protect.

    Regression: a routine stop-out during a stale-data window previously left
    the bot halted and needing manual operator recovery.
    """
    from src.broker.mock_mt5_adapter import MockMT5Adapter

    notifier = MagicMock()
    # Flat broker: no position was opened through the mock.
    broker = MockMT5Adapter(symbol="BTCUSD.sim", price=50_000.0)
    runner = _make_runner(tmp_db_path, broker=broker, notifier=notifier)

    runner._position = {
        "entry_price": 50_000.0,
        "entry_atr_price": 1_000.0,
        "lots": 0.01,
        "broker_ref": "t1",
        "entry_time": datetime.now(timezone.utc),
        "sl_price": 47_000.0,
    }
    # Price unavailable (e.g. stale H1 bars) on every tick.
    runner._get_current_price = lambda: None

    # Even across many ticks it must not halt.
    for _ in range(5):
        runner._check_stops_and_ftmo()

    assert runner._position is None, "phantom position should be reconciled to flat"
    assert runner._halted is False, "closed-externally position must not halt the bot"
    assert runner._consecutive_price_fetch_failures == 0
    contexts = [c.kwargs.get("context") for c in notifier.send_error.call_args_list]
    assert "btc_position_reconciled_flat" in contexts, (
        f"operator should be notified of the external close, got: {contexts}"
    )


def test_price_fetch_fail_halt_records_reason_when_position_open(tmp_db_path):
    """When the price fetch fails while the broker STILL holds the position
    (a genuine can't-price outage, not a close), the fail-closed halt fires
    and persists a halt_reason naming the cause so the dashboard renders a
    real diagnostic instead of the generic fallback.
    """
    from src.broker.mock_mt5_adapter import MockMT5Adapter
    from src.data.database import Database

    notifier = MagicMock()
    broker = MockMT5Adapter(symbol="BTCUSD.sim", price=50_000.0)
    # Broker genuinely holds the position, so the closed-externally reconcile
    # path does NOT short-circuit -- we exercise the real fail-closed halt.
    broker.submit_order(
        side="buy", qty=0.01, symbol="BTCUSD.sim",
        order_type="market", sl=47_000.0,
    )
    runner = _make_runner(tmp_db_path, broker=broker, notifier=notifier)
    runner._position = {
        "entry_price": 50_000.0,
        "entry_atr_price": 1_000.0,
        "lots": 0.01,
        "broker_ref": "t1",
        "entry_time": datetime.now(timezone.utc),
        "sl_price": 47_000.0,
    }
    # Can't price a genuinely-open position.
    runner._get_current_price = lambda: None

    for _ in range(3):
        runner._check_stops_and_ftmo()

    assert runner._halted is True
    db = Database(tmp_db_path)
    reason = (db.get_state("mt5_btc:halt_reason") or "").lower()
    assert "price" in reason, (
        f"halt_reason should name the price-fetch failure, got: {reason!r}"
    )


def test_external_close_with_healthy_feed_reconciles_to_flat(tmp_db_path):
    """A position closed externally while the price feed is HEALTHY must
    reconcile to flat, just as it does on the price-fetch-failure path.

    Regression (audit 2026-05-28): the running-loop reconcile was wired only
    into the ``current_price is None`` branch. A BTC position closed
    externally with a healthy feed -- operator manual close, or an overnight/
    weekend CFD gap that filled the server-side SL at reopen -- left a phantom
    long that no stop would clear. The phantom blocks BTC re-entry (missed
    trend) and inflates the cross-bot combined-exposure read (blocks the
    equity/forex bots) until the next restart. ForexTrendRunner already
    reconciles every monitor tick; this brings BTC to parity.
    """
    from src.broker.mock_mt5_adapter import MockMT5Adapter

    notifier = MagicMock()
    # Flat broker: the position was closed externally (nothing live).
    broker = MockMT5Adapter(symbol="BTCUSD.sim", price=49_500.0)
    runner = _make_runner(tmp_db_path, broker=broker, notifier=notifier)

    runner._position = {
        "entry_price": 50_000.0,
        "entry_atr_price": 1_000.0,
        "lots": 0.01,
        "broker_ref": "t1",
        "entry_time": datetime.now(timezone.utc),
        "sl_price": 47_000.0,
    }
    # Healthy feed, price ABOVE the SL and within the inner-kill band
    # (loss 1% < 4%): no stop would fire, so absent an explicit reconcile the
    # phantom silently persists.
    runner._get_current_price = lambda: 49_500.0

    runner._check_stops_and_ftmo()

    assert runner._position is None, (
        "broker-flat position must be reconciled to flat even on a healthy feed"
    )
    assert runner._halted is False
    contexts = [c.kwargs.get("context") for c in notifier.send_error.call_args_list]
    assert "btc_position_reconciled_flat" in contexts, (
        f"operator should be notified of the external close, got: {contexts}"
    )


def test_close_position_reconciles_when_broker_already_flat(tmp_db_path):
    """If the broker is authoritatively flat when a close is requested (the
    position was closed externally between the signal/stop check and this
    close), _close_position must reconcile to flat rather than submit a
    doomed close. On a real MT5 hedging account the close-by-ticket of an
    already-closed ticket is rejected; left untracked it spams failed-close
    alerts and leaves the phantom in memory. Covers the death-cross and
    FTMO-forced close paths the per-tick reconcile cannot pre-empt.
    """
    from src.broker.mock_mt5_adapter import MockMT5Adapter

    notifier = MagicMock()
    broker = MockMT5Adapter(symbol="BTCUSD.sim", price=49_000.0)  # flat
    runner = _make_runner(tmp_db_path, broker=broker, notifier=notifier)
    runner._position = {
        "entry_price": 50_000.0,
        "entry_atr_price": 1_000.0,
        "lots": 0.01,
        "broker_ref": "t1",
        "entry_time": datetime.now(timezone.utc),
        "sl_price": 47_000.0,
    }
    # Spy on submit_order: a doomed close must NOT be submitted when flat.
    submit_spy = MagicMock(wraps=broker.submit_order)
    broker.submit_order = submit_spy

    runner._close_position(49_000.0, reason="death_cross")

    assert runner._position is None, "phantom must be reconciled to flat"
    submit_spy.assert_not_called()
    contexts = [c.kwargs.get("context") for c in notifier.send_error.call_args_list]
    assert "btc_position_reconciled_flat" in contexts, (
        f"reconcile notice expected, got: {contexts}"
    )


# ---------------------------------------------------------------------------
# H3: MT5 connection health check
# ---------------------------------------------------------------------------


def test_check_mt5_connection_does_not_halt_on_first_disconnect(tmp_db_path):
    """A single not-connected observation must not trigger halt.

    A 60-second blip (terminal restart, momentary network hiccup) shouldn't
    require manual halt-clear. The not-connected path now requires 3
    consecutive observations before halting, mirroring the is_connected()
    raise path that already required 3 consecutive failures.
    """
    from src.broker.mock_mt5_adapter import MockMT5Adapter

    broker = MockMT5Adapter(price=50_000.0)
    broker.simulate_disconnect()
    notifier = MagicMock()
    runner = _make_runner(tmp_db_path, broker=broker, notifier=notifier)

    runner._check_mt5_connection()

    assert runner._halted is False, "Single disconnect must not halt"
    notifier.send_error.assert_not_called()


def test_check_mt5_connection_halts_after_three_consecutive_disconnects(tmp_db_path):
    """Three consecutive disconnect observations trigger fail-closed halt."""
    from src.broker.mock_mt5_adapter import MockMT5Adapter

    broker = MockMT5Adapter(price=50_000.0)
    broker.simulate_disconnect()
    notifier = MagicMock()
    runner = _make_runner(tmp_db_path, broker=broker, notifier=notifier)

    runner._check_mt5_connection()
    assert runner._halted is False
    runner._check_mt5_connection()
    assert runner._halted is False
    runner._check_mt5_connection()

    assert runner._halted is True
    notifier.send_error.assert_called()
    ctx = notifier.send_error.call_args[1].get("context", "")
    assert ctx == "btc_mt5_disconnect"


def test_check_mt5_connection_resets_disconnect_counter_on_reconnect(tmp_db_path):
    """A successful connection between disconnects clears the counter so two
    transient blips spaced apart don't accumulate into a halt."""
    from src.broker.mock_mt5_adapter import MockMT5Adapter

    broker = MockMT5Adapter(price=50_000.0)
    notifier = MagicMock()
    runner = _make_runner(tmp_db_path, broker=broker, notifier=notifier)

    broker.simulate_disconnect()
    runner._check_mt5_connection()
    runner._check_mt5_connection()
    assert runner._halted is False
    broker.restore_connection()
    runner._check_mt5_connection()  # counter resets here
    assert runner._halted is False
    broker.simulate_disconnect()
    runner._check_mt5_connection()
    runner._check_mt5_connection()

    assert runner._halted is False, (
        "After a successful reconnect the counter must reset; "
        "2 + 2 disconnects with reconnect between should not halt"
    )


def test_set_halted_persists_reason_and_time(tmp_db_path):
    """_set_halted(reason='...') must write halt_reason and halt_time to DB
    so the dashboard can render a real diagnostic instead of the generic
    'kill switch or MT5 disconnect' fallback."""
    from src.broker.mock_mt5_adapter import MockMT5Adapter
    from src.data.database import Database

    runner = _make_runner(tmp_db_path, broker=MockMT5Adapter(price=50_000.0))

    runner._set_halted(reason="MT5 broker reports disconnected (3 consecutive)")

    db = Database(tmp_db_path)
    assert db.get_state("mt5_btc:halted") == "1"
    assert db.get_state("mt5_btc:halt_reason") == \
        "MT5 broker reports disconnected (3 consecutive)"
    halt_time = db.get_state("mt5_btc:halt_time")
    assert halt_time is not None and halt_time != ""
    # Timestamp must parse as ISO with timezone
    from datetime import datetime
    parsed = datetime.fromisoformat(halt_time)
    assert parsed.tzinfo is not None, "halt_time must be timezone-aware ISO"


def test_set_halted_no_reason_back_compat(tmp_db_path):
    """Existing call sites that don't pass reason still work; halt_reason is
    None or empty so dashboard falls back to legacy generic copy."""
    from src.broker.mock_mt5_adapter import MockMT5Adapter
    from src.data.database import Database

    runner = _make_runner(tmp_db_path, broker=MockMT5Adapter(price=50_000.0))

    runner._set_halted()

    db = Database(tmp_db_path)
    assert db.get_state("mt5_btc:halted") == "1"
    assert runner._halted is True


def test_check_mt5_connection_disconnect_halt_records_reason(tmp_db_path):
    """When the disconnect counter trips the halt, halt_reason should
    identify MT5 disconnect specifically (not generic)."""
    from src.broker.mock_mt5_adapter import MockMT5Adapter
    from src.data.database import Database

    broker = MockMT5Adapter(price=50_000.0)
    broker.simulate_disconnect()
    runner = _make_runner(tmp_db_path, broker=broker, notifier=MagicMock())

    runner._check_mt5_connection()
    runner._check_mt5_connection()
    runner._check_mt5_connection()

    db = Database(tmp_db_path)
    halt_reason = db.get_state("mt5_btc:halt_reason") or ""
    assert "disconnect" in halt_reason.lower(), (
        f"halt_reason should mention disconnect, got: {halt_reason!r}"
    )


def test_check_mt5_connection_no_action_when_connected(tmp_db_path):
    """_check_mt5_connection leaves state unchanged when connected."""
    from src.broker.mock_mt5_adapter import MockMT5Adapter

    broker = MockMT5Adapter(price=50_000.0)
    # Default state: connected
    runner = _make_runner(tmp_db_path, broker=broker)
    assert runner._halted is False

    runner._check_mt5_connection()

    assert runner._halted is False


def test_check_mt5_connection_skips_when_already_halted(tmp_db_path):
    """_check_mt5_connection is a no-op when already halted."""
    from src.broker.mock_mt5_adapter import MockMT5Adapter

    broker = MockMT5Adapter(price=50_000.0)
    broker.simulate_disconnect()  # is_connected() returns False
    notifier = MagicMock()
    runner = _make_runner(tmp_db_path, broker=broker, notifier=notifier)
    runner._halted = True  # already halted

    runner._check_mt5_connection()

    # send_error must NOT be called again when already halted.
    notifier.send_error.assert_not_called()


# ---------------------------------------------------------------------------
# H5: Position dict thread-safety lock
# ---------------------------------------------------------------------------


def test_position_lock_attribute_exists(tmp_db_path):
    """BTCTrendRunner must have a _position_lock attribute."""
    import threading
    runner = _make_runner(tmp_db_path)
    assert hasattr(runner, "_position_lock")
    assert isinstance(runner._position_lock, type(threading.Lock()))


def test_concurrent_position_reads_under_lock_no_corruption(tmp_db_path):
    """Concurrent threads reading/writing _position via the lock must not corrupt dict.

    This test verifies that the _position_lock prevents torn reads: one thread
    writes a new position dict while another reads a snapshot. The snapshot
    must be either None or a complete dict (never a partially-written one).
    """
    import threading
    from src.broker.mock_mt5_adapter import MockMT5Adapter

    broker = MockMT5Adapter(price=50_000.0)
    runner = _make_runner(tmp_db_path, broker=broker)

    # Seed an initial position.
    runner._position = {
        "entry_price": 50_000.0,
        "entry_atr_price": 1_000.0,
        "lots": 0.01,
        "broker_ref": "abc",
        "entry_time": datetime.now(timezone.utc),
        "sl_price": 47_000.0,
    }

    errors: list[str] = []
    stop_flag = threading.Event()
    barrier = threading.Barrier(2)

    def reader_thread():
        """Repeatedly read position snapshot under lock."""
        barrier.wait()
        for _ in range(50):
            with runner._position_lock:
                pos = dict(runner._position) if runner._position else None
            # Snapshot must be None or have all required keys.
            if pos is not None:
                for key in ("entry_price", "lots", "broker_ref"):
                    if key not in pos:
                        errors.append(f"Missing key {key} in snapshot: {pos}")

    def writer_thread():
        """Repeatedly update position under lock."""
        barrier.wait()
        for i in range(50):
            with runner._position_lock:
                runner._position = {
                    "entry_price": 50_000.0 + i,
                    "entry_atr_price": 1_000.0,
                    "lots": 0.01,
                    "broker_ref": f"ref{i}",
                    "entry_time": datetime.now(timezone.utc),
                    "sl_price": 47_000.0,
                }

    t1 = threading.Thread(target=reader_thread, daemon=True)
    t2 = threading.Thread(target=writer_thread, daemon=True)
    t1.start()
    t2.start()
    t1.join(timeout=5)
    t2.join(timeout=5)

    assert errors == [], f"Torn reads detected: {errors}"


# ---------------------------------------------------------------------------
# Task 9: BTC bot persists last_intent on every check
# ---------------------------------------------------------------------------


class TestBTCIntentWrite:
    """`_check_signal` persists last_intent at the end of every check."""

    def test_writes_flat_intent_when_below_cross(self, tmp_db_path):
        # Bars trending DOWN: fast MA below slow MA, no golden cross.
        runner = _make_runner(tmp_db_path, bars=_make_daily_bars(n=250, trend="down"))
        runner._check_signal()
        raw = runner._state.get_state("mt5_btc:last_intent")
        assert raw is not None, "intent was not persisted"
        intent = json.loads(raw)
        assert intent["direction"] == "flat"
        assert intent["key_metric"]["name"] == "fast_ma"
        assert intent["threshold"]["name"] == "slow_ma"
        # Reason mentions waiting for crossover
        assert "cross" in intent["reason"].lower() or "MA" in intent["reason"]

    def test_writes_held_long_when_position_open(self, tmp_db_path):
        runner = _make_runner(
            tmp_db_path,
            bars=_make_daily_bars(n=250, trend="up"),
            position={"side": "long", "entry_price": 50000.0, "lots": 0.05},
        )
        runner._check_signal()
        intent = json.loads(runner._state.get_state("mt5_btc:last_intent"))
        assert intent["direction"] == "held_long"

    def test_writes_halted_intent_when_halted(self, tmp_db_path):
        runner = _make_runner(tmp_db_path, bars=_make_daily_bars(n=250, trend="down"))
        runner._halted = True
        runner._check_signal()
        intent = json.loads(runner._state.get_state("mt5_btc:last_intent"))
        assert intent["direction"] == "halted"

    def test_intent_write_failure_does_not_abort_check(self, tmp_db_path, monkeypatch):
        runner = _make_runner(tmp_db_path, bars=_make_daily_bars(n=250, trend="down"))
        # Patch the underlying state.set_state — write_intent's own try/except
        # is the safety net.
        def boom(*a, **k):
            raise RuntimeError("disk full")
        monkeypatch.setattr(runner._state, "set_state", boom)
        # Must NOT raise.
        runner._check_signal()

    def test_writes_degraded_intent_on_bar_fetch_failure(self, tmp_db_path, monkeypatch):
        runner = _make_runner(tmp_db_path)
        # Force the fetch to raise.
        def boom(*a, **k):
            raise RuntimeError("MT5 disconnected")
        monkeypatch.setattr(runner, "_fetch_daily_bars_with_source", boom)
        runner._check_signal()
        raw = runner._state.get_state("mt5_btc:last_intent")
        intent = json.loads(raw)
        assert intent["direction"] == "flat"
        assert "degraded" in intent["reason"].lower()
        assert "fetch" in intent["reason"].lower()


# ---------------------------------------------------------------------------
# _get_current_price bar fallback
# ---------------------------------------------------------------------------


def _mt5_shaped_bars(last_close: float, age_hours: float) -> pd.DataFrame:
    """Mimic MT5Adapter.get_bars: an int-indexed frame whose bar close time
    lives in a 'timestamp' COLUMN (not the index). bars.index[-1] is therefore
    an int, which is exactly what tripped the 2026-05-27 fallback crash."""
    last_ts = datetime.now(timezone.utc) - timedelta(hours=age_hours)
    ts = [last_ts - timedelta(hours=2), last_ts - timedelta(hours=1), last_ts]
    return pd.DataFrame(
        {
            "timestamp": pd.to_datetime(ts, utc=True),
            "open": [last_close - 10.0, last_close - 8.0, last_close - 5.0],
            "high": [last_close + 10.0, last_close + 12.0, last_close + 8.0],
            "low": [last_close - 20.0, last_close - 18.0, last_close - 15.0],
            "close": [last_close - 5.0, last_close - 2.0, last_close],
            "volume": [100, 100, 100],
        }
    )


def _bars_must_not_be_called(**kwargs):
    raise AssertionError("bar fallback should not run when a position price exists")


def test_get_current_price_uses_broker_position_price(tmp_db_path):
    """When the broker reports an open position with a price, use it directly."""
    runner = _make_runner(tmp_db_path)
    runner._broker = SimpleNamespace(
        get_position=lambda symbol: SimpleNamespace(current_price=73210.0),
        get_bars=_bars_must_not_be_called,
    )
    assert runner._get_current_price() == pytest.approx(73210.0)


def test_get_current_price_falls_back_to_fresh_mt5_bar_close(tmp_db_path):
    """Regression (2026-05-27 fail-closed halt): MT5Adapter.get_bars returns an
    int-indexed frame with the bar close time in a 'timestamp' COLUMN. The
    fallback must read that column, not bars.index[-1] (an int) -- the old code
    called int.replace(tzinfo=...) -> "'int' object has no attribute 'replace'"
    -> None -> 3 consecutive "price fetch" failures -> spurious fail-closed halt
    while the position was actually already gone."""
    runner = _make_runner(tmp_db_path)
    fresh = _mt5_shaped_bars(last_close=73000.0, age_hours=0.05)
    runner._broker = SimpleNamespace(
        get_position=lambda symbol: None,
        get_bars=lambda **kw: fresh,
    )
    assert runner._get_current_price() == pytest.approx(73000.0)


def test_get_current_price_rejects_stale_bar_fallback(tmp_db_path):
    """A bar older than 2h must not price stop checks (audit M14): return None
    rather than risk riding a real drawdown on a stale close."""
    runner = _make_runner(tmp_db_path)
    stale = _mt5_shaped_bars(last_close=73000.0, age_hours=5.0)
    runner._broker = SimpleNamespace(
        get_position=lambda symbol: None,
        get_bars=lambda **kw: stale,
    )
    assert runner._get_current_price() is None
