from __future__ import annotations

"""Tests for BTCTrendRunner.

All tests use MockMT5Adapter (no real MT5 connection) and an in-memory
SQLite database.  APScheduler is never started -- scheduled methods are
called directly to keep tests fast and deterministic.
"""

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
    )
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

    runner = _make_runner(tmp_db_path, broker=broker)
    runner._fetch_daily_bars = lambda: bars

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

    runner = _make_runner(tmp_db_path, broker=broker)

    # Manually seed an open position.
    runner._position = {
        "entry_price": 50_000.0,
        "entry_atr_price": 1_000.0,
        "lots": 0.01,
        "broker_ref": "ticket123",
        "entry_time": datetime.now(timezone.utc),
        "sl_price": 47_000.0,
    }

    # Bars with flat/death-cross signal.
    runner._fetch_daily_bars = lambda: bars_down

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
# Import smoke test
# ---------------------------------------------------------------------------


def test_import():
    """BTCTrendRunner can be imported without a live MT5 connection."""
    from src.strategies.btc_runner import BTCTrendRunner  # noqa: F401
    assert BTCTrendRunner is not None
