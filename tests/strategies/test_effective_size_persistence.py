from __future__ import annotations

"""Effective (consensus-scaled) size must be the persisted/reported size.

When consensus sizing shrinks an entry (e.g. 0.5x), the lots actually
traded reflect the EFFECTIVE size — but the runners persisted the BASE
size_pct and reported exit P&L off it. That (a) overstates forex exposure
in the combined-exposure cap read (size_pct is its authoritative input)
and (b) misreports Discord exit P&L by the inverse of the multiplier.
Audit 2026-06-09; matters in practice now that the consensus staleness fix
lets multipliers < 1.0 actually occur in live.
"""

from datetime import datetime, timezone
from unittest.mock import MagicMock, patch

import pytest

from src.broker.adapter import AccountInfo, BrokerPosition, Order


def _btc_runner(tmp_path, broker, *, consensus_enabled: bool = False):
    from src.broker.state import StateManager
    from src.data.database import Database
    from src.strategies.btc_runner import BTCTrendRunner

    db_path = str(tmp_path / "test.db")
    db = Database(db_path)
    db.create_tables()
    state = StateManager(db, provider="mt5_btc")
    config = {
        "broker": {
            "provider": "mt5",
            "mt5": {"symbol": "US500.sim", "challenge_initial_balance": 100_000,
                    "profit_target_pct": 0.10},
            "btc": {"symbol": "BTCUSD.sim", "timeframe": "D1",
                    "position_size_pct": 0.10, "atr_stop_mult": 3.0,
                    "fast_ma_window": 50, "slow_ma_window": 200},
        },
        "data": {"db_path": db_path},
        "risk": {
            "daily_loss_limit_pct": 0.03,
            "kill_switch_pct": 0.06,
            "combined_exposure_cap_pct": 0.60,
            "consensus_sizing_enabled": consensus_enabled,
        },
    }
    notifier = MagicMock()
    runner = BTCTrendRunner(
        config=config, broker=broker,
        state_manager=state, notifier=notifier,
    )
    return runner, notifier


def test_btc_entry_persists_effective_size_pct(tmp_path):
    """Under a 0.5x consensus multiplier the position dict must carry the
    EFFECTIVE size (0.05), not the base 0.10."""
    from src.broker.mock_mt5_adapter import MockMT5Adapter

    broker = MockMT5Adapter(
        symbol="BTCUSD.sim", initial_equity=100_000.0, price=50_000.0,
        volume_min=0.01, volume_step=0.01, contract_size_per_lot=1.0,
    )
    runner, _ = _btc_runner(tmp_path, broker, consensus_enabled=True)

    with patch(
        "src.risk.consensus_sizing.compute_consensus_multiplier_safe",
        return_value=0.5,
    ):
        runner._enter_long(50_000.0, 1_000.0)

    assert runner._position is not None
    assert runner._position["size_pct"] == pytest.approx(0.05)


def test_btc_close_reports_pnl_at_actual_entered_size(tmp_path):
    """Exit P&L notification must use the size the entry ACTUALLY traded
    (stored size_pct), not the base config size."""
    broker = MagicMock()
    broker.get_position.return_value = BrokerPosition(
        symbol="BTCUSD.sim", qty=0.10, side="long",
        avg_entry_price=48_000.0, current_price=50_000.0,
        unrealized_pnl=200.0, ref="111",
    )
    broker.submit_order.return_value = Order(
        id="exit-1", symbol="BTCUSD.sim", side="sell",
        qty=0.10, filled_qty=0.10, status="filled",
        filled_avg_price=50_000.0,
    )
    runner, notifier = _btc_runner(tmp_path, broker)
    runner._position = {
        "entry_price": 48_000.0, "entry_atr_price": 1_000.0,
        "lots": 0.10, "size_pct": 0.05, "broker_ref": "111",
        "entry_time": datetime.now(timezone.utc), "sl_price": 46_500.0,
    }

    runner._close_position(50_000.0, reason="death_cross")

    trade = notifier.send_trade.call_args.args[0]
    expected = (50_000.0 - 48_000.0) / 48_000.0 * 0.05
    assert trade["pnl"] == pytest.approx(expected)


def test_btc_close_pnl_falls_back_to_base_size_for_legacy_positions(tmp_path):
    """Positions persisted before this fix carry no size_pct — fall back to
    the configured base size."""
    broker = MagicMock()
    broker.get_position.return_value = BrokerPosition(
        symbol="BTCUSD.sim", qty=0.10, side="long",
        avg_entry_price=48_000.0, current_price=50_000.0,
        unrealized_pnl=200.0, ref="111",
    )
    broker.submit_order.return_value = Order(
        id="exit-1", symbol="BTCUSD.sim", side="sell",
        qty=0.10, filled_qty=0.10, status="filled",
        filled_avg_price=50_000.0,
    )
    runner, notifier = _btc_runner(tmp_path, broker)
    runner._position = {
        "entry_price": 48_000.0, "entry_atr_price": 1_000.0,
        "lots": 0.10, "broker_ref": "111",
        "entry_time": datetime.now(timezone.utc), "sl_price": 46_500.0,
    }

    runner._close_position(50_000.0, reason="death_cross")

    trade = notifier.send_trade.call_args.args[0]
    expected = (50_000.0 - 48_000.0) / 48_000.0 * 0.10
    assert trade["pnl"] == pytest.approx(expected)


def _forex_runner(tmp_path, broker, *, consensus_enabled: bool = False):
    from src.broker.state import StateManager
    from src.data.database import Database
    from src.strategies.forex_runner import ForexTrendRunner

    db_path = str(tmp_path / "test.db")
    db = Database(db_path)
    db.create_tables()
    state = StateManager(db, provider="mt5_forex")
    config = {
        "broker": {
            "provider": "mt5",
            "mt5": {"symbol": "US500.sim", "challenge_initial_balance": 100_000,
                    "profit_target_pct": 0.10},
            "forex": {
                "pairs": [
                    {"symbol": "GBPJPY.sim", "fast_ma_window": 5,
                     "slow_ma_window": 20, "atr_stop_mult": 2.0,
                     "position_size_pct": 0.10},
                ],
                "timeframe": "D1",
            },
        },
        "data": {"db_path": db_path},
        "risk": {
            "daily_loss_limit_pct": 0.03,
            "kill_switch_pct": 0.06,
            "combined_exposure_cap_pct": 0.60,
            "consensus_sizing_enabled": consensus_enabled,
        },
    }
    notifier = MagicMock()
    runner = ForexTrendRunner(
        config=config, broker=broker,
        state_manager=state, notifier=notifier,
    )
    return runner, notifier


def test_forex_entry_persists_effective_size_pct(tmp_path):
    """size_pct is the combined-exposure cap's authoritative input for
    forex — it must reflect the consensus-scaled size actually traded."""
    broker = MagicMock()
    broker.get_account.return_value = AccountInfo(
        equity=100_000.0, cash=100_000.0, buying_power=100_000.0,
    )
    broker.quantize_size.return_value = 0.04
    broker.submit_order.return_value = Order(
        id="entry-1", symbol="GBPJPY.sim", side="buy",
        qty=0.04, filled_qty=0.04, status="filled", filled_avg_price=180.0,
    )
    runner, _ = _forex_runner(tmp_path, broker, consensus_enabled=True)

    with patch(
        "src.risk.consensus_sizing.compute_consensus_multiplier_safe",
        return_value=0.5,
    ), patch(
        "src.strategies.forex_runner._is_forex_market_open",
        return_value=True,
    ):
        runner._enter_long("GBPJPY.sim", 180.0, 1.0, 2.0)

    pos = runner._positions["GBPJPY.sim"]
    assert pos is not None
    assert pos["size_pct"] == pytest.approx(0.05)


def test_forex_close_reports_pnl_at_actual_entered_size(tmp_path):
    broker = MagicMock()
    broker.get_position.return_value = BrokerPosition(
        symbol="GBPJPY.sim", qty=0.04, side="long",
        avg_entry_price=180.0, current_price=183.6,
        unrealized_pnl=100.0, ref="777",
    )
    broker.submit_order.return_value = Order(
        id="exit-2", symbol="GBPJPY.sim", side="sell",
        qty=0.04, filled_qty=0.04, status="filled", filled_avg_price=183.6,
    )
    runner, notifier = _forex_runner(tmp_path, broker)
    runner._positions["GBPJPY.sim"] = {
        "entry_price": 180.0, "entry_atr_price": 1.0,
        "atr_stop_mult": 2.0, "lots": 0.04, "size_pct": 0.05,
        "broker_ref": "777", "entry_time": datetime.now(timezone.utc),
        "sl_price": 178.0,
    }

    runner._close_position("GBPJPY.sim", 183.6, reason="death_cross")

    trade = notifier.send_trade.call_args.args[0]
    expected = (183.6 - 180.0) / 180.0 * 0.05
    assert trade["pnl"] == pytest.approx(expected)
