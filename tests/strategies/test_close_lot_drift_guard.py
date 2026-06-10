from __future__ import annotations

"""Close-time lot-drift reconcile must be ticket-guarded (audit 2026-06-09).

On a hedging account with a scale-on-profit add-on open, ``get_position``
returns ``positions[0]`` — which can be the ADD-ON leg, not the main. The
runners' close path used to adopt that leg's (smaller) volume as
authoritative and submit a shrunken close-by-ticket against the MAIN
ticket, leaving a residual unmanaged main leg on the broker. With
``BrokerPosition.ref`` carrying the ticket, the close path adopts the
broker volume only when the read is for the leg being closed.
"""

from datetime import datetime, timezone
from unittest.mock import MagicMock

import pytest

from src.broker.adapter import BrokerPosition, Order


def _filled_order(qty: float) -> Order:
    return Order(
        id="exit-1", symbol="BTCUSD.sim", side="sell",
        qty=qty, filled_qty=qty, status="filled", filled_avg_price=50_000.0,
    )


def _btc_runner(tmp_path, broker):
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
        "risk": {"daily_loss_limit_pct": 0.03, "kill_switch_pct": 0.06},
    }
    return BTCTrendRunner(
        config=config, broker=broker,
        state_manager=state, notifier=MagicMock(),
    )


def _broker_with_position(*, ref: str | None, qty: float) -> MagicMock:
    broker = MagicMock()
    broker.get_position.return_value = BrokerPosition(
        symbol="BTCUSD.sim", qty=qty, side="long",
        avg_entry_price=48_000.0, current_price=50_000.0,
        unrealized_pnl=100.0, ref=ref,
    )
    broker.submit_order.return_value = _filled_order(qty)
    return broker


def _seed_main_position(runner, *, lots: float, broker_ref: str) -> None:
    runner._position = {
        "entry_price": 48_000.0,
        "entry_atr_price": 1_000.0,
        "lots": lots,
        "broker_ref": broker_ref,
        "entry_time": datetime.now(timezone.utc),
        "sl_price": 46_500.0,
    }


def test_btc_close_keeps_memory_lots_on_foreign_ticket(tmp_path):
    """get_position returned a DIFFERENT ticket (e.g. the add-on leg) —
    its volume must NOT shrink the main close."""
    broker = _broker_with_position(ref="222", qty=0.05)
    runner = _btc_runner(tmp_path, broker)
    _seed_main_position(runner, lots=0.10, broker_ref="111")

    runner._close_position(50_000.0, reason="death_cross")

    kwargs = broker.submit_order.call_args.kwargs
    assert kwargs["qty"] == pytest.approx(0.10)
    assert kwargs["position_ref"] == "111"
    assert runner._position is None


def test_btc_close_adopts_broker_qty_on_matching_ticket(tmp_path):
    """Same ticket but drifted volume (partial fill / manual GUI change):
    the broker's volume IS authoritative."""
    broker = _broker_with_position(ref="111", qty=0.07)
    runner = _btc_runner(tmp_path, broker)
    _seed_main_position(runner, lots=0.10, broker_ref="111")

    runner._close_position(50_000.0, reason="death_cross")

    kwargs = broker.submit_order.call_args.kwargs
    assert kwargs["qty"] == pytest.approx(0.07)


def test_btc_close_adopts_broker_qty_when_ref_unknown(tmp_path):
    """Adapters that don't expose tickets (ref=None) keep the legacy
    adopt-broker-qty behavior."""
    broker = _broker_with_position(ref=None, qty=0.07)
    runner = _btc_runner(tmp_path, broker)
    _seed_main_position(runner, lots=0.10, broker_ref="111")

    runner._close_position(50_000.0, reason="death_cross")

    kwargs = broker.submit_order.call_args.kwargs
    assert kwargs["qty"] == pytest.approx(0.07)


def _forex_runner(tmp_path, broker):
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
        "risk": {"daily_loss_limit_pct": 0.03, "kill_switch_pct": 0.06},
    }
    return ForexTrendRunner(
        config=config, broker=broker,
        state_manager=state, notifier=MagicMock(),
    )


def test_forex_close_keeps_memory_lots_on_foreign_ticket(tmp_path):
    broker = MagicMock()
    broker.get_position.return_value = BrokerPosition(
        symbol="GBPJPY.sim", qty=0.03, side="long",
        avg_entry_price=180.0, current_price=182.0,
        unrealized_pnl=50.0, ref="999",
    )
    broker.submit_order.return_value = Order(
        id="exit-2", symbol="GBPJPY.sim", side="sell",
        qty=0.10, filled_qty=0.10, status="filled", filled_avg_price=182.0,
    )
    runner = _forex_runner(tmp_path, broker)
    runner._positions["GBPJPY.sim"] = {
        "entry_price": 180.0, "entry_atr_price": 1.0,
        "atr_stop_mult": 2.0, "lots": 0.10, "size_pct": 0.10,
        "broker_ref": "777", "entry_time": datetime.now(timezone.utc),
        "sl_price": 178.0,
    }

    runner._close_position("GBPJPY.sim", 182.0, reason="death_cross")

    kwargs = broker.submit_order.call_args.kwargs
    assert kwargs["qty"] == pytest.approx(0.10)
    assert kwargs["position_ref"] == "777"
    assert runner._positions["GBPJPY.sim"] is None
