from __future__ import annotations

"""Tests for src/broker/adapter.py — data types and ABC contract."""

import pytest

from src.broker.adapter import BrokerAdapter, Order, BrokerPosition, AccountInfo


class TestDataTypes:
    def test_order_fields(self):
        order = Order(
            id="order-123",
            symbol="SPY",
            side="buy",
            qty=10,
            filled_qty=10,
            status="filled",
            filled_avg_price=450.50,
        )
        assert order.id == "order-123"
        assert order.symbol == "SPY"
        assert order.side == "buy"
        assert order.qty == 10
        assert order.filled_qty == 10
        assert order.status == "filled"
        assert order.filled_avg_price == 450.50

    def test_broker_position_fields(self):
        pos = BrokerPosition(
            symbol="SPY",
            qty=10,
            side="long",
            avg_entry_price=450.0,
            current_price=455.0,
            unrealized_pnl=50.0,
        )
        assert pos.symbol == "SPY"
        assert pos.qty == 10
        assert pos.side == "long"

    def test_account_info_fields(self):
        acct = AccountInfo(
            equity=100_000.0,
            cash=50_000.0,
            buying_power=200_000.0,
        )
        assert acct.equity == 100_000.0
        assert acct.cash == 50_000.0

    def test_abc_cannot_instantiate(self):
        with pytest.raises(TypeError):
            BrokerAdapter()
