from __future__ import annotations

"""Tests for src/broker/adapter.py — data types and ABC contract."""

import pytest

from src.broker.adapter import (
    AccountInfo,
    BrokerAdapter,
    BrokerAPIError,
    BrokerPosition,
    Order,
    _is_no_position_error,
)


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


class _APIError(Exception):
    """Minimal stand-in for alpaca.common.exceptions.APIError with status_code."""

    def __init__(self, msg: str, status_code: int) -> None:
        super().__init__(msg)
        self.status_code = status_code


class TestNoPositionErrorDetection:
    def test_404_is_no_position(self):
        assert _is_no_position_error(_APIError("position does not exist", 404))

    def test_500_is_not_no_position(self):
        assert not _is_no_position_error(_APIError("internal server error", 500))

    def test_connection_error_is_not_no_position(self):
        assert not _is_no_position_error(ConnectionError("broker unreachable"))

    def test_message_heuristic_for_no_position(self):
        # Some versions raise a plain exception with the message only.
        assert _is_no_position_error(Exception("Position does not exist"))


class TestAlpacaAdapterGetPosition:
    """AlpacaAdapter.get_position must only return None when the broker
    explicitly reports 'no position'. Any other failure must raise
    BrokerAPIError so callers don't silently treat an outage as 'flat'."""

    def _make_adapter(self):
        # Build an AlpacaAdapter without going through __init__ (which needs
        # real API keys). We only exercise get_position.
        from src.broker.adapter import AlpacaAdapter

        a = AlpacaAdapter.__new__(AlpacaAdapter)
        a._retry_attempts = 1
        a._retry_backoff = 0.0

        class _Trading:
            def __init__(self, result):
                self._result = result

            def get_open_position(self, symbol):
                if isinstance(self._result, Exception):
                    raise self._result
                return self._result

        a._trading = None  # set per test via set_result
        a._data = None
        return a, _Trading

    def test_returns_none_on_404(self):
        a, Trading = self._make_adapter()
        a._trading = Trading(_APIError("position does not exist", 404))
        assert a.get_position("SPY") is None

    def test_raises_broker_api_error_on_500(self):
        a, Trading = self._make_adapter()
        a._trading = Trading(_APIError("boom", 500))
        with pytest.raises(BrokerAPIError):
            a.get_position("SPY")

    def test_raises_broker_api_error_on_network_failure(self):
        a, Trading = self._make_adapter()
        a._trading = Trading(ConnectionError("timeout"))
        with pytest.raises(BrokerAPIError):
            a.get_position("SPY")
