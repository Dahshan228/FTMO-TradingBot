from __future__ import annotations

"""Tests for src/broker/mock_adapter.py."""

from datetime import datetime

import pandas as pd
import pytest

from src.broker.adapter import BrokerAdapter
from src.broker.mock_adapter import MockAdapter


class TestMockAdapterBasics:
    def test_is_broker_adapter(self):
        adapter = MockAdapter(equity=100_000)
        assert isinstance(adapter, BrokerAdapter)

    def test_get_account(self):
        adapter = MockAdapter(equity=100_000)
        acct = adapter.get_account()
        assert acct.equity == 100_000
        assert acct.cash == 100_000
        assert acct.buying_power == 100_000

    def test_get_position_empty(self):
        adapter = MockAdapter(equity=100_000)
        pos = adapter.get_position("SPY")
        assert pos is None


class TestMockOrders:
    def test_submit_buy_order(self):
        adapter = MockAdapter(equity=100_000, fill_price=450.0)
        order = adapter.submit_order("buy", 10, "SPY")
        assert order.status == "filled"
        assert order.filled_qty == 10
        assert order.filled_avg_price == 450.0
        assert order.side == "buy"

    def test_buy_creates_position(self):
        adapter = MockAdapter(equity=100_000, fill_price=450.0)
        adapter.submit_order("buy", 10, "SPY")
        pos = adapter.get_position("SPY")
        assert pos is not None
        assert pos.qty == 10
        assert pos.side == "long"
        assert pos.avg_entry_price == 450.0

    def test_sell_creates_short_position(self):
        adapter = MockAdapter(equity=100_000, fill_price=450.0)
        adapter.submit_order("sell", 5, "SPY")
        pos = adapter.get_position("SPY")
        assert pos is not None
        assert pos.qty == 5
        assert pos.side == "short"

    def test_close_position_by_selling(self):
        adapter = MockAdapter(equity=100_000, fill_price=450.0)
        adapter.submit_order("buy", 10, "SPY")
        adapter.fill_price = 455.0
        adapter.submit_order("sell", 10, "SPY")
        pos = adapter.get_position("SPY")
        assert pos is None

    def test_order_history(self):
        adapter = MockAdapter(equity=100_000, fill_price=450.0)
        adapter.submit_order("buy", 10, "SPY")
        adapter.submit_order("sell", 10, "SPY")
        assert len(adapter.order_history) == 2

    def test_cancel_order(self):
        adapter = MockAdapter(equity=100_000, fill_price=450.0)
        adapter.cancel_order("fake-id")


class TestMockPartialClose:
    def test_partial_close_updates_unrealized_pnl(self):
        """Partial close must recompute unrealized_pnl for the remaining qty,
        not leave it at 0.0. This prevents test divergence with live behaviour."""
        adapter = MockAdapter(equity=100_000, fill_price=100.0)
        adapter.submit_order("buy", 10, "SPY")
        # Mark price moves up to 110
        adapter.set_mark_price("SPY", 110.0)
        pos_before = adapter.get_position("SPY")
        assert pos_before is not None
        assert pos_before.unrealized_pnl == pytest.approx(100.0)  # (110-100)*10

        # Partial close: sell 4 of 10
        adapter.fill_price = 110.0
        adapter.submit_order("sell", 4, "SPY")
        pos = adapter.get_position("SPY")
        assert pos is not None
        assert pos.qty == 6
        # Remaining 6 shares at mark 110, entry 100 → unrealized = (110-100)*6 = 60
        assert pos.unrealized_pnl == pytest.approx(60.0)

    def test_set_mark_price_updates_pnl(self):
        """set_mark_price must update current_price and unrealized_pnl."""
        adapter = MockAdapter(equity=100_000, fill_price=100.0)
        adapter.submit_order("buy", 5, "SPY")
        adapter.set_mark_price("SPY", 120.0)
        pos = adapter.get_position("SPY")
        assert pos is not None
        assert pos.current_price == pytest.approx(120.0)
        assert pos.unrealized_pnl == pytest.approx(100.0)  # (120-100)*5

    def test_set_mark_price_noop_when_no_position(self):
        """set_mark_price must not raise when there is no position."""
        adapter = MockAdapter(equity=100_000)
        adapter.set_mark_price("SPY", 500.0)  # should not raise

    def test_set_mark_price_short_position(self):
        """For a short position, rising price means negative unrealized PnL."""
        adapter = MockAdapter(equity=100_000, fill_price=100.0)
        adapter.submit_order("sell", 5, "SPY")
        adapter.set_mark_price("SPY", 110.0)
        pos = adapter.get_position("SPY")
        assert pos is not None
        assert pos.unrealized_pnl == pytest.approx(-50.0)  # (100-110)*5


class TestMockBars:
    def test_get_bars_from_preloaded(self):
        bars_df = pd.DataFrame({
            "timestamp": pd.date_range("2024-01-02", periods=5, freq="D"),
            "open": [100.0] * 5,
            "high": [101.0] * 5,
            "low": [99.0] * 5,
            "close": [100.5] * 5,
            "volume": [1_000_000] * 5,
        })
        adapter = MockAdapter(equity=100_000, bars=bars_df)
        result = adapter.get_bars("SPY", "15Min", datetime(2024, 1, 2))
        assert len(result) == 5
        assert list(result.columns) == ["timestamp", "open", "high", "low", "close", "volume"]

    def test_get_bars_empty_when_none_loaded(self):
        adapter = MockAdapter(equity=100_000)
        result = adapter.get_bars("SPY", "15Min", datetime(2024, 1, 2))
        assert len(result) == 0
