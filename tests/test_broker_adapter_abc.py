"""ABC extensions: modify_stops + quantize_size."""
from __future__ import annotations

from src.broker.mock_adapter import MockAdapter


def test_default_modify_stops_is_noop():
    """The ABC default keep stops in software -- modify_stops is intentionally a no-op.

    MockAdapter inherits the BrokerAdapter base implementation (same as Alpaca).
    MT5Adapter overrides with a broker-side SLTP call.
    """
    adapter = MockAdapter(equity=100_000.0)
    # Should not raise; should not affect any state.
    adapter.modify_stops(position_ref="dummy", sl=100.0, tp=110.0)


def test_mock_quantize_size_returns_integer_shares():
    """MockAdapter mirrors AlpacaAdapter: quantize_size = int(notional / price)."""
    adapter = MockAdapter(equity=100_000.0)
    # 5% of $100k @ $400 -> 12 shares (int floor)
    qty = adapter.quantize_size(size_frac=0.05, equity=100_000.0, price=400.0)
    assert qty == 12.0  # returned as float for ABC consistency, but integer-valued


def test_quantize_size_below_one_share_is_zero():
    """Zero shares means below-min -- caller should skip the entry."""
    adapter = MockAdapter(equity=100.0)
    qty = adapter.quantize_size(size_frac=0.001, equity=100.0, price=400.0)
    assert qty == 0.0
