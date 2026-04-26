"""MockMT5Adapter -- used by every MT5 unit test downstream."""
from __future__ import annotations

from datetime import datetime, timezone

import pandas as pd
import pytest

from src.broker.mock_mt5_adapter import MockMT5Adapter
from src.broker.adapter import BrokerAPIError


def _make_adapter() -> MockMT5Adapter:
    return MockMT5Adapter(
        symbol="US500",
        initial_equity=100_000.0,
        contract_size_per_lot=1.0,
        volume_min=0.01,
        volume_step=0.01,
        price=5500.0,
    )


def test_get_account_returns_initial_equity():
    a = _make_adapter()
    acct = a.get_account()
    assert acct.equity == 100_000.0


def test_get_position_when_flat_returns_none():
    a = _make_adapter()
    assert a.get_position("US500") is None


def test_quantize_size_rounds_down_to_lot_step():
    a = _make_adapter()
    # 5% x $100k @ 5500 / contract_size 1.0 = 0.909 raw lots -> floor to 0.90
    lots = a.quantize_size(size_frac=0.05, equity=100_000.0, price=5500.0)
    assert lots == pytest.approx(0.90)


def test_quantize_size_below_min_returns_zero():
    a = _make_adapter()
    # tiny size that produces < 0.01 lots
    lots = a.quantize_size(size_frac=0.0001, equity=100_000.0, price=5500.0)
    assert lots == 0.0


def test_submit_buy_with_sl_tp_creates_position():
    a = _make_adapter()
    order = a.submit_order(
        side="buy", qty=0.10, symbol="US500",
        sl=5450.0, tp=5600.0,
    )
    assert order.status == "filled"
    assert order.filled_qty == pytest.approx(0.10)
    assert order.filled_avg_price == 5500.0

    pos = a.get_position("US500")
    assert pos is not None
    assert pos.side == "long"
    assert pos.qty == pytest.approx(0.10)
    # SL/TP should be tracked on the mock position
    assert a.position_sl == 5450.0
    assert a.position_tp == 5600.0


def test_modify_stops_updates_position():
    a = _make_adapter()
    a.submit_order(side="buy", qty=0.10, symbol="US500", sl=5450.0, tp=5600.0)
    a.modify_stops(position_ref=a.last_position_ref, sl=5470.0, tp=5610.0)
    assert a.position_sl == 5470.0
    assert a.position_tp == 5610.0


def test_get_bars_returns_seeded_data():
    a = _make_adapter()
    seed = pd.DataFrame([
        {"timestamp": datetime(2026, 4, 25, 14, 30, tzinfo=timezone.utc),
         "open": 5500.0, "high": 5505.0, "low": 5498.0, "close": 5503.0, "volume": 1000},
    ])
    a.seed_bars(seed)
    bars = a.get_bars("US500", "M15", datetime(2026, 4, 25, tzinfo=timezone.utc))
    assert len(bars) == 1
    assert bars.iloc[0]["close"] == 5503.0


def test_simulate_disconnect_raises_on_next_call():
    a = _make_adapter()
    a.simulate_disconnect()
    with pytest.raises(BrokerAPIError):
        a.get_account()
