"""MT5BarStream + MT5OrderStream -- poll-based streams."""
from __future__ import annotations

from datetime import datetime, timezone
from types import SimpleNamespace

import numpy as np
import pytest


def _bar(time_s, open_=5500.0, high=5505.0, low=5498.0, close=5503.0, vol=1000):
    return (time_s, open_, high, low, close, vol, 0, 0)


def test_bar_stream_emits_when_new_bar_appears(mock_mt5):
    received = []

    def handler(bar):
        received.append(bar)

    bar_dtype = [
        ("time", "i8"), ("open", "f8"), ("high", "f8"), ("low", "f8"),
        ("close", "f8"), ("tick_volume", "i8"), ("spread", "i4"),
        ("real_volume", "i8"),
    ]
    bars_t1 = np.array([_bar(1714062600), _bar(1714063500)], dtype=bar_dtype)
    bars_t2 = np.array([_bar(1714063500), _bar(1714064400)], dtype=bar_dtype)
    mock_mt5.copy_rates_from_pos.side_effect = [bars_t1, bars_t2]

    from src.broker.mt5_stream import MT5BarStream
    stream = MT5BarStream(symbol="US500", timeframe="M15", poll_interval_s=0.01)
    stream.subscribe(handler)
    # Drive two polls explicitly (no thread)
    stream._poll_once()
    stream._poll_once()

    # Should have emitted the completed bar (timestamp 1714063500) once on second poll
    assert len(received) == 1
    assert received[0].timestamp == datetime.fromtimestamp(1714063500, timezone.utc)


def test_order_stream_detects_new_fill(mock_mt5):
    events = []
    mock_mt5.positions_get.side_effect = [
        (),
        (SimpleNamespace(
            ticket=999, symbol="US500", volume=0.10,
            type=mock_mt5.POSITION_TYPE_BUY, price_open=5500.0,
            price_current=5500.0, profit=0.0, magic=12345,
        ),),
    ]
    mock_mt5.history_orders_get.return_value = ()

    from src.broker.mt5_stream import MT5OrderStream
    stream = MT5OrderStream(symbol="US500", poll_interval_s=0.01)
    stream.subscribe(events.append)
    stream._poll_once()
    stream._poll_once()

    assert any(e.event_type == "fill" for e in events)
    fill = next(e for e in events if e.event_type == "fill")
    assert fill.order_id == "999"
    assert fill.qty == pytest.approx(0.10)


def test_order_stream_detects_position_close(mock_mt5):
    events = []
    pos = SimpleNamespace(
        ticket=999, symbol="US500", volume=0.10,
        type=mock_mt5.POSITION_TYPE_BUY, price_open=5500.0,
        price_current=5500.0, profit=0.0, magic=12345,
    )
    mock_mt5.positions_get.side_effect = [(pos,), ()]
    mock_mt5.history_orders_get.return_value = ()

    from src.broker.mt5_stream import MT5OrderStream
    stream = MT5OrderStream(symbol="US500", poll_interval_s=0.01)
    stream.subscribe(events.append)
    stream._poll_once()
    stream._poll_once()

    assert any(e.event_type == "close" for e in events)


def test_order_stream_detects_partial_fill(mock_mt5):
    events = []
    pos_full = SimpleNamespace(
        ticket=888, symbol="US500", volume=0.20,
        type=mock_mt5.POSITION_TYPE_BUY, price_open=5500.0,
        price_current=5510.0, profit=20.0, magic=99999,
    )
    pos_reduced = SimpleNamespace(
        ticket=888, symbol="US500", volume=0.10,
        type=mock_mt5.POSITION_TYPE_BUY, price_open=5500.0,
        price_current=5510.0, profit=10.0, magic=99999,
    )
    mock_mt5.positions_get.side_effect = [(pos_full,), (pos_reduced,)]
    mock_mt5.history_orders_get.return_value = ()

    from src.broker.mt5_stream import MT5OrderStream
    stream = MT5OrderStream(symbol="US500", poll_interval_s=0.01)
    stream.subscribe(events.append)
    stream._poll_once()
    stream._poll_once()

    assert any(e.event_type == "partial_fill" for e in events)
    pf = next(e for e in events if e.event_type == "partial_fill")
    assert pf.order_id == "888"
    assert pf.qty == pytest.approx(0.10)  # delta: 0.20 - 0.10


def test_bar_stream_run_returns_when_stopped(mock_mt5):
    import threading
    import time

    from src.broker.mt5_stream import MT5BarStream
    stream = MT5BarStream(symbol="US500", timeframe="M15", poll_interval_s=10.0)

    t = threading.Thread(target=stream.run)
    t.start()
    # Give it a moment to enter the wait
    time.sleep(0.05)
    stream.stop()
    t.join(timeout=2.0)
    assert not t.is_alive()


def test_order_stream_run_returns_when_stopped(mock_mt5):
    import threading
    import time

    from src.broker.mt5_stream import MT5OrderStream
    stream = MT5OrderStream(symbol="US500", poll_interval_s=10.0)

    t = threading.Thread(target=stream.run)
    t.start()
    time.sleep(0.05)
    stream.stop()
    t.join(timeout=2.0)
    assert not t.is_alive()
