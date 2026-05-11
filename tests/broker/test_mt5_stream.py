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
    # Two empty polls required to confirm the close (audit H2 transient-blip
    # tolerance via _MISSING_TICKET_CLOSE_THRESHOLD=2).
    mock_mt5.positions_get.side_effect = [(pos,), (), ()]
    mock_mt5.history_orders_get.return_value = ()
    mock_mt5.history_deals_get.return_value = ()

    from src.broker.mt5_stream import MT5OrderStream
    stream = MT5OrderStream(symbol="US500", poll_interval_s=0.01)
    stream.subscribe(events.append)
    stream._poll_once()
    stream._poll_once()
    stream._poll_once()  # 2 empty polls required to confirm close

    assert any(e.event_type == "close" for e in events)


def test_order_stream_close_uses_history_deal_price(mock_mt5):
    """When a position disappears, the close event must carry the actual
    fill price from mt5.history_deals_get(position=<ticket>) -- not the
    last-polled price_current, which is up to one poll-interval stale.

    Without this, downstream P&L booking picks up a 2-4 second stale price
    and silently misreports realized P&L on every broker-side TP/SL fill.
    """
    DEAL_ENTRY_OUT = 1
    DEAL_TYPE_SELL = 1  # opposite of opening BUY
    events = []
    pos = SimpleNamespace(
        ticket=999, symbol="US500", volume=0.10,
        type=mock_mt5.POSITION_TYPE_BUY, price_open=5500.0,
        price_current=5500.0, profit=0.0, magic=12345,
    )
    # Two empty polls required to confirm the close (audit H2 transient-blip
    # tolerance via _MISSING_TICKET_CLOSE_THRESHOLD=2).
    mock_mt5.positions_get.side_effect = [(pos,), (), ()]
    # The OUT deal that closed the position -- broker actually filled at 5520.0,
    # which differs from the last-polled price_current of 5500.0.
    out_deal = SimpleNamespace(
        ticket=1234567, position_id=999, entry=DEAL_ENTRY_OUT,
        type=DEAL_TYPE_SELL, price=5520.0, volume=0.10,
        profit=20.0, time=1714063500,
    )
    mock_mt5.history_deals_get.return_value = (out_deal,)

    from src.broker.mt5_stream import MT5OrderStream
    stream = MT5OrderStream(symbol="US500", poll_interval_s=0.01)
    stream.subscribe(events.append)
    stream._poll_once()
    stream._poll_once()
    stream._poll_once()  # 2 empty polls required to confirm close

    close_ev = next(e for e in events if e.event_type == "close")
    assert close_ev.filled_avg_price == pytest.approx(5520.0)
    # history_deals_get must be called with position keyword matching the ticket.
    mock_mt5.history_deals_get.assert_called_with(position=999)


def test_order_stream_close_falls_back_when_history_empty(mock_mt5):
    """If history_deals_get returns nothing (or None), fall back to the
    last-polled price_current rather than dropping the event."""
    events = []
    pos = SimpleNamespace(
        ticket=777, symbol="US500", volume=0.10,
        type=mock_mt5.POSITION_TYPE_BUY, price_open=5500.0,
        price_current=5510.0, profit=10.0, magic=12345,
    )
    # Two empty polls required to confirm the close (audit H2 transient-blip
    # tolerance via _MISSING_TICKET_CLOSE_THRESHOLD=2).
    mock_mt5.positions_get.side_effect = [(pos,), (), ()]
    mock_mt5.history_deals_get.return_value = ()

    from src.broker.mt5_stream import MT5OrderStream
    stream = MT5OrderStream(symbol="US500", poll_interval_s=0.01)
    stream.subscribe(events.append)
    stream._poll_once()
    stream._poll_once()
    stream._poll_once()  # 2 empty polls required to confirm close

    close_ev = next(e for e in events if e.event_type == "close")
    assert close_ev.filled_avg_price == pytest.approx(5510.0)


def test_order_stream_close_handles_history_none(mock_mt5):
    """history_deals_get can return None (broker error). Treat as empty."""
    events = []
    pos = SimpleNamespace(
        ticket=778, symbol="US500", volume=0.10,
        type=mock_mt5.POSITION_TYPE_BUY, price_open=5500.0,
        price_current=5505.0, profit=5.0, magic=12345,
    )
    # Two empty polls required to confirm the close (audit H2 transient-blip
    # tolerance via _MISSING_TICKET_CLOSE_THRESHOLD=2).
    mock_mt5.positions_get.side_effect = [(pos,), (), ()]
    mock_mt5.history_deals_get.return_value = None

    from src.broker.mt5_stream import MT5OrderStream
    stream = MT5OrderStream(symbol="US500", poll_interval_s=0.01)
    stream.subscribe(events.append)
    stream._poll_once()
    stream._poll_once()
    stream._poll_once()  # 2 empty polls required to confirm close

    close_ev = next(e for e in events if e.event_type == "close")
    assert close_ev.filled_avg_price == pytest.approx(5505.0)


def test_order_stream_close_picks_latest_out_deal_when_multiple(mock_mt5):
    """Partial closes leave multiple OUT deals. Use the LAST one (most recent)
    so the price reflects the final close, not an earlier partial fill."""
    DEAL_ENTRY_IN = 0
    DEAL_ENTRY_OUT = 1
    events = []
    pos = SimpleNamespace(
        ticket=555, symbol="US500", volume=0.20,
        type=mock_mt5.POSITION_TYPE_BUY, price_open=5500.0,
        price_current=5505.0, profit=0.0, magic=12345,
    )
    # Two empty polls required to confirm the close (audit H2 transient-blip
    # tolerance via _MISSING_TICKET_CLOSE_THRESHOLD=2).
    mock_mt5.positions_get.side_effect = [(pos,), (), ()]
    in_deal = SimpleNamespace(
        ticket=1, position_id=555, entry=DEAL_ENTRY_IN,
        type=0, price=5500.0, volume=0.20, profit=0.0, time=1714060000,
    )
    out_partial = SimpleNamespace(
        ticket=2, position_id=555, entry=DEAL_ENTRY_OUT,
        type=1, price=5510.0, volume=0.10, profit=10.0, time=1714062000,
    )
    out_final = SimpleNamespace(
        ticket=3, position_id=555, entry=DEAL_ENTRY_OUT,
        type=1, price=5525.0, volume=0.10, profit=25.0, time=1714063500,
    )
    mock_mt5.history_deals_get.return_value = (in_deal, out_partial, out_final)

    from src.broker.mt5_stream import MT5OrderStream
    stream = MT5OrderStream(symbol="US500", poll_interval_s=0.01)
    stream.subscribe(events.append)
    stream._poll_once()
    stream._poll_once()
    stream._poll_once()  # 2 empty polls required to confirm close

    close_ev = next(e for e in events if e.event_type == "close")
    assert close_ev.filled_avg_price == pytest.approx(5525.0)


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
    mock_mt5.history_deals_get.return_value = ()

    from src.broker.mt5_stream import MT5OrderStream
    stream = MT5OrderStream(symbol="US500", poll_interval_s=0.01)
    stream.subscribe(events.append)
    stream._poll_once()
    stream._poll_once()

    assert any(e.event_type == "partial_fill" for e in events)
    pf = next(e for e in events if e.event_type == "partial_fill")
    assert pf.order_id == "888"
    assert pf.qty == pytest.approx(0.10)  # delta: 0.20 - 0.10


def test_order_stream_partial_fill_uses_history_deal_price(mock_mt5):
    """Partial closes (volume reduction without disappearance) must use the
    actual fill price from mt5.history_deals_get, not the stale price_current
    cache. Same correctness concern as the full-close path: P&L booking on
    partial trailing-stop or dashboard partial-close events would otherwise
    misreport realized fractional P&L."""
    DEAL_ENTRY_OUT = 1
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
    out_deal = SimpleNamespace(
        ticket=2, position_id=888, entry=DEAL_ENTRY_OUT,
        type=1, price=5525.0, volume=0.10, profit=12.5, time=1714063500,
    )
    mock_mt5.history_deals_get.return_value = (out_deal,)

    from src.broker.mt5_stream import MT5OrderStream
    stream = MT5OrderStream(symbol="US500", poll_interval_s=0.01)
    stream.subscribe(events.append)
    stream._poll_once()
    stream._poll_once()

    pf = next(e for e in events if e.event_type == "partial_fill")
    assert pf.filled_avg_price == pytest.approx(5525.0)


def test_order_stream_partial_fill_falls_back_when_history_empty(mock_mt5):
    """If no OUT deal is in history yet, fall back to price_current — emit
    the partial event rather than dropping it."""
    events = []
    pos_full = SimpleNamespace(
        ticket=889, symbol="US500", volume=0.20,
        type=mock_mt5.POSITION_TYPE_BUY, price_open=5500.0,
        price_current=5512.0, profit=24.0, magic=99999,
    )
    pos_reduced = SimpleNamespace(
        ticket=889, symbol="US500", volume=0.10,
        type=mock_mt5.POSITION_TYPE_BUY, price_open=5500.0,
        price_current=5512.0, profit=12.0, magic=99999,
    )
    mock_mt5.positions_get.side_effect = [(pos_full,), (pos_reduced,)]
    mock_mt5.history_deals_get.return_value = ()

    from src.broker.mt5_stream import MT5OrderStream
    stream = MT5OrderStream(symbol="US500", poll_interval_s=0.01)
    stream.subscribe(events.append)
    stream._poll_once()
    stream._poll_once()

    pf = next(e for e in events if e.event_type == "partial_fill")
    assert pf.filled_avg_price == pytest.approx(5512.0)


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


# ---------------------------------------------------------------------------
# Phantom-close protection (audit H2: transient empty positions_get)
# ---------------------------------------------------------------------------


def test_order_stream_does_not_emit_close_on_single_empty_poll(mock_mt5):
    """A transient empty positions_get poll (broker reconnect blip, etc.) must
    NOT emit a synthetic close+re-fill pair. Audit H2: previously
    `_known_positions = current` was unconditional, so any single empty
    response would generate a phantom round-trip in order_events."""
    events = []
    pos = SimpleNamespace(
        ticket=777, symbol="US500", volume=0.10,
        type=mock_mt5.POSITION_TYPE_BUY, price_open=5500.0,
        price_current=5505.0, profit=0.0, magic=12345,
    )
    # Poll 1: position present. Poll 2: empty (transient). Poll 3: position back.
    mock_mt5.positions_get.side_effect = [(pos,), (), (pos,)]
    mock_mt5.history_deals_get.return_value = None

    from src.broker.mt5_stream import MT5OrderStream
    stream = MT5OrderStream(symbol="US500", poll_interval_s=0.01)
    stream.subscribe(events.append)
    stream._poll_once()  # fill
    stream._poll_once()  # transient empty — must NOT emit close
    stream._poll_once()  # position back — must NOT emit a second fill

    close_events = [e for e in events if e.event_type == "close"]
    fill_events = [e for e in events if e.event_type == "fill"]
    assert close_events == [], (
        f"Single empty poll must not synthesize a close, got: "
        f"{[(e.event_type, e.order_id) for e in events]}"
    )
    assert len(fill_events) == 1, (
        f"Expected exactly one fill (the initial open), got {len(fill_events)}"
    )


def test_order_stream_emits_close_after_threshold_empty_polls(mock_mt5):
    """When a ticket is absent for N consecutive polls, the position has
    really closed. Emit the close then. Threshold defaults to 3 polls."""
    events = []
    pos = SimpleNamespace(
        ticket=888, symbol="US500", volume=0.10,
        type=mock_mt5.POSITION_TYPE_BUY, price_open=5500.0,
        price_current=5505.0, profit=0.0, magic=12345,
    )
    mock_mt5.positions_get.side_effect = [(pos,), (), (), ()]
    mock_mt5.history_deals_get.return_value = None

    from src.broker.mt5_stream import MT5OrderStream
    stream = MT5OrderStream(symbol="US500", poll_interval_s=0.01)
    stream.subscribe(events.append)
    stream._poll_once()  # fill
    stream._poll_once()  # missing 1
    stream._poll_once()  # missing 2
    stream._poll_once()  # missing 3 -> close fires

    close_events = [e for e in events if e.event_type == "close"]
    assert len(close_events) == 1, (
        f"Expected exactly one close after threshold empty polls, got: "
        f"{[(e.event_type, e.order_id) for e in events]}"
    )
