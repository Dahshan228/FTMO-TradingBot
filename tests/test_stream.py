from __future__ import annotations

"""Tests for src/broker/stream.py — BarAggregator and MockBarStream."""

from datetime import datetime
from unittest.mock import MagicMock

import pytest

from src.broker.stream import BarAggregator, MockBarStream, StreamBar


def _bar(ts: datetime, o: float, h: float, l: float, c: float, v: int = 100) -> StreamBar:
    return StreamBar(symbol="SPY", timestamp=ts, open=o, high=h, low=l, close=c, volume=v)


class TestBarAggregator:
    def test_emits_nothing_when_buffer_incomplete(self):
        agg = BarAggregator(timeframe_minutes=15)
        bar = _bar(datetime(2026, 4, 16, 9, 30), 500, 501, 499, 500.5)
        result = agg.push(bar)
        assert result is None

    def test_emits_rolled_up_bar_when_boundary_crossed(self):
        agg = BarAggregator(timeframe_minutes=15)
        # Four minute-bars inside the 9:30-9:45 window
        for i, (o, h, l, c, v) in enumerate([
            (500.0, 501.0, 499.0, 500.5, 100),
            (500.5, 502.0, 500.0, 501.5, 150),
            (501.5, 501.8, 500.8, 501.0, 200),
            (501.0, 503.0, 500.5, 502.5, 120),
        ]):
            result = agg.push(_bar(datetime(2026, 4, 16, 9, 30 + i), o, h, l, c, v))
            assert result is None

        # The first bar inside the next window triggers emission of the prior window
        final = agg.push(_bar(datetime(2026, 4, 16, 9, 45), 502.5, 503.0, 502.0, 502.8, 80))
        assert final is not None
        assert final.symbol == "SPY"
        # Open = first bar's open
        assert final.open == 500.0
        # High = max of highs
        assert final.high == 503.0
        # Low = min of lows
        assert final.low == 499.0
        # Close = last minute-bar's close inside the window
        assert final.close == 502.5
        # Volume = sum
        assert final.volume == 100 + 150 + 200 + 120
        # Timestamp = window open (9:30)
        assert final.timestamp == datetime(2026, 4, 16, 9, 30)

    def test_skips_symbol_mismatch(self):
        agg = BarAggregator(timeframe_minutes=15)
        agg.push(_bar(datetime(2026, 4, 16, 9, 30), 500, 501, 499, 500.5))
        wrong = StreamBar(symbol="QQQ", timestamp=datetime(2026, 4, 16, 9, 31),
                          open=400, high=401, low=399, close=400.5, volume=100)
        # Aggregator is per-symbol; caller shouldn't push wrong symbol, but if it does, we ignore
        result = agg.push(wrong)
        assert result is None

    def test_5min_rollup(self):
        agg = BarAggregator(timeframe_minutes=5)
        for i in range(4):
            out = agg.push(_bar(datetime(2026, 4, 16, 10, i), 500 + i, 501 + i, 499 + i, 500.5, 10))
            assert out is None
        # Fifth minute bar starts new window
        out = agg.push(_bar(datetime(2026, 4, 16, 10, 5), 505, 506, 504, 505.5, 10))
        assert out is not None
        assert out.timestamp == datetime(2026, 4, 16, 10, 0)

    def test_skips_across_window_gap(self):
        """If the stream gaps (e.g. no bars for 20 minutes), emit what we have and start fresh."""
        agg = BarAggregator(timeframe_minutes=15)
        agg.push(_bar(datetime(2026, 4, 16, 9, 30), 500, 501, 499, 500.5))
        agg.push(_bar(datetime(2026, 4, 16, 9, 31), 500.5, 502, 500, 501.5))
        # Jump forward 30 minutes — should emit the incomplete 9:30 window and start 10:00
        emitted = agg.push(_bar(datetime(2026, 4, 16, 10, 0), 505, 506, 504, 505.5))
        assert emitted is not None
        assert emitted.timestamp == datetime(2026, 4, 16, 9, 30)
        assert emitted.close == 501.5

    def test_drops_out_of_order_bar(self):
        """A late bar with a timestamp earlier than the current window must be
        silently dropped — aggregator state must be unchanged after the ignore."""
        agg = BarAggregator(timeframe_minutes=15)
        # Push 3 bars in the 9:30 window
        agg.push(_bar(datetime(2026, 4, 16, 9, 30), 500, 501, 499, 500.5))
        agg.push(_bar(datetime(2026, 4, 16, 9, 31), 501, 502, 500, 501.0))
        agg.push(_bar(datetime(2026, 4, 16, 9, 32), 501, 503, 500, 502.0))
        # Capture state before the stale bar
        state_high_before = agg._high
        state_volume_before = agg._volume
        state_close_before = agg._close
        # Push a bar from 9:15 (previous window — out of order)
        result = agg.push(_bar(datetime(2026, 4, 16, 9, 15), 490, 495, 488, 492.0, v=999))
        assert result is None, "Out-of-order bar must not trigger emission"
        # Aggregator state must be completely unchanged
        assert agg._high == state_high_before
        assert agg._volume == state_volume_before
        assert agg._close == state_close_before
        assert agg._window_start == datetime(2026, 4, 16, 9, 30)


class TestMockBarStream:
    def test_emit_delivers_to_handler(self):
        stream = MockBarStream()
        received = []
        stream.subscribe(["SPY"], received.append)
        bar = _bar(datetime(2026, 4, 16, 9, 30), 500, 501, 499, 500.5)
        stream.emit(bar)
        assert received == [bar]

    def test_emit_without_subscribe_is_noop(self):
        stream = MockBarStream()
        stream.emit(_bar(datetime(2026, 4, 16, 9, 30), 500, 501, 499, 500.5))
        # no exception, no receivers

    def test_only_subscribed_symbols_delivered(self):
        stream = MockBarStream()
        received = []
        stream.subscribe(["SPY"], received.append)
        bar_spy = _bar(datetime(2026, 4, 16, 9, 30), 500, 501, 499, 500.5)
        bar_qqq = StreamBar(symbol="QQQ", timestamp=datetime(2026, 4, 16, 9, 30),
                            open=400, high=401, low=399, close=400.5, volume=100)
        stream.emit(bar_spy)
        stream.emit(bar_qqq)
        assert received == [bar_spy]

    def test_stop_is_idempotent(self):
        stream = MockBarStream()
        stream.stop()
        stream.stop()  # no exception
