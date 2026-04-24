from __future__ import annotations

"""Tests for src/broker/news_gate.py."""

import json
import tempfile
from datetime import datetime
from pathlib import Path

import pytest

from src.broker.news_gate import NewsGate


def _write_calendar(events: list[dict]) -> str:
    """Write events to a temp JSON file and return the path."""
    tmp = tempfile.NamedTemporaryFile(mode="w", suffix=".json", delete=False)
    json.dump(events, tmp)
    tmp.close()
    return tmp.name


SAMPLE_EVENTS = [
    {"date": "2026-05-07", "time": "14:00", "event": "FOMC Decision", "impact": "high"},
    {"date": "2026-05-13", "time": "08:30", "event": "CPI", "impact": "high"},
    {"date": "2026-05-15", "time": "10:00", "event": "Retail Sales", "impact": "medium"},
]


class TestNewsGateBlocking:
    def test_blocks_before_high_impact_event(self):
        path = _write_calendar(SAMPLE_EVENTS)
        gate = NewsGate(path, block_before_min=30, block_after_min=15)
        ts = datetime(2026, 5, 7, 13, 40)
        blocked, event = gate.should_block(ts)
        assert blocked is True
        assert "FOMC" in event

    def test_blocks_after_high_impact_event(self):
        path = _write_calendar(SAMPLE_EVENTS)
        gate = NewsGate(path, block_before_min=30, block_after_min=15)
        ts = datetime(2026, 5, 7, 14, 10)
        blocked, event = gate.should_block(ts)
        assert blocked is True
        assert "FOMC" in event

    def test_allows_outside_window(self):
        path = _write_calendar(SAMPLE_EVENTS)
        gate = NewsGate(path, block_before_min=30, block_after_min=15)
        ts = datetime(2026, 5, 7, 12, 0)
        blocked, event = gate.should_block(ts)
        assert blocked is False
        assert event == ""

    def test_ignores_medium_impact(self):
        path = _write_calendar(SAMPLE_EVENTS)
        gate = NewsGate(path, block_before_min=30, block_after_min=15)
        ts = datetime(2026, 5, 15, 10, 0)
        blocked, event = gate.should_block(ts)
        assert blocked is False

    def test_exact_boundary_before(self):
        path = _write_calendar(SAMPLE_EVENTS)
        gate = NewsGate(path, block_before_min=30, block_after_min=15)
        ts = datetime(2026, 5, 7, 13, 30)
        blocked, event = gate.should_block(ts)
        assert blocked is True

    def test_exact_boundary_after(self):
        path = _write_calendar(SAMPLE_EVENTS)
        gate = NewsGate(path, block_before_min=30, block_after_min=15)
        ts = datetime(2026, 5, 7, 14, 15)
        blocked, event = gate.should_block(ts)
        assert blocked is True

    def test_one_second_past_boundary(self):
        path = _write_calendar(SAMPLE_EVENTS)
        gate = NewsGate(path, block_before_min=30, block_after_min=15)
        ts = datetime(2026, 5, 7, 14, 15, 1)
        blocked, event = gate.should_block(ts)
        assert blocked is False


class TestNewsGateEdgeCases:
    def test_empty_calendar(self):
        path = _write_calendar([])
        gate = NewsGate(path, block_before_min=30, block_after_min=15)
        ts = datetime(2026, 5, 7, 14, 0)
        blocked, event = gate.should_block(ts)
        assert blocked is False

    def test_missing_calendar_file_fails_closed(self):
        """Missing calendar must block entries, not silently fail open.
        Rationale: a missing calendar file previously let the bot trade
        through FOMC/CPI with only a log warning."""
        gate = NewsGate("/nonexistent/path.json", block_before_min=30, block_after_min=15)
        assert gate.is_loaded is False
        assert gate.load_error != ""
        ts = datetime(2026, 5, 7, 14, 0)
        blocked, event = gate.should_block(ts)
        assert blocked is True
        assert event == "calendar_unavailable"

    def test_corrupt_calendar_file_fails_closed(self):
        """Malformed JSON must block entries for the same reason."""
        tmp = tempfile.NamedTemporaryFile(mode="w", suffix=".json", delete=False)
        tmp.write("{not valid json")
        tmp.close()
        gate = NewsGate(tmp.name, block_before_min=30, block_after_min=15)
        assert gate.is_loaded is False
        blocked, event = gate.should_block(datetime(2026, 5, 7, 14, 0))
        assert blocked is True
        assert event == "calendar_unavailable"

    def test_reload_recovers_from_failure(self):
        """After a failed load, a successful reload flips back to normal
        operation. Matches the dashboard 'refresh_calendar' workflow."""
        gate = NewsGate("/nonexistent/path.json", block_before_min=30, block_after_min=15)
        assert gate.is_loaded is False

        path = _write_calendar(SAMPLE_EVENTS)
        gate._calendar_path = path
        gate.reload()
        assert gate.is_loaded is True
        # Now outside windows → not blocked.
        ts = datetime(2026, 5, 7, 12, 0)
        blocked, _ = gate.should_block(ts)
        assert blocked is False

    def test_multiple_events_same_day(self):
        events = [
            {"date": "2026-05-13", "time": "08:30", "event": "CPI", "impact": "high"},
            {"date": "2026-05-13", "time": "14:00", "event": "FOMC Minutes", "impact": "high"},
        ]
        path = _write_calendar(events)
        gate = NewsGate(path, block_before_min=30, block_after_min=15)
        ts = datetime(2026, 5, 13, 10, 0)
        blocked, event = gate.should_block(ts)
        assert blocked is False
        ts2 = datetime(2026, 5, 13, 13, 45)
        blocked2, event2 = gate.should_block(ts2)
        assert blocked2 is True
        assert "FOMC" in event2
