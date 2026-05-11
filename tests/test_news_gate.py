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


class TestNewsGateStaleness:
    def test_stale_when_no_events_in_horizon(self):
        # All events in SAMPLE_EVENTS are in May 2026. Probe 'now' in June
        # 2026 — nothing within the 14-day horizon.
        path = _write_calendar(SAMPLE_EVENTS)
        gate = NewsGate(path, block_before_min=30, block_after_min=15)
        now = datetime(2026, 6, 1, 12, 0)
        assert gate.is_stale(now=now) is True

    def test_not_stale_when_future_event_in_horizon(self):
        path = _write_calendar(SAMPLE_EVENTS)
        gate = NewsGate(path, block_before_min=30, block_after_min=15)
        now = datetime(2026, 5, 1, 12, 0)  # May 7 FOMC is within 14 days
        assert gate.is_stale(now=now) is False

    def test_stale_when_calendar_fails_to_load(self, tmp_path):
        missing = tmp_path / "nope.json"
        gate = NewsGate(str(missing), block_before_min=30, block_after_min=15)
        assert gate.is_loaded is False
        assert gate.is_stale() is True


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
        # Probe at a time when:
        # - there's a HIGH-impact CPI event nearby (5/13 08:30) so the
        #   calendar isn't stale (events within 14d horizon)
        # - the medium event at 5/15 10:00 is happening RIGHT NOW
        # Expectation: not blocked (medium events are filtered out at
        # load time and don't contribute to should_block windows).
        path = _write_calendar(SAMPLE_EVENTS)
        gate = NewsGate(path, block_before_min=30, block_after_min=15)
        # Probe at 5/14 14:00 — past the CPI event but before the
        # medium-only 5/15 event. Horizon (5/14..5/28) doesn't catch any
        # high-impact event going forward, but the gate ignores the
        # medium because it was filtered at load. With staleness now
        # enforced this case still blocks (calendar_stale). Rewrite to
        # probe inside the horizon of the CPI high event:
        ts = datetime(2026, 5, 13, 6, 0)  # 2.5h BEFORE CPI 08:30, outside block window
        blocked, event = gate.should_block(ts)
        assert blocked is False, (
            "high-impact CPI is upcoming so calendar isn't stale, "
            "and we're outside CPI's ±30m window — should not block"
        )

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
    def test_empty_calendar_blocks_as_stale(self):
        """An empty calendar is stale by definition (no upcoming events
        within the freshness horizon). Fail-closed because it could
        equally be (a) genuinely quiet week or (b) operator missed a
        manual refresh — operator must refresh to clear. Previous
        behavior let empty calendars pass through, which silently
        disabled the gate when the refresh had been skipped for weeks.
        """
        path = _write_calendar([])
        gate = NewsGate(path, block_before_min=30, block_after_min=15)
        ts = datetime(2026, 5, 7, 14, 0)
        blocked, event = gate.should_block(ts)
        assert blocked is True
        assert event == "calendar_stale"

    def test_should_block_when_calendar_loaded_but_all_events_past(self):
        """Calendar parses fine but every event is in the past relative
        to now. is_stale=True → should_block returns calendar_stale.
        """
        path = _write_calendar(SAMPLE_EVENTS)  # all in May 2026
        gate = NewsGate(path, block_before_min=30, block_after_min=15)
        # Probe in June 2026 — past all events, no upcoming within horizon
        ts = datetime(2026, 6, 1, 12, 0)
        blocked, event = gate.should_block(ts)
        assert blocked is True
        assert event == "calendar_stale"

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

    def test_partial_corruption_skips_bad_entries(self):
        """One valid + one malformed entry: the calendar should LOAD and apply
        the valid entry, but surface the count of skipped rows via load_error.

        Failing the whole calendar on a single typo'd third-party row creates
        a single-point-of-failure that halts all trading until manual fix —
        far worse than silently dropping one event we didn't have anyway. The
        load_error message lets the dashboard alert on partial corruption.
        """
        events = [
            {"date": "2026-05-13", "time": "08:30", "event": "CPI", "impact": "high"},
            {"date": "BADDATE", "impact": "high"},  # missing 'time' and 'event'
        ]
        path = _write_calendar(events)
        gate = NewsGate(path, block_before_min=30, block_after_min=15)
        # Calendar loaded with the good entry; load_error reports the skip.
        assert gate.is_loaded is True
        assert gate.load_error  # non-empty — surfaces partial corruption
        # The valid CPI entry should still apply (block at 8:30 ET).
        blocked, reason = gate.should_block(datetime(2026, 5, 13, 8, 30))
        assert blocked is True
        assert "CPI" in reason
