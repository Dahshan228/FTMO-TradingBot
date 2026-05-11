"""StaticFileProvider — reads events from a hand-maintained JSON file.
No HTTP. User refreshes the file quarterly from gov sources (Fed, BLS,
BEA, ECB, BoJ, BoE)."""
from __future__ import annotations

import json
from datetime import date
from pathlib import Path

import pytest

from src.broker.calendar_updater import StaticFileProvider


@pytest.fixture
def seed_file(tmp_path: Path) -> Path:
    path = tmp_path / "gov_calendar.json"
    path.write_text(json.dumps([
        {"date": "2026-05-15", "time": "08:30", "event": "CPI",
         "impact": "high", "timezone": "America/New_York", "country": "US"},
        {"date": "2026-06-05", "time": "08:30", "event": "NFP",
         "impact": "high", "timezone": "America/New_York", "country": "US"},
        {"date": "2026-06-17", "time": "14:00", "event": "FOMC Decision",
         "impact": "high", "timezone": "America/New_York", "country": "US"},
        {"date": "2026-08-01", "time": "08:30", "event": "ISM",
         "impact": "high", "timezone": "America/New_York", "country": "US"},
    ]))
    return path


def test_returns_events_inside_window(seed_file):
    p = StaticFileProvider(str(seed_file))
    events = p.fetch(date(2026, 5, 1), date(2026, 6, 30))
    dates = [e["date"] for e in events]
    assert "2026-05-15" in dates
    assert "2026-06-05" in dates
    assert "2026-06-17" in dates
    assert "2026-08-01" not in dates


def test_returns_empty_for_window_with_no_events(seed_file):
    p = StaticFileProvider(str(seed_file))
    events = p.fetch(date(2027, 1, 1), date(2027, 3, 31))
    assert events == []


def test_missing_file_returns_empty(tmp_path):
    p = StaticFileProvider(str(tmp_path / "nonexistent.json"))
    assert p.fetch(date(2026, 1, 1), date(2026, 12, 31)) == []


def test_malformed_json_returns_empty(tmp_path):
    bad = tmp_path / "bad.json"
    bad.write_text("not valid json")
    p = StaticFileProvider(str(bad))
    assert p.fetch(date(2026, 1, 1), date(2026, 12, 31)) == []


def test_filters_malformed_entries(tmp_path):
    """Entries missing the date field shouldn't crash the fetch — skip them."""
    path = tmp_path / "mixed.json"
    path.write_text(json.dumps([
        {"date": "2026-05-15", "time": "08:30", "event": "CPI",
         "impact": "high", "timezone": "America/New_York"},
        {"event": "Missing date"},   # malformed
        {"date": "not-a-date", "event": "Bad date format"},  # malformed
    ]))
    p = StaticFileProvider(str(path))
    events = p.fetch(date(2026, 5, 1), date(2026, 5, 31))
    assert len(events) == 1
    assert events[0]["event"] == "CPI"


def test_preserves_event_shape_matches_fmp_provider(seed_file):
    """Output dict must have the same keys NewsGate expects: date/time/event/
    impact/timezone. Country is optional."""
    p = StaticFileProvider(str(seed_file))
    events = p.fetch(date(2026, 5, 1), date(2026, 5, 31))
    assert events  # has at least one
    e = events[0]
    for required_key in ("date", "time", "event", "impact", "timezone"):
        assert required_key in e, f"Missing key {required_key} in {e}"


# --- Coverage / runway alert -------------------------------------------------

from datetime import date, timedelta

from src.broker.calendar_updater import calendar_runway_days


def test_runway_returns_days_to_last_event(seed_file):
    """Runway is the number of days from ``now_date`` to the latest event."""
    today = date(2026, 5, 1)
    days = calendar_runway_days(str(seed_file), today)
    # Latest event in fixture is 2026-08-01 -> 92 days from 2026-05-01
    assert days == 92


def test_runway_returns_negative_when_calendar_already_expired(tmp_path):
    """If every event is in the past, runway should be negative (sentinel
    for 'calendar is empty going forward')."""
    path = tmp_path / "expired.json"
    path.write_text(json.dumps([
        {"date": "2025-01-01", "time": "08:30", "event": "CPI",
         "impact": "high", "timezone": "America/New_York"},
    ]))
    days = calendar_runway_days(str(path), date(2026, 5, 10))
    assert days < 0


def test_runway_missing_file_returns_negative(tmp_path):
    days = calendar_runway_days(str(tmp_path / "nope.json"), date(2026, 5, 10))
    assert days < 0


def test_runway_empty_file_returns_negative(tmp_path):
    path = tmp_path / "empty.json"
    path.write_text("[]")
    days = calendar_runway_days(str(path), date(2026, 5, 10))
    assert days < 0
