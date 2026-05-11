from __future__ import annotations

"""Tests for src/broker/calendar_updater.py — gov-direct economic calendar refresh."""

import json
import tempfile
from datetime import date
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from src.broker.calendar_updater import (
    CalendarUpdater,
    merge_events,
    normalize_event_name,
)


class TestNormalizeEventName:
    def test_maps_cpi_variants(self):
        assert normalize_event_name("Consumer Price Index (YoY)") == "CPI"
        assert normalize_event_name("Core Consumer Price Index (MoM)") == "CPI"
        assert normalize_event_name("CPI") == "CPI"

    def test_maps_nfp(self):
        assert normalize_event_name("Nonfarm Payrolls") == "NFP"
        assert normalize_event_name("Non Farm Payrolls") == "NFP"

    def test_maps_fomc(self):
        assert normalize_event_name("FOMC Interest Rate Decision") == "FOMC Decision"
        assert normalize_event_name("Fed Interest Rate Decision") == "FOMC Decision"

    def test_maps_pce(self):
        assert normalize_event_name("Core PCE Price Index (YoY)") == "PCE"
        assert normalize_event_name("Personal Consumption Expenditures") == "PCE"

    def test_maps_gdp(self):
        assert normalize_event_name("GDP (QoQ)") == "GDP"
        assert normalize_event_name("Gross Domestic Product") == "GDP"

    def test_unknown_passthrough(self):
        assert normalize_event_name("Something Unknown") == "Something Unknown"


class TestMergeEvents:
    def test_replaces_events_in_window(self):
        existing = [
            {"date": "2026-05-13", "time": "08:30", "event": "CPI", "impact": "high"},
            {"date": "2026-05-15", "time": "10:00", "event": "Retail Sales", "impact": "medium"},
        ]
        new = [
            {"date": "2026-05-13", "time": "08:30", "event": "CPI", "impact": "high"},
            {"date": "2026-05-14", "time": "08:30", "event": "Initial Jobless Claims", "impact": "medium"},
        ]
        merged = merge_events(existing, new, start=date(2026, 5, 1), end=date(2026, 5, 31))
        assert merged == new

    def test_preserves_events_outside_window(self):
        existing = [
            {"date": "2026-04-30", "time": "08:30", "event": "Old Event", "impact": "high"},
            {"date": "2026-05-13", "time": "08:30", "event": "CPI Old", "impact": "high"},
            {"date": "2026-07-01", "time": "08:30", "event": "Future Event", "impact": "high"},
        ]
        new = [
            {"date": "2026-05-13", "time": "08:30", "event": "CPI", "impact": "high"},
        ]
        merged = merge_events(existing, new, start=date(2026, 5, 1), end=date(2026, 5, 31))
        # Sorted by date+time, should contain both outside events + the replaced inside event
        events = {(e["date"], e["event"]) for e in merged}
        assert ("2026-04-30", "Old Event") in events
        assert ("2026-05-13", "CPI") in events
        assert ("2026-07-01", "Future Event") in events
        assert ("2026-05-13", "CPI Old") not in events

    def test_output_is_sorted_by_date_time(self):
        existing: list[dict] = []
        new = [
            {"date": "2026-05-20", "time": "10:00", "event": "B", "impact": "high"},
            {"date": "2026-05-13", "time": "08:30", "event": "A", "impact": "high"},
            {"date": "2026-05-13", "time": "14:00", "event": "C", "impact": "high"},
        ]
        merged = merge_events(existing, new, start=date(2026, 5, 1), end=date(2026, 5, 31))
        assert [e["event"] for e in merged] == ["A", "C", "B"]


class TestCalendarUpdater:
    def test_update_writes_new_calendar(self, tmp_path):
        path = tmp_path / "calendar.json"
        path.write_text(json.dumps([
            {"date": "2026-04-30", "time": "08:30", "event": "Old", "impact": "high"},
        ]))

        provider = MagicMock()
        provider.fetch.return_value = [
            {"date": "2026-05-13", "time": "08:30", "event": "CPI", "impact": "high"},
        ]

        updater = CalendarUpdater(provider, str(path))
        n = updater.update(date(2026, 5, 1), date(2026, 5, 31))

        assert n == 2  # old preserved + new added
        saved = json.loads(path.read_text())
        events = {(e["date"], e["event"]) for e in saved}
        assert ("2026-04-30", "Old") in events
        assert ("2026-05-13", "CPI") in events

    def test_update_creates_file_if_missing(self, tmp_path):
        path = tmp_path / "does_not_exist.json"
        provider = MagicMock()
        provider.fetch.return_value = [
            {"date": "2026-05-13", "time": "08:30", "event": "CPI", "impact": "high"},
        ]
        updater = CalendarUpdater(provider, str(path))
        n = updater.update(date(2026, 5, 1), date(2026, 5, 31))
        assert n == 1
        assert path.exists()

    def test_update_returns_zero_on_empty_response(self, tmp_path):
        path = tmp_path / "calendar.json"
        path.write_text(json.dumps([
            {"date": "2026-04-30", "time": "08:30", "event": "Old", "impact": "high"},
        ]))
        provider = MagicMock()
        provider.fetch.return_value = []

        updater = CalendarUpdater(provider, str(path))
        n = updater.update(date(2026, 5, 1), date(2026, 5, 31))

        # Empty provider response → no overwrite, preserve existing
        assert n == 0
        saved = json.loads(path.read_text())
        assert len(saved) == 1
        assert saved[0]["event"] == "Old"

    def test_update_does_not_corrupt_on_malformed_existing(self, tmp_path):
        path = tmp_path / "calendar.json"
        path.write_text("not valid json {")

        provider = MagicMock()
        provider.fetch.return_value = [
            {"date": "2026-05-13", "time": "08:30", "event": "CPI", "impact": "high"},
        ]
        updater = CalendarUpdater(provider, str(path))
        n = updater.update(date(2026, 5, 1), date(2026, 5, 31))
        assert n == 1
        saved = json.loads(path.read_text())
        assert saved[0]["event"] == "CPI"

    def test_update_is_atomic_no_tmp_left_on_success(self, tmp_path):
        """After a successful update the .tmp file must not remain on disk."""
        path = tmp_path / "calendar.json"
        provider = MagicMock()
        provider.fetch.return_value = [
            {"date": "2026-05-13", "time": "08:30", "event": "CPI", "impact": "high"},
        ]
        updater = CalendarUpdater(provider, str(path))
        updater.update(date(2026, 5, 1), date(2026, 5, 31))
        tmp_file = path.with_suffix(".tmp")
        assert not tmp_file.exists(), ".tmp file must be removed after atomic replace"
        assert path.exists()
        saved = json.loads(path.read_text())
        assert saved[0]["event"] == "CPI"
