from __future__ import annotations

"""Tests for src/broker/calendar_updater.py — gov-direct economic calendar refresh."""

import json
import os
import tempfile
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from unittest.mock import MagicMock, patch
from zoneinfo import ZoneInfo

import pytest

from src.broker.calendar_updater import (
    CalendarUpdater,
    merge_events,
    missed_scheduled_refresh,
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


class TestMissedScheduledRefresh:
    """`missed_scheduled_refresh` proxies "did Sunday 18:00 cron fire?" via file mtime.

    The weekly cron writes the file via update() -> tmp + os.replace, so a
    refresh that ran on schedule leaves a fresh mtime; a refresh that the
    bot missed (because it was off Sunday 18:00) leaves an older mtime.
    """
    TZ = ZoneInfo("America/New_York")

    def _set_mtime(self, path: Path, dt: datetime) -> None:
        ts = dt.timestamp()
        os.utime(path, (ts, ts))

    def test_returns_true_when_file_missing(self, tmp_path):
        path = tmp_path / "missing.json"
        now = datetime(2026, 5, 25, 9, 0, tzinfo=self.TZ)  # Mon 9am ET
        assert missed_scheduled_refresh(str(path), now=now) is True

    def test_returns_true_when_mtime_before_last_sunday_1800(self, tmp_path):
        path = tmp_path / "calendar.json"
        path.write_text("[]")
        # Mon 2026-05-25 9am ET: last Sun 18:00 = 2026-05-24 18:00 ET
        # Set mtime to Sun 2026-05-24 12:00 ET -- earlier than 18:00 trigger.
        self._set_mtime(path, datetime(2026, 5, 24, 12, 0, tzinfo=self.TZ))
        now = datetime(2026, 5, 25, 9, 0, tzinfo=self.TZ)
        assert missed_scheduled_refresh(str(path), now=now) is True

    def test_returns_false_when_mtime_after_last_sunday_1800(self, tmp_path):
        path = tmp_path / "calendar.json"
        path.write_text("[]")
        # mtime = Sun 2026-05-24 18:30 ET -- after 18:00 trigger.
        self._set_mtime(path, datetime(2026, 5, 24, 18, 30, tzinfo=self.TZ))
        now = datetime(2026, 5, 25, 9, 0, tzinfo=self.TZ)
        assert missed_scheduled_refresh(str(path), now=now) is False

    def test_handles_today_being_sunday_before_1800(self, tmp_path):
        """If today is Sunday 17:59, the most recent trigger is LAST Sunday 18:00."""
        path = tmp_path / "calendar.json"
        path.write_text("[]")
        # Today = Sun 2026-05-24 17:00 ET (before the 18:00 cron)
        # mtime = last Sun 2026-05-17 17:00 ET -- older than last week's 18:00
        self._set_mtime(path, datetime(2026, 5, 17, 17, 0, tzinfo=self.TZ))
        now = datetime(2026, 5, 24, 17, 0, tzinfo=self.TZ)
        assert missed_scheduled_refresh(str(path), now=now) is True

    def test_handles_today_being_sunday_after_1800(self, tmp_path):
        """If today is Sunday 19:00 and refresh ran today, no missed refresh."""
        path = tmp_path / "calendar.json"
        path.write_text("[]")
        self._set_mtime(path, datetime(2026, 5, 24, 18, 30, tzinfo=self.TZ))
        now = datetime(2026, 5, 24, 19, 0, tzinfo=self.TZ)
        assert missed_scheduled_refresh(str(path), now=now) is False

    def test_handles_today_being_sunday_after_1800_but_mtime_stale(self, tmp_path):
        path = tmp_path / "calendar.json"
        path.write_text("[]")
        # Today Sun 19:00, mtime = previous Sun (8 days ago) -> missed today's
        self._set_mtime(path, datetime(2026, 5, 17, 18, 30, tzinfo=self.TZ))
        now = datetime(2026, 5, 24, 19, 0, tzinfo=self.TZ)
        assert missed_scheduled_refresh(str(path), now=now) is True
