from __future__ import annotations

"""Tests for src/broker/calendar_updater.py — automated economic calendar refresh."""

import json
import tempfile
from datetime import date
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from src.broker.calendar_updater import (
    CalendarUpdater,
    FMPProvider,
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


class TestFMPProvider:
    def test_fetch_filters_relevant_countries_and_high(self):
        """Default country set includes US + forex centrals (JP, GB, UK, EU).
        Non-default countries (e.g. CN) and non-high impacts must be dropped.
        """
        fake_response = [
            {"event": "CPI", "date": "2026-05-13 08:30:00", "country": "US", "impact": "High"},
            {"event": "BoE Rate Decision", "date": "2026-05-15 09:30:00", "country": "UK", "impact": "High"},
            {"event": "Retail Sales", "date": "2026-05-15 10:00:00", "country": "US", "impact": "Medium"},
            {"event": "Nonfarm Payrolls", "date": "2026-06-05 08:30:00", "country": "US", "impact": "High"},
            {"event": "China PMI", "date": "2026-05-20 02:00:00", "country": "CN", "impact": "High"},
        ]
        mock_resp = MagicMock(status_code=200)
        mock_resp.json.return_value = fake_response
        mock_resp.raise_for_status = MagicMock()

        with patch("src.broker.calendar_updater.requests.get", return_value=mock_resp) as mock_get:
            provider = FMPProvider(api_key="test_key")
            events = provider.fetch(date(2026, 5, 1), date(2026, 6, 30))

        # CPI (US-high) + BoE Rate Decision (UK-high) + NFP (US-high) = 3.
        # Retail Sales (US-medium) and China PMI (CN-high, not in default set)
        # must be dropped.
        assert len(events) == 3
        names = {e["event"] for e in events}
        assert names == {"CPI", "BoE Rate Decision", "NFP"}
        for e in events:
            assert e["impact"] == "high"  # normalized to lowercase
            assert "date" in e and "time" in e
            assert "country" in e  # new: each event tagged with country
        # URL should include both dates and api key
        called_url = mock_get.call_args[0][0]
        assert "from=2026-05-01" in called_url
        assert "to=2026-06-30" in called_url
        assert "apikey=test_key" in called_url

    def test_fetch_explicit_country_filter_overrides_default(self):
        """Explicit countries arg lets callers narrow the set (e.g. equity-only)."""
        fake_response = [
            {"event": "CPI", "date": "2026-05-13 08:30:00", "country": "US", "impact": "High"},
            {"event": "BoJ Rate", "date": "2026-05-15 03:00:00", "country": "JP", "impact": "High"},
        ]
        mock_resp = MagicMock(status_code=200)
        mock_resp.json.return_value = fake_response
        mock_resp.raise_for_status = MagicMock()

        with patch("src.broker.calendar_updater.requests.get", return_value=mock_resp):
            # US-only — should drop the JP event
            provider = FMPProvider(api_key="k", countries=frozenset({"US"}))
            events = provider.fetch(date(2026, 5, 1), date(2026, 5, 31))

        assert len(events) == 1
        assert events[0]["event"] == "CPI"
        assert events[0]["country"] == "US"

    def test_fetched_events_carry_country_field(self):
        """Each persisted event must include the source country for debugging
        — operator can query 'why did the gate block at 03:00 ET?' and see JP.
        """
        fake = [
            {"event": "BoJ Rate", "date": "2026-05-15 03:00:00", "country": "JP", "impact": "High"},
        ]
        mock_resp = MagicMock(status_code=200)
        mock_resp.json.return_value = fake
        mock_resp.raise_for_status = MagicMock()

        with patch("src.broker.calendar_updater.requests.get", return_value=mock_resp):
            provider = FMPProvider(api_key="k")
            events = provider.fetch(date(2026, 5, 1), date(2026, 5, 31))

        assert events[0]["country"] == "JP"

    def test_fetch_returns_empty_on_http_error(self):
        mock_resp = MagicMock(status_code=500)
        mock_resp.raise_for_status.side_effect = Exception("500 error")

        with patch("src.broker.calendar_updater.requests.get", return_value=mock_resp):
            provider = FMPProvider(api_key="test_key")
            events = provider.fetch(date(2026, 5, 1), date(2026, 6, 30))

        assert events == []

    def test_fetch_returns_empty_on_connection_error(self):
        with patch("src.broker.calendar_updater.requests.get", side_effect=OSError("dns fail")):
            provider = FMPProvider(api_key="test_key")
            events = provider.fetch(date(2026, 5, 1), date(2026, 6, 30))
        assert events == []

    def test_parses_time_correctly_converts_utc_to_et(self):
        """FMP returns timestamps in UTC; news_gate interprets persisted bare
        HH:MM as US/Eastern, so the provider must convert before writing.
        UTC 14:30 on 2026-05-13 (EDT in effect) → ET 10:30."""
        fake = [{"event": "CPI", "date": "2026-05-13 14:30:00", "country": "US", "impact": "High"}]
        mock_resp = MagicMock(status_code=200)
        mock_resp.json.return_value = fake
        mock_resp.raise_for_status = MagicMock()
        with patch("src.broker.calendar_updater.requests.get", return_value=mock_resp):
            provider = FMPProvider(api_key="k")
            events = provider.fetch(date(2026, 5, 1), date(2026, 5, 31))

        assert events[0]["date"] == "2026-05-13"
        assert events[0]["time"] == "10:30"  # UTC 14:30 → ET 10:30 (EDT)
        assert events[0]["timezone"] == "America/New_York"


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
