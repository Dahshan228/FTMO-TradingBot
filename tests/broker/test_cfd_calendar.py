"""CFD calendar -- 23/5 hours, daily maintenance window, FTMO holidays."""
from __future__ import annotations

from datetime import datetime
from zoneinfo import ZoneInfo

import pytest

from src.broker.cfd_calendar import (
    is_cfd_session_open,
    is_cfd_holiday,
    next_cfd_session_close,
)


ET = ZoneInfo("US/Eastern")


def _et(year, month, day, hour, minute) -> datetime:
    return datetime(year, month, day, hour, minute, tzinfo=ET)


# --- Open / closed by time of day ---

def test_sunday_before_open_is_closed():
    # Sunday 16:59 ET -- CFDs open at 17:00 ET
    assert is_cfd_session_open(_et(2026, 4, 26, 16, 59)) is False


def test_sunday_at_open_is_open():
    assert is_cfd_session_open(_et(2026, 4, 26, 17, 0)) is True


def test_monday_morning_is_open():
    assert is_cfd_session_open(_et(2026, 4, 27, 9, 30)) is True


def test_friday_at_close_is_closed():
    # Friday 17:00 ET -- week closes
    assert is_cfd_session_open(_et(2026, 5, 1, 17, 0)) is False


def test_friday_before_close_is_open():
    assert is_cfd_session_open(_et(2026, 5, 1, 16, 59)) is True


def test_saturday_is_closed():
    assert is_cfd_session_open(_et(2026, 5, 2, 12, 0)) is False


def test_daily_maintenance_window_is_closed():
    # Mon 17:00-18:00 ET maintenance
    assert is_cfd_session_open(_et(2026, 4, 27, 17, 30)) is False
    assert is_cfd_session_open(_et(2026, 4, 27, 17, 59)) is False


def test_after_maintenance_is_open():
    assert is_cfd_session_open(_et(2026, 4, 27, 18, 0)) is True


# --- Holidays ---

def test_christmas_day_is_holiday():
    assert is_cfd_holiday(datetime(2026, 12, 25).date()) is True


def test_new_years_day_is_holiday():
    assert is_cfd_holiday(datetime(2026, 1, 1).date()) is True


def test_good_friday_2026_is_holiday():
    # Good Friday 2026 = April 3
    assert is_cfd_holiday(datetime(2026, 4, 3).date()) is True


def test_random_tuesday_is_not_holiday():
    assert is_cfd_holiday(datetime(2026, 4, 28).date()) is False


def test_session_closed_on_holiday():
    # Christmas Day 2026 (Friday)
    assert is_cfd_session_open(_et(2026, 12, 25, 12, 0)) is False


# --- next_cfd_session_close ---

def test_next_close_during_open_session():
    # Mon 10:00 ET -- next close at 17:00 ET same day (maintenance)
    nxt = next_cfd_session_close(_et(2026, 4, 27, 10, 0))
    assert nxt == _et(2026, 4, 27, 17, 0)


def test_next_close_friday_at_week_end():
    nxt = next_cfd_session_close(_et(2026, 5, 1, 16, 0))
    assert nxt == _et(2026, 5, 1, 17, 0)


def test_next_close_during_christmas_boxing_day_2025_stretch():
    """Regression: 89-hour holiday closure must not trip the walk-window cap."""
    # Christmas Day 2025 was Thursday; Boxing Day was Friday.
    # Closed from Wed 17:00 ET through Sun 17:00 ET.
    # Calling next_cfd_session_close at 09:00 ET on Christmas Day must
    # walk to Sun 17:00 ET (open), then return Mon Dec 29 17:00 ET (next close).
    nxt = next_cfd_session_close(_et(2025, 12, 25, 9, 0))
    assert nxt == _et(2025, 12, 29, 17, 0)
