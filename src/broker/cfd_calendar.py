from __future__ import annotations

"""CFD trading-hours helper.

CFDs on FTMO MT5 trade Sun 17:00 ET -> Fri 17:00 ET, with a daily
17:00-18:00 ET maintenance window. Holidays: Christmas Day, Boxing
Day, New Year's Day, Good Friday -- most CFDs closed.

Static holiday table covers 2024-2030. Past the table's last covered
date the helpers fail-closed (treat unknown dates as holidays) rather
than silently treating holidays as trading days.
"""

from datetime import date, datetime, timedelta
from zoneinfo import ZoneInfo

ET = ZoneInfo("US/Eastern")

# Full-day CFD closures -- Christmas, Boxing Day, New Year's Day, Good Friday.
# Source: FTMO trading hours page (verify quarterly).
CFD_HOLIDAYS: frozenset[date] = frozenset({
    # 2024
    date(2024, 1, 1), date(2024, 3, 29), date(2024, 12, 25), date(2024, 12, 26),
    # 2025
    date(2025, 1, 1), date(2025, 4, 18), date(2025, 12, 25), date(2025, 12, 26),
    # 2026
    date(2026, 1, 1), date(2026, 4, 3), date(2026, 12, 25), date(2026, 12, 28),  # 26 is Sat -> 28 observed
    # 2027
    date(2027, 1, 1), date(2027, 3, 26), date(2027, 12, 27), date(2027, 12, 28),  # 25 is Sat
    # 2028
    date(2028, 1, 3), date(2028, 4, 14), date(2028, 12, 25), date(2028, 12, 26),  # 1 is Sat
    # 2029
    date(2029, 1, 1), date(2029, 3, 30), date(2029, 12, 25), date(2029, 12, 26),
    # 2030
    date(2030, 1, 1), date(2030, 4, 19), date(2030, 12, 25), date(2030, 12, 26),
})

CFD_CALENDAR_LAST_COVERED = date(2030, 12, 31)


def is_cfd_holiday(d: date) -> bool:
    """Return True if d is a CFD holiday."""
    if d > CFD_CALENDAR_LAST_COVERED:
        # Fail-closed: unknown future dates are treated as holidays.
        return True
    return d in CFD_HOLIDAYS


def is_cfd_session_open(now_et: datetime) -> bool:
    """Return True if the CFD session is currently open at now_et.

    Open window: Sun 17:00 ET -> Fri 17:00 ET, minus daily 17:00-18:00 ET
    maintenance, minus holidays.
    """
    if now_et.tzinfo is None:
        raise ValueError("now_et must be timezone-aware")
    now_et = now_et.astimezone(ET)

    if is_cfd_holiday(now_et.date()):
        return False

    weekday = now_et.weekday()  # Mon=0, Sun=6
    hour, minute = now_et.hour, now_et.minute
    minutes_today = hour * 60 + minute

    # Saturday: closed all day.
    if weekday == 5:
        return False
    # Sunday: open at 17:00 ET.
    if weekday == 6:
        return minutes_today >= 17 * 60
    # Friday: closed at 17:00 ET.
    if weekday == 4 and minutes_today >= 17 * 60:
        return False
    # Mon-Thu (and Fri before 17:00): open except maintenance window.
    # Maintenance: 17:00-18:00 ET daily.
    if 17 * 60 <= minutes_today < 18 * 60:
        return False
    return True


def next_cfd_session_close(now_et: datetime) -> datetime:
    """Return the next time the CFD session closes from now_et's perspective.

    "Close" includes daily maintenance windows and Friday week-end.
    """
    if now_et.tzinfo is None:
        raise ValueError("now_et must be timezone-aware")
    now_et = now_et.astimezone(ET)

    # If currently closed, advance to the next open and recurse.
    if not is_cfd_session_open(now_et):
        # Walk forward minute-by-minute up to 5 days to find the next open.
        cursor = now_et
        for _ in range(5 * 24 * 60):
            cursor += timedelta(minutes=1)
            if is_cfd_session_open(cursor):
                return next_cfd_session_close(cursor)
        raise RuntimeError("No CFD open found within 5 days of now_et")

    # Currently open -- next close is today at 17:00 ET (or maintenance start).
    close_today = now_et.replace(hour=17, minute=0, second=0, microsecond=0)
    if now_et < close_today:
        return close_today
    # Open past today's 17:00 close -- next close is tomorrow at 17:00 ET.
    return close_today + timedelta(days=1)
