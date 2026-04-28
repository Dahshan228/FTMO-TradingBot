from __future__ import annotations

"""NYSE trading calendar — full-day holidays and half-day early closes.

Static table. Covers 2024-2030 — extend as needed. Preferring a small vetted
table over `pandas_market_calendars` keeps the dependency surface tight and
the schedule reproducible from source.

Half-days: market closes at 13:00 ET the day before or after a major holiday.

Past the table's last covered date the helpers fail-closed with
``CalendarExpiredError`` rather than silently treating holidays as trading
days. Use ``coverage_status(today)`` at startup to surface "approaching
expiry" warnings before that day arrives.
"""

from dataclasses import dataclass
from datetime import date, timedelta

# Full-day closures (observed).
NYSE_HOLIDAYS: frozenset[date] = frozenset({
    # 2024
    date(2024, 1, 1),   # New Year's Day
    date(2024, 1, 15),  # MLK Day
    date(2024, 2, 19),  # Presidents Day
    date(2024, 3, 29),  # Good Friday
    date(2024, 5, 27),  # Memorial Day
    date(2024, 6, 19),  # Juneteenth
    date(2024, 7, 4),   # Independence Day
    date(2024, 9, 2),   # Labor Day
    date(2024, 11, 28), # Thanksgiving
    date(2024, 12, 25), # Christmas
    # 2025
    date(2025, 1, 1),
    date(2025, 1, 20),
    date(2025, 2, 17),
    date(2025, 4, 18),
    date(2025, 5, 26),
    date(2025, 6, 19),
    date(2025, 7, 4),
    date(2025, 9, 1),
    date(2025, 11, 27),
    date(2025, 12, 25),
    # 2026
    date(2026, 1, 1),
    date(2026, 1, 19),
    date(2026, 2, 16),
    date(2026, 4, 3),
    date(2026, 5, 25),
    date(2026, 6, 19),
    date(2026, 7, 3),   # observed (Jul 4 is Sat)
    date(2026, 9, 7),
    date(2026, 11, 26),
    date(2026, 12, 25),
    # 2027
    date(2027, 1, 1),
    date(2027, 1, 18),
    date(2027, 2, 15),
    date(2027, 3, 26),
    date(2027, 5, 31),
    date(2027, 6, 18),  # observed (Jun 19 is Sat)
    date(2027, 7, 5),   # observed (Jul 4 is Sun)
    date(2027, 9, 6),
    date(2027, 11, 25),
    date(2027, 12, 24), # observed (Dec 25 is Sat)
    # 2028 — Jan 1 is Sat; NYSE does not observe (no Friday replacement)
    date(2028, 1, 17),  # MLK
    date(2028, 2, 21),  # Presidents
    date(2028, 4, 14),  # Good Friday
    date(2028, 5, 29),  # Memorial
    date(2028, 6, 19),  # Juneteenth
    date(2028, 7, 4),   # Independence
    date(2028, 9, 4),   # Labor
    date(2028, 11, 23), # Thanksgiving
    date(2028, 12, 25), # Christmas
    # 2029
    date(2029, 1, 1),
    date(2029, 1, 15),
    date(2029, 2, 19),
    date(2029, 3, 30),  # Good Friday
    date(2029, 5, 28),
    date(2029, 6, 19),
    date(2029, 7, 4),
    date(2029, 9, 3),
    date(2029, 11, 22),
    date(2029, 12, 25),
    # 2030
    date(2030, 1, 1),
    date(2030, 1, 21),
    date(2030, 2, 18),
    date(2030, 4, 19),  # Good Friday
    date(2030, 5, 27),
    date(2030, 6, 19),
    date(2030, 7, 4),
    date(2030, 9, 2),
    date(2030, 11, 28),
    date(2030, 12, 25),
})

# Early closes — 13:00 ET (half-day sessions).
NYSE_EARLY_CLOSE_DAYS: frozenset[date] = frozenset({
    # 2024
    date(2024, 7, 3),   # Day before Independence Day
    date(2024, 11, 29), # Day after Thanksgiving
    date(2024, 12, 24), # Christmas Eve
    # 2025
    date(2025, 7, 3),
    date(2025, 11, 28),
    date(2025, 12, 24),
    # 2026 — no Jul 3 early close (Jul 4 is Sat, Jul 3 is the observed holiday)
    date(2026, 11, 27),
    date(2026, 12, 24),
    # 2027
    date(2027, 7, 2),   # Day before Jul 5 observed (Jul 2 is Fri)
    date(2027, 11, 26),
    # NOTE: 2027 has no Christmas Eve early close. Dec 25 is Sat, observed
    # Fri Dec 24 as a full-day holiday (in NYSE_HOLIDAYS). NYSE convention:
    # when the observed Christmas falls on Friday, Thursday Dec 23 is a
    # regular full session, NOT a half-day. The previous date(2027,12,23)
    # entry was wrong and would have triggered EOD force-close at 13:00 ET
    # on a normal trading day.
    # 2028 — Dec 24 is Sun so no Christmas Eve half-day
    date(2028, 7, 3),
    date(2028, 11, 24),
    # 2029
    date(2029, 7, 3),
    date(2029, 11, 23),
    date(2029, 12, 24),
    # 2030
    date(2030, 7, 3),
    date(2030, 11, 29),
    date(2030, 12, 24),
})

EARLY_CLOSE_TIME = "13:00"

# Last calendar date covered by the static tables. Update both this constant
# and the table contents when extending coverage.
LAST_COVERED_DATE: date = date(2030, 12, 31)
COVERAGE_WARNING_DAYS: int = 180


class CalendarExpiredError(RuntimeError):
    """Raised when the requested date is past the static coverage horizon."""


@dataclass(frozen=True)
class CoverageStatus:
    """Coverage state for a given date relative to the static table."""
    expired: bool
    warning: bool
    last_covered: date
    days_remaining: int


def coverage_status(today: date) -> CoverageStatus:
    """Report whether the calendar table still covers ``today`` safely."""
    days_remaining = (LAST_COVERED_DATE - today).days
    return CoverageStatus(
        expired=days_remaining < 0,
        warning=0 <= days_remaining <= COVERAGE_WARNING_DAYS,
        last_covered=LAST_COVERED_DATE,
        days_remaining=days_remaining,
    )


def _ensure_in_coverage(d: date) -> None:
    if d > LAST_COVERED_DATE:
        raise CalendarExpiredError(
            f"date {d.isoformat()} is past calendar coverage "
            f"(last covered: {LAST_COVERED_DATE.isoformat()}). "
            "Extend src/broker/market_calendar.py before trading on this date."
        )


def is_trading_day(d: date) -> bool:
    """Return False on weekends and NYSE full-day holidays."""
    _ensure_in_coverage(d)
    if d.weekday() >= 5:
        return False
    return d not in NYSE_HOLIDAYS


_CALENDAR_EXPIRED_LOGGED = False


def trading_days_between(start: date, end: date) -> int:
    """Count NYSE trading days strictly between ``start`` and ``end``.

    Used for staleness checks on daily data: a Friday fetch and a Monday
    retry are 3 calendar days apart but zero trading days apart (no session
    happened in between). A calendar-day check would mistakenly treat the
    Friday cache as stale on Monday and block entries.

    Returns 0 when end <= start or when no trading day sits in the
    half-open interval ``(start, end]``. Caller typically wants
    "how many sessions did I miss since my cache was valid" — the last
    successful fetch date is ``start`` and today is ``end``.
    """
    if end <= start:
        return 0
    global _CALENDAR_EXPIRED_LOGGED
    count = 0
    d = start + timedelta(days=1)
    while d <= end:
        # Don't raise past calendar end — fall back to weekday check so the
        # staleness path never crashes on an expired-but-still-running loop.
        try:
            _ensure_in_coverage(d)
            if d.weekday() < 5 and d not in NYSE_HOLIDAYS:
                count += 1
        except Exception:
            # First time we cross the calendar coverage end, surface a
            # warning. Subsequent fallbacks stay silent so we don't flood
            # the log every tick after 2030 (or whenever the holiday list
            # ends). _CALENDAR_EXPIRED_LOGGED is module-level on purpose:
            # the alert should be sticky across calls but not across process
            # restarts (a restart implies fresh attention).
            if not _CALENDAR_EXPIRED_LOGGED:
                _CALENDAR_EXPIRED_LOGGED = True
                import logging
                logging.getLogger(__name__).error(
                    "market_calendar: queried date %s is past holiday "
                    "coverage; falling back to weekday check (holidays NOT "
                    "respected). Extend NYSE_HOLIDAYS in market_calendar.py.",
                    d,
                )
            if d.weekday() < 5:
                count += 1
        d += timedelta(days=1)
    return count


def effective_close(d: date, default_close: str) -> str:
    """Return the actual session close time for date ``d``.

    On early-close half-days this is 13:00 ET regardless of the config's
    regular close. Callers that compute minutes-to-close for EOD force-close
    MUST go through this helper, or they will sit in "we have time" mode past
    the actual bell on half-days and carry risk overnight.
    """
    _ensure_in_coverage(d)
    if d in NYSE_EARLY_CLOSE_DAYS:
        return EARLY_CLOSE_TIME
    return default_close
