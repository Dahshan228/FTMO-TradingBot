from __future__ import annotations

"""NYSE trading calendar — full-day holidays and half-day early closes.

Static table. Covers 2024-2027 — extend as needed. Preferring a small vetted
table over `pandas_market_calendars` keeps the dependency surface tight and
the schedule reproducible from source.

Half-days: market closes at 13:00 ET the day before or after a major holiday.
"""

from datetime import date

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
    date(2027, 12, 23),
})

EARLY_CLOSE_TIME = "13:00"


def is_trading_day(d: date) -> bool:
    """Return False on weekends and NYSE full-day holidays."""
    if d.weekday() >= 5:
        return False
    return d not in NYSE_HOLIDAYS


def effective_close(d: date, default_close: str) -> str:
    """Return the actual session close time for date ``d``.

    On early-close half-days this is 13:00 ET regardless of the config's
    regular close. Callers that compute minutes-to-close for EOD force-close
    MUST go through this helper, or they will sit in "we have time" mode past
    the actual bell on half-days and carry risk overnight.
    """
    if d in NYSE_EARLY_CLOSE_DAYS:
        return EARLY_CLOSE_TIME
    return default_close
