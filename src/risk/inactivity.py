from __future__ import annotations

"""FTMO 30-day inactivity rule — alert before the account is auto-terminated.

FTMO marks accounts dormant and terminates them after 30 consecutive days
with no trading activity. Opening a position counts as activity, so a long
hold is not inactivity. The check fires escalating warnings at days 20, 25,
and 29 so the operator can either intervene (manual trade) or accept the
termination knowingly.
"""

from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Literal


Severity = Literal["warn", "critical", "urgent"]


@dataclass(frozen=True)
class InactivityAlert:
    severity: Severity
    days_idle: int | None
    message: str


_WARN_DAYS = 20
_CRITICAL_DAYS = 25
_URGENT_DAYS = 29
_TERMINATION_DAYS = 30


def check_inactivity(
    last_activity: datetime | None,
    has_open_positions: bool,
    now: datetime,
) -> InactivityAlert | None:
    """Return an alert when the FTMO 30-day inactivity timer is approaching.

    `last_activity` is the most recent open_time OR close_time across all
    bots on the FTMO account. `has_open_positions` is True if any positions
    are currently held — those count as activity, suppressing the alert.

    Returns `None` when the account is safely active.
    """
    if has_open_positions:
        return None
    if last_activity is None:
        # No trades ever recorded. Treat as a warn-level reminder so the
        # operator notices the first time a freshly-launched bot has been
        # idle long enough that the database has no entry to compare.
        return InactivityAlert(
            severity="warn",
            days_idle=None,
            message=(
                "FTMO inactivity check: no trades on record. If this bot has "
                "been running for 20+ days with no entries, the account is "
                "approaching FTMO's 30-day inactivity termination."
            ),
        )

    # Coerce naive datetime to UTC so subtraction never raises.
    if last_activity.tzinfo is None:
        last_activity = last_activity.replace(tzinfo=timezone.utc)
    if now.tzinfo is None:
        now = now.replace(tzinfo=timezone.utc)

    days_idle = (now - last_activity).days
    if days_idle < _WARN_DAYS:
        return None

    days_left = max(_TERMINATION_DAYS - days_idle, 0)
    if days_idle >= _URGENT_DAYS:
        severity: Severity = "urgent"
        if days_left == 0:
            tail = "Account terminates today."
        elif days_left == 1:
            tail = "Account terminates in 1 day (tomorrow)."
        else:
            tail = f"Account terminates in {days_left} days."
    elif days_idle >= _CRITICAL_DAYS:
        severity = "critical"
        tail = f"Account terminates in {days_left} days at this idle rate."
    else:
        severity = "warn"
        tail = f"Account terminates in {days_left} days at this idle rate."

    return InactivityAlert(
        severity=severity,
        days_idle=days_idle,
        message=(
            f"FTMO inactivity: {days_idle} day(s) since last trade. {tail}"
        ),
    )
