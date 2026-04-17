from __future__ import annotations

"""Economic calendar event gate — blocks entries near high-impact events."""

import json
import logging
from datetime import datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

logger = logging.getLogger(__name__)

_DEFAULT_TZ = ZoneInfo("US/Eastern")


class NewsGate:
    """Blocks trade entries within a window around high-impact economic events."""

    def __init__(self, calendar_path: str, block_before_min: int, block_after_min: int,
                 tz: ZoneInfo | None = None) -> None:
        self._block_before = timedelta(minutes=block_before_min)
        self._block_after = timedelta(minutes=block_after_min)
        self._tz = tz or _DEFAULT_TZ
        self._calendar_path = calendar_path
        self._events = self._load_calendar(calendar_path)

    def reload(self) -> None:
        """Re-read the calendar file from disk."""
        self._events = self._load_calendar(self._calendar_path)

    def should_block(self, timestamp: datetime) -> tuple[bool, str]:
        """Check if trading should be blocked at this timestamp.

        Returns (blocked, event_name). event_name is '' if not blocked.
        Only high-impact events trigger blocks.
        Handles both tz-aware and naive timestamps by normalising to the
        configured trading timezone.
        """
        if timestamp.tzinfo is None:
            ts = timestamp.replace(tzinfo=self._tz)
        else:
            ts = timestamp.astimezone(self._tz)

        for event_time, event_name in self._events:
            window_start = event_time - self._block_before
            window_end = event_time + self._block_after
            if window_start <= ts <= window_end:
                return True, event_name
        return False, ""

    def _load_calendar(self, path: str) -> list[tuple[datetime, str]]:
        """Load and parse the calendar JSON file.

        Returns list of (event_datetime, event_name) for high-impact events only.
        Returns empty list if file is missing or malformed (fail open).
        """
        try:
            text = Path(path).read_text()
            raw = json.loads(text)
        except (FileNotFoundError, json.JSONDecodeError) as e:
            logger.warning(f"Could not load economic calendar from {path}: {e}")
            return []

        events = []
        for entry in raw:
            if entry.get("impact") != "high":
                continue
            try:
                dt = datetime.strptime(f"{entry['date']} {entry['time']}", "%Y-%m-%d %H:%M")
                dt = dt.replace(tzinfo=self._tz)
                events.append((dt, entry["event"]))
            except (KeyError, ValueError) as e:
                logger.warning(f"Skipping malformed calendar entry: {entry} — {e}")
        return events
