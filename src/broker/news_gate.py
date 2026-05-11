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

    # A calendar with no upcoming events within this horizon is suspect: either
    # the calendar was never refreshed or the refresh provider returned empty.
    # We log it but don't auto-block so a genuinely quiet week (post-holiday)
    # doesn't halt trading. Caller surfaces the flag via ``is_stale``.
    STALE_HORIZON_DAYS = 14

    # Distinct (but numerically equal) threshold used by the
    # latest-event-age check: even when SOME upcoming events fall inside
    # ``STALE_HORIZON_DAYS``, the calendar is still treated as stale if the
    # *latest* scheduled event is closer than ``CALENDAR_STALE_THRESHOLD_DAYS``
    # to ``now``. That catches "operator skipped the quarterly refresh and the
    # file is running out of coverage" — the silent-pass mode where the
    # forward-looking horizon check would otherwise pass on a few near-term
    # events while the rest of the calendar is empty.
    CALENDAR_STALE_THRESHOLD_DAYS = 14

    def __init__(self, calendar_path: str, block_before_min: int, block_after_min: int,
                 tz: ZoneInfo | None = None) -> None:
        self._block_before = timedelta(minutes=block_before_min)
        self._block_after = timedelta(minutes=block_after_min)
        self._tz = tz or _DEFAULT_TZ
        self._calendar_path = calendar_path
        self._is_loaded: bool = False
        self._load_error: str = ""
        self._events: list[tuple[datetime, str]] = []
        self._events = self._load_calendar(calendar_path)

    @property
    def is_loaded(self) -> bool:
        """True iff the calendar file was parsed successfully on the most
        recent load attempt. An empty but well-formed file counts as loaded."""
        return self._is_loaded

    @property
    def load_error(self) -> str:
        """Last load error message (empty when loaded successfully)."""
        return self._load_error

    def is_stale(self, now: datetime | None = None,
                 horizon_days: int | None = None) -> bool:
        """Return True when the loaded calendar has no events within the
        configured horizon. A parseable file can still be months out of date —
        e.g. the operator hasn't manually refreshed for a while but the file
        itself still loads. Callers should alert on this rather than silently
        trading through whatever events actually happen.
        """
        if not self._is_loaded:
            return True
        horizon = horizon_days if horizon_days is not None else self.STALE_HORIZON_DAYS
        ref = (now or datetime.now(self._tz))
        if ref.tzinfo is None:
            ref = ref.replace(tzinfo=self._tz)
        cutoff = ref + timedelta(days=horizon)
        for event_time, _ in self._events:
            if ref <= event_time <= cutoff:
                return False
        return True

    def latest_event_age_days(self, now: datetime | None = None) -> float:
        """Return ``(latest_event_time - now).total_seconds() / 86400``.

        Positive means the latest scheduled event is in the future (calendar
        still has runway). Negative means the file's last event has already
        passed (calendar has zero forward coverage).

        Returns ``-inf`` if there are no events at all so the caller's
        ``< threshold`` check fails-closed unambiguously.
        """
        if not self._events:
            return float("-inf")
        ref = now or datetime.now(self._tz)
        if ref.tzinfo is None:
            ref = ref.replace(tzinfo=self._tz)
        latest_event_time = max(t for t, _ in self._events)
        delta = latest_event_time - ref
        return delta.total_seconds() / 86400.0

    def reload(self) -> None:
        """Re-read the calendar file from disk. Updates ``is_loaded``."""
        self._events = self._load_calendar(self._calendar_path)

    def should_block(self, timestamp: datetime) -> tuple[bool, str]:
        """Check if trading should be blocked at this timestamp.

        Returns (blocked, event_name). event_name is '' if not blocked.

        Fail-closed on TWO failure modes:
          1. Load failure: file missing or corrupt → ``"calendar_unavailable"``.
          2. Stale calendar: file loaded but no events within
             ``STALE_HORIZON_DAYS`` of ``timestamp`` → ``"calendar_stale"``.
             A successfully-parsed-but-months-old file (operator missed
             the quarterly refresh) used to slip through the
             load check and let the bot trade through CPI/FOMC because
             the events weren't in the file. Stale-not-closed bug fixed.

        Operator clears the block by refreshing the calendar (dashboard
        button or ``calendar_updater``).

        Handles both tz-aware and naive timestamps by normalising to the
        configured trading timezone.
        """
        if not self._is_loaded:
            return True, "calendar_unavailable"

        if timestamp.tzinfo is None:
            ts = timestamp.replace(tzinfo=self._tz)
        else:
            ts = timestamp.astimezone(self._tz)

        # Stale check 1: if no events fall within the freshness horizon of
        # the given timestamp, the file is too old to trust. This is the
        # silent-failure mode where the operator skipped a quarterly
        # refresh and the file itself still loads.
        if self.is_stale(now=ts):
            return True, "calendar_stale"

        # Stale check 2: even when SOME events fall inside the forward
        # horizon, the calendar can still be running out of coverage if the
        # *latest* scheduled event is too close to now. A forward-looking
        # horizon check alone would silently pass with just one near-term
        # event while the operator has not refreshed the file in months.
        if self.latest_event_age_days(now=ts) < self.CALENDAR_STALE_THRESHOLD_DAYS:
            return True, "calendar_stale"

        for event_time, event_name in self._events:
            window_start = event_time - self._block_before
            window_end = event_time + self._block_after
            if window_start <= ts <= window_end:
                return True, event_name
        return False, ""

    def _load_calendar(self, path: str) -> list[tuple[datetime, str]]:
        """Load and parse the calendar JSON file.

        Returns list of (event_datetime, event_name) for high-impact events only.
        On missing/corrupt file, sets ``_is_loaded=False`` and returns empty —
        ``should_block`` then fails closed.
        """
        try:
            text = Path(path).read_text()
            raw = json.loads(text)
        except (FileNotFoundError, json.JSONDecodeError) as e:
            msg = f"Could not load economic calendar from {path}: {e}"
            logger.error(msg)
            self._is_loaded = False
            self._load_error = str(e)
            return []

        events = []
        skipped: list[str] = []
        # Tolerate up to 10% of HIGH-IMPACT entries failing to parse (with a
        # floor of 20) before declaring the calendar untrustworthy. Computing
        # the threshold off ``len(raw)`` would inflate the budget by every
        # low/medium-impact entry the loop skips, letting 100% of high-impact
        # rows fail silently when the calendar is mostly low-impact noise —
        # exactly the scenario where a malformed manual entry breaks the
        # rows we actually trade against.
        high_impact_count = sum(1 for e in raw if e.get("impact") == "high")
        SKIP_TOLERANCE = max(20, int(0.1 * high_impact_count))
        for entry in raw:
            if entry.get("impact") != "high":
                continue
            try:
                dt = datetime.strptime(f"{entry['date']} {entry['time']}", "%Y-%m-%d %H:%M")
                # Honor explicit timezone field when present (entries are
                # written with timezone="America/New_York"); otherwise fall
                # back to the gate's configured tz so legacy entries stay valid.
                # If the explicit tz is malformed (typo etc.) we now SKIP the
                # entry rather than silently reinterpret as gate-tz, since the
                # latter shifts the event by 4-5 hours and blocks the wrong
                # window.
                entry_tz_name = entry.get("timezone")
                if entry_tz_name:
                    try:
                        dt = dt.replace(tzinfo=ZoneInfo(entry_tz_name)).astimezone(self._tz)
                    except Exception as tz_exc:
                        logger.warning(
                            f"Skipping calendar entry with bad timezone "
                            f"{entry_tz_name!r}: {entry} — {tz_exc}"
                        )
                        skipped.append(f"{entry}: bad timezone {entry_tz_name!r}")
                        continue
                else:
                    dt = dt.replace(tzinfo=self._tz)
                events.append((dt, entry["event"]))
            except (KeyError, ValueError) as e:
                # Skip the bad row but keep the rest. Failing the entire calendar
                # on a single typo'd row blocks all trading until manual fix —
                # too brittle when calendars come from third-party providers.
                logger.warning(f"Skipping malformed calendar entry: {entry} — {e}")
                skipped.append(f"{entry}: {e}")
                continue
        if len(skipped) > SKIP_TOLERANCE:
            # Calendar is too degraded to trust. Fail-closed: should_block
            # treats _is_loaded=False as "block all trading" via the existing
            # gate logic.
            logger.error(
                f"News gate: {len(skipped)} entries failed to parse "
                f"(tolerance {SKIP_TOLERANCE}). Calendar marked unloaded "
                f"so should_block fails closed."
            )
            self._is_loaded = False
            self._load_error = (
                f"{len(skipped)} entries skipped (>{SKIP_TOLERANCE} tolerance): "
                f"{'; '.join(skipped[:5])}"
            )
            return []
        self._is_loaded = True
        self._load_error = (
            f"{len(skipped)} entries skipped: {'; '.join(skipped[:3])}"
            if skipped else ""
        )
        return events
