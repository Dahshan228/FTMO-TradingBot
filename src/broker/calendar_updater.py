from __future__ import annotations

"""Economic calendar refresh — gov-direct workflow.

Loads high-impact macro events from a hand-maintained JSON file rather than a
commercial API. Source coverage is US (Fed, BLS, BEA) plus the major
forex-relevant central banks (BoJ, BoE, ECB), so the news gate protects both
the equity bot (US events) and the forex bot (which trades JPY/GBP pairs and
is exposed to those central-bank decisions).

The weekly refresh job exists only to fire a runway alert when the cached
calendar is approaching expiry. The operator repopulates the file by hand from
the official central-bank and statistics-agency calendars (see
``StaticFileProvider`` docstring for source URLs). This eliminates vendor
risk — gov sources never deprecate endpoints or gate them behind paywalls.
"""

import json
import logging
import os
from abc import ABC, abstractmethod
from datetime import date, datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

logger = logging.getLogger(__name__)


# Canonical short forms for event names. Kept here (rather than in the
# provider) so future provider implementations share the same canonical
# labels and the news gate sees consistent strings.
_EVENT_NAME_PATTERNS: list[tuple[str, list[str]]] = [
    ("FOMC Decision", ["fomc interest rate", "fed interest rate", "fomc decision",
                       "fed funds rate", "federal funds rate"]),
    ("CPI",           ["consumer price index", "cpi"]),
    ("NFP",           ["nonfarm payrolls", "non farm payrolls", "non-farm payrolls", "nfp"]),
    ("PCE",           ["pce price index", "personal consumption expenditures", "pce"]),
    ("GDP",           ["gross domestic product", "gdp"]),
    ("PPI",           ["producer price index", "ppi"]),
    ("Retail Sales",  ["retail sales"]),
    ("ISM",           ["ism manufacturing", "ism services", "ism non-manufacturing"]),
    ("Jobless Claims", ["initial jobless claims"]),
]


def normalize_event_name(raw: str) -> str:
    """Map source-specific event names to canonical short forms."""
    lower = raw.lower()
    for canonical, patterns in _EVENT_NAME_PATTERNS:
        for p in patterns:
            if p in lower:
                return canonical
    return raw


class CalendarProvider(ABC):
    @abstractmethod
    def fetch(self, start: date, end: date) -> list[dict]:
        """Return list of normalized event dicts for the window."""
        ...


class StaticFileProvider(CalendarProvider):
    """Reads events from a hand-maintained JSON file. Zero HTTP dependencies.

    Gov-direct workflow: operator populates a local JSON file with high-impact
    events sourced from official central-bank and statistics-agency calendars
    (Fed, BLS, BEA, ECB, BoJ, BoE) on a quarterly cadence. The file IS the
    source of truth; the weekly refresh job is idempotent (returns the same
    events that are already in the file) and exists only to trigger the
    runway alert when forward coverage drops below the configured threshold.

    Refresh sources (verified URLs as of 2026-05):
      - federalreserve.gov/monetarypolicy/fomccalendars.htm  (FOMC)
      - bls.gov/schedule/news_release/                       (CPI/NFP/PCE/PPI)
      - bea.gov/news/schedule                                (PCE/GDP)
      - ecb.europa.eu/press/calendars/mgcgc/                 (ECB)
      - boj.or.jp/en/mopo/mpmsche_minu/                      (BoJ)
      - bankofengland.co.uk/monetary-policy/upcoming-mpc-dates (BoE)
    """

    def __init__(self, path: str) -> None:
        self._path = Path(path)

    def fetch(self, start: date, end: date) -> list[dict]:
        if not self._path.exists():
            logger.warning(f"StaticFileProvider: file not found at {self._path}")
            return []
        try:
            raw = json.loads(self._path.read_text())
        except (OSError, json.JSONDecodeError) as e:
            logger.warning(f"StaticFileProvider: failed to read {self._path}: {e}")
            return []
        if not isinstance(raw, list):
            logger.warning(f"StaticFileProvider: expected list, got {type(raw).__name__}")
            return []

        events: list[dict] = []
        for entry in raw:
            if not isinstance(entry, dict):
                continue
            raw_date = entry.get("date")
            if not raw_date:
                continue
            try:
                d = datetime.strptime(raw_date, "%Y-%m-%d").date()
            except ValueError:
                continue
            if not (start <= d <= end):
                continue
            # Apply event-name normalization so hand-edited entries with
            # provider-style names ("Fed Funds Rate", "Consumer Price Index")
            # round-trip to canonical short forms ("FOMC Decision", "CPI")
            # and consumers searching by canonical name don't miss them.
            normalized = dict(entry)
            if "event" in normalized:
                normalized["event"] = normalize_event_name(normalized["event"])
            events.append(normalized)
        return events


def missed_scheduled_refresh(
    path: str,
    now: datetime | None = None,
    refresh_dow: int = 6,
    refresh_hour: int = 18,
    tz: ZoneInfo | None = None,
) -> bool:
    """Return True if the calendar's mtime is older than the most recent scheduled refresh.

    Proxies "did the Sunday 18:00 cron job actually fire?" via file mtime.
    Successful refreshes write the file (`update()` -> tmp + os.replace),
    so a missed weekly run leaves an older mtime than the most recent
    scheduled fire time. Callers use this on bot startup to detect a
    missed refresh and run it now -- APScheduler does not replay missed
    cron triggers across restarts.

    `refresh_dow` follows `datetime.weekday()` (Mon=0..Sun=6); defaults
    match the `live_loop` cron (`day_of_week='sun', hour=18`).
    """
    p = Path(path)
    if not p.exists():
        return True
    z = tz or ZoneInfo("America/New_York")
    ref = now if now is not None else datetime.now(z)
    if ref.tzinfo is None:
        ref = ref.replace(tzinfo=z)
    days_back = (ref.weekday() - refresh_dow) % 7
    last_refresh_dt = (ref - timedelta(days=days_back)).replace(
        hour=refresh_hour, minute=0, second=0, microsecond=0
    )
    if last_refresh_dt > ref:
        last_refresh_dt -= timedelta(days=7)
    mtime = datetime.fromtimestamp(p.stat().st_mtime, tz=z)
    return mtime < last_refresh_dt


def calendar_runway_days(path: str, now_date: date) -> int:
    """Return days between ``now_date`` and the latest event in the file.

    Negative result signals "calendar has no future coverage" (file missing,
    malformed, empty, or all events already passed). The weekly refresh job
    uses this to alert the operator that it's time to repopulate from gov
    sources — without it, the news gate would silently lose protection as
    the cached events age out.
    """
    p = Path(path)
    if not p.exists():
        return -1
    try:
        raw = json.loads(p.read_text())
    except (OSError, json.JSONDecodeError):
        return -1
    if not isinstance(raw, list):
        return -1
    latest: date | None = None
    for entry in raw:
        if not isinstance(entry, dict):
            continue
        s = entry.get("date")
        if not s:
            continue
        try:
            d = datetime.strptime(s, "%Y-%m-%d").date()
        except ValueError:
            continue
        if latest is None or d > latest:
            latest = d
    if latest is None:
        return -1
    return (latest - now_date).days


def _event_key(e: dict) -> tuple[str, str]:
    return (e.get("date", ""), e.get("time", ""))


def merge_events(
    existing: list[dict],
    new: list[dict],
    start: date,
    end: date,
) -> list[dict]:
    """Combine existing + new events, with new overwriting inside [start, end].

    Events outside the window from the existing list are preserved. Inside the
    window, existing entries are dropped and the new ones take their place.
    Output is sorted by (date, time).
    """
    def _in_window(e: dict) -> bool:
        try:
            d = datetime.strptime(e["date"], "%Y-%m-%d").date()
        except (KeyError, ValueError):
            return False
        return start <= d <= end

    preserved = [e for e in existing if not _in_window(e)]
    combined = preserved + [e for e in new if _in_window(e)]
    seen: set[tuple] = set()
    deduped: list[dict] = []
    for e in combined:
        key = (e.get("date"), e.get("time"), e.get("event"))
        if key in seen:
            continue
        seen.add(key)
        deduped.append(e)
    deduped.sort(key=_event_key)
    return deduped


class CalendarUpdater:
    """Reads, refreshes, and writes the economic calendar JSON file."""

    def __init__(self, provider: CalendarProvider, path: str) -> None:
        self._provider = provider
        self._path = Path(path)

    def update(self, start: date, end: date) -> int:
        """Fetch new events for [start, end], merge into the file.

        Returns the total number of events in the merged output. Returns 0
        (and leaves the file untouched) if the provider returned nothing —
        this is the signal for "refresh skipped, stale data preserved".
        """
        new = self._provider.fetch(start, end)
        if not new:
            logger.warning("Provider returned no events; leaving calendar untouched")
            return 0

        # Belt-and-braces: even when ``new`` is non-empty, if zero high-impact
        # entries exist in the requested window, replacing existing events
        # would silently drop FOMC/CPI/NFP entries the bot trades against.
        # A source-side labelling glitch flagging every event as medium-impact
        # for a week has been observed historically. Treat this as equivalent
        # to an empty fetch and keep the prior file in place.
        new_high_impact = sum(1 for e in new if e.get("impact") == "high")
        if new_high_impact == 0:
            logger.warning(
                f"Provider returned {len(new)} events but ZERO high-impact "
                f"for {start}..{end}; leaving calendar untouched (would "
                "otherwise overwrite existing high-impact entries)."
            )
            return 0

        existing = self._load_existing()
        merged = merge_events(existing, new, start, end)
        self._path.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = self._path.with_suffix(".tmp")
        tmp_path.write_text(json.dumps(merged, indent=2))
        os.replace(tmp_path, self._path)
        logger.info(f"Wrote {len(merged)} events to {self._path} "
                    f"({len(new)} fetched for {start}..{end})")
        return len(merged)

    def _load_existing(self) -> list[dict]:
        if not self._path.exists():
            return []
        try:
            return json.loads(self._path.read_text())
        except json.JSONDecodeError as e:
            logger.warning(f"Existing calendar is malformed, discarding: {e}")
            return []
