from __future__ import annotations

"""Automated economic calendar refresh.

Pulls high-impact US macro events from a provider (default: Financial Modeling Prep)
and merges them into `config/economic_calendar.json`. Events outside the requested
window are preserved so partial refreshes never lose far-future entries.

Fails closed: any fetch/parse error leaves the existing calendar untouched so
`NewsGate` never loses its data.
"""

import json
import logging
import os
from abc import ABC, abstractmethod
from datetime import date, datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import requests

# FMP's /stable/economic-calendar returns timestamps in UTC. Persisted calendar
# entries must be in US/Eastern (NewsGate interprets bare HH:MM as ET) so all
# fetches convert to ET before writing.
_FMP_SOURCE_TZ = ZoneInfo("UTC")
_PERSIST_TZ = ZoneInfo("America/New_York")

logger = logging.getLogger(__name__)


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
    """Map provider-specific event names to canonical short forms."""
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


class FMPProvider(CalendarProvider):
    """Financial Modeling Prep — uses the post-2025 stable API.

    The legacy ``/api/v3/economic_calendar`` endpoint was retired August 31,
    2025. New keys (and refreshed legacy keys) only authenticate against
    ``/stable/economic-calendar``. Response shape is identical aside from
    the endpoint path and slight capitalization differences (impact
    "High"/"Medium"/"Low") — handled below by lowercasing before compare.

    https://site.financialmodelingprep.com/developer/docs#economic-calendar
    """

    BASE_URL = "https://financialmodelingprep.com/stable/economic-calendar"
    TIMEOUT = 10

    def __init__(self, api_key: str) -> None:
        self._api_key = api_key

    def fetch(self, start: date, end: date) -> list[dict]:
        url = (f"{self.BASE_URL}?from={start.isoformat()}"
               f"&to={end.isoformat()}&apikey={self._api_key}")
        try:
            resp = requests.get(url, timeout=self.TIMEOUT)
            resp.raise_for_status()
            raw = resp.json()
        except Exception as e:
            logger.warning(f"FMP calendar fetch failed: {e}")
            return []

        events: list[dict] = []
        for entry in raw:
            if entry.get("country") != "US":
                continue
            impact = str(entry.get("impact", "")).lower()
            if impact != "high":
                continue
            raw_dt = entry.get("date")
            if not raw_dt:
                continue
            try:
                dt_utc = datetime.strptime(raw_dt, "%Y-%m-%d %H:%M:%S").replace(
                    tzinfo=_FMP_SOURCE_TZ
                )
            except ValueError:
                logger.warning(f"Skipping malformed date: {raw_dt}")
                continue
            # Convert UTC → ET so the persisted date/time match NewsGate's
            # interpretation. ET conversion can also shift the calendar date
            # (e.g. an FMP entry at 02:00 UTC becomes 21:00 the prior day ET).
            dt_et = dt_utc.astimezone(_PERSIST_TZ)
            events.append({
                "date": dt_et.strftime("%Y-%m-%d"),
                "time": dt_et.strftime("%H:%M"),
                "event": normalize_event_name(entry.get("event", "")),
                "impact": "high",
                "timezone": "America/New_York",
            })
        return events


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
    # Dedup by (date, time, event)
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
