from __future__ import annotations

"""Automated economic calendar refresh.

Pulls high-impact macro events from a provider (default: Financial Modeling Prep)
and merges them into `config/economic_calendar.json`. By default we include US
plus the major forex-relevant central banks (BoJ, BoE, ECB) so the news gate
can protect both the equity bot (US events) and the forex bot (which trades
JPY/GBP/EUR pairs and is exposed to those central-bank decisions). Events
outside the requested window are preserved so partial refreshes never lose
far-future entries.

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

# Countries whose high-impact events go into the calendar. US for the equity
# LightGBM bot; JP/GB/UK/EU for the forex bot's pairs (USDJPY, GBPJPY, GBPUSD)
# which are highly sensitive to BoJ, BoE, and ECB decisions. We include both
# "GB" (ISO) and "UK" because providers vary on which they use. Including
# non-US events does NOT meaningfully over-protect the equity bot because
# most foreign central-bank announcements occur outside NYSE cash hours
# (BoJ ~03:00 ET, ECB/BoE pre-market) when the equity bot is flat anyway.
_DEFAULT_COUNTRIES = frozenset({"US", "JP", "GB", "UK", "EU"})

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

    def __init__(self, api_key: str,
                 countries: frozenset[str] | None = None) -> None:
        self._api_key = api_key
        self._countries = countries if countries is not None else _DEFAULT_COUNTRIES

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
            country = entry.get("country", "")
            if country not in self._countries:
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
                "country": country,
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

        # Belt-and-braces: even when ``new`` is non-empty, if zero high-impact
        # entries exist in the requested window, replacing existing events
        # would silently drop FOMC/CPI/NFP entries the bot trades against.
        # FMP labelling glitches that flag every event as medium-impact for
        # a week have been observed historically. Treat this as equivalent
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
