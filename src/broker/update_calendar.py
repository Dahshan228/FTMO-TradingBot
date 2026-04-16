from __future__ import annotations

"""CLI entry point for refreshing the economic calendar.

Usage:
    python -m src.broker.update_calendar [--days 60] [--start YYYY-MM-DD] [--end YYYY-MM-DD]

Requires env var FMP_API_KEY (Financial Modeling Prep). Free tier is sufficient.
"""

import argparse
import logging
import os
import sys
from datetime import date, datetime, timedelta

from src.broker.calendar_updater import CalendarUpdater, FMPProvider
from src.config import load_config


def main() -> int:
    parser = argparse.ArgumentParser(description="Refresh the economic calendar")
    parser.add_argument("--days", type=int, default=60,
                        help="Refresh events from today through today+N days (default: 60)")
    parser.add_argument("--start", type=str, help="Start date YYYY-MM-DD (overrides --days)")
    parser.add_argument("--end", type=str, help="End date YYYY-MM-DD (overrides --days)")
    parser.add_argument("--config", default="config/settings.yaml")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s: %(message)s")
    logger = logging.getLogger(__name__)

    api_key = os.environ.get("FMP_API_KEY")
    if not api_key:
        logger.error("FMP_API_KEY env var not set — cannot refresh calendar")
        return 1

    config = load_config(args.config)
    path = config.get("news", {}).get("calendar_path", "config/economic_calendar.json")

    if args.start and args.end:
        start = datetime.strptime(args.start, "%Y-%m-%d").date()
        end = datetime.strptime(args.end, "%Y-%m-%d").date()
    else:
        start = date.today()
        end = start + timedelta(days=args.days)

    logger.info(f"Refreshing calendar {path} for {start}..{end}")
    updater = CalendarUpdater(FMPProvider(api_key=api_key), path)
    n = updater.update(start, end)
    if n == 0:
        logger.warning("No events refreshed — calendar not updated")
        return 2
    logger.info(f"Calendar now contains {n} events")
    return 0


if __name__ == "__main__":
    sys.exit(main())
