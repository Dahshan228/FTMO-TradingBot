"""Post a test message to the configured Discord webhook.

Quick connectivity check before launch. Verifies:
  1. DISCORD_WEBHOOK_URL env var is set
  2. The webhook is valid (not deleted / rate-limited)
  3. The message reaches the channel (visual confirmation by operator)

Run: python -m scripts.test_discord_webhook
"""
from __future__ import annotations

import logging
import os
import sys
from datetime import datetime

import requests

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)


def main() -> int:
    url = os.environ.get("DISCORD_WEBHOOK_URL")
    if not url:
        logger.error("DISCORD_WEBHOOK_URL env var not set — set it in .env "
                     "and re-source before running this test.")
        return 2

    title = "Webhook connectivity test"
    body_text = (
        f"FTMO bot stack webhook test\n"
        f"Sent: {datetime.now().isoformat(timespec='seconds')}\n"
        f"If you see this, the webhook is live and operator will receive alerts."
    )
    body = {
        "embeds": [{
            "title": title,
            "description": body_text,
            "color": 0x3498DB,  # informational blue
        }]
    }
    try:
        resp = requests.post(url, json=body, timeout=10)
        resp.raise_for_status()
        logger.info("Webhook POST returned HTTP %s — check Discord channel.",
                    resp.status_code)
        return 0
    except Exception as exc:
        logger.error("Webhook POST failed: %s", exc)
        return 1


if __name__ == "__main__":
    sys.exit(main())
