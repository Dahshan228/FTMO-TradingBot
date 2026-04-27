from __future__ import annotations

"""Intent helper -- bots persist a structured snapshot of their last decision
to the state KV so the dashboard can show *why* the bot is doing what it's
doing without re-running any trading logic itself.
"""

import json
import logging
from datetime import datetime, timezone
from typing import Any

logger = logging.getLogger(__name__)

_VALID_DIRECTIONS = {"flat", "long", "short", "held_long", "held_short", "halted"}


def build_intent(
    *,
    direction: str,
    reason: str,
    key_metric: dict[str, Any] | None = None,
    threshold: dict[str, Any] | None = None,
    next_check_utc: str | None = None,
) -> dict[str, Any]:
    """Construct an intent dict matching the schema in the design spec.

    Auto-stamps ``ts`` with the current UTC time. Validates ``direction``
    against the allowed set so a typo is caught at the writer, not silently
    rendered in the dashboard.
    """
    if direction not in _VALID_DIRECTIONS:
        raise ValueError(
            f"intent direction must be one of {sorted(_VALID_DIRECTIONS)}, got {direction!r}"
        )
    return {
        "ts": datetime.now(timezone.utc).isoformat(),
        "direction": direction,
        "reason": reason,
        "key_metric": key_metric,
        "threshold": threshold,
        "next_check_utc": next_check_utc,
    }


def write_intent(state, key: str, intent: dict[str, Any]) -> None:
    """Persist an intent dict to the KV. ``state`` is anything that exposes
    ``set_state(key, value)``. Write failures are logged at WARNING and
    swallowed -- intent persistence must never abort a trade decision.
    """
    try:
        state.set_state(key, json.dumps(intent))
    except Exception as exc:
        logger.warning("write_intent failed for key=%s: %s", key, exc)
