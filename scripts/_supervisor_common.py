from __future__ import annotations

"""Shared helpers for process supervisors (run_forever.py / run_forever_btc.py).

Extracted so both supervisors use exactly the same backoff/restart-record/
MT5-health logic without code duplication.
"""

import logging
import os
import time
from datetime import datetime, timezone

logger = logging.getLogger(__name__)

DEADMAN_PING_INTERVAL_S = 300.0


def maybe_ping_deadman(state: dict) -> None:
    """Ping an external dead-man's-switch URL (healthchecks.io style).

    Set ``DEADMAN_PING_URL`` in .env to enable; leave unset to disable.
    The external service alerts the operator when pings STOP arriving —
    the one failure mode bot-side alerting cannot cover: if this machine
    dies, the FTMO gates and Discord alerts die with it, while positions
    stay open at the broker with only server-side stops standing.

    Call once per supervisor tick; throttles itself to one request every
    ``DEADMAN_PING_INTERVAL_S`` via ``state`` (any mutable dict owned by
    the caller's loop). Best-effort — never raises.
    """
    url = os.environ.get("DEADMAN_PING_URL", "").strip()
    if not url:
        return
    # First call always pings. A default of 0.0 would silently throttle
    # the first ping on any machine with uptime under the interval —
    # time.monotonic() counts from boot, so 0.0 means "pinged at boot".
    now = time.monotonic()
    last = state.get("last_deadman_ping")
    if last is not None and now - last < DEADMAN_PING_INTERVAL_S:
        return
    state["last_deadman_ping"] = now
    try:
        import requests

        requests.get(url, timeout=5)
    except Exception as exc:
        logger.warning(f"Dead-man's-switch ping failed: {exc}")


def check_mt5_health(config: dict) -> bool:
    """Return True if MT5 is healthy or not in use; False if terminal disconnected.

    Called periodically from the supervisor wait loop.  When the terminal
    reports disconnected (terminal_info() returns None) the supervisor should
    terminate the child so it restarts fresh — MT5 reconnects on the next
    initialize() call inside MT5Adapter.__init__.

    L1 fix: call mt5.initialize() before terminal_info() so we get a valid
    session.  Without this, terminal_info() returns None from an uninitialised
    session and the supervisor would restart the child every 30 s unconditionally.

    Returns True (healthy / skip) in these cases:
    - provider != "mt5"
    - MetaTrader5 package not importable (non-Windows host, or not installed)
    - mt5.initialize() fails (terminal not running — let the child deal with it)
    - Any unexpected exception from the terminal_info() call

    Returns False only when the package is importable AND terminal_info()
    explicitly returns None after a successful initialize(), signalling disconnection.
    """
    if config.get("broker", {}).get("provider") != "mt5":
        return True
    try:
        import MetaTrader5 as mt5
        # L1 fix: initialize() first so the session is valid before querying.
        if not mt5.initialize():
            # Terminal not running or not accessible — not our job to act on this
            # from the supervisor; the child will fail to connect and we restart it.
            return True
        try:
            info = mt5.terminal_info()
            return info is not None
        finally:
            mt5.shutdown()
    except Exception as exc:
        logger.warning(f"MT5 health check failed: {exc}")
        return True  # don't trigger restart on import or unexpected error


def record_restart(
    db_path: str,
    count: int,
    reason: str,
    prefix: str = "supervisor",
) -> None:
    """Write supervisor state to the DB so the dashboard can display it.

    Best-effort — any DB error must not prevent us from restarting the loop.
    ``prefix`` allows the BTC supervisor to write separate keys
    (btc_supervisor_*) without colliding with the equity-bot keys.
    """
    try:
        from src.data.database import Database
        db = Database(db_path)
        db.create_tables()
        db.set_state(f"{prefix}_restarts", str(count))
        db.set_state(
            f"{prefix}_last_restart_iso",
            datetime.now(timezone.utc).isoformat(),
        )
        db.set_state(f"{prefix}_last_reason", reason)
    except Exception as exc:
        logger.warning(f"Could not record supervisor state ({prefix}): {exc}")


def sleep_interruptibly(seconds: float, shutdown: dict) -> None:
    """Sleep in 1 s increments so a Ctrl+C during backoff unblocks quickly."""
    end = time.monotonic() + seconds
    while not shutdown["flag"] and time.monotonic() < end:
        time.sleep(min(1.0, end - time.monotonic()))
