from __future__ import annotations

"""Process supervisor for the live trading loop.

Wraps ``python -m src.broker.main`` in a restart loop with exponential backoff.
Exits cleanly on SIGINT / SIGTERM (forwards the signal to the child). A
crash-loop brake stops supervision if the child crashes more than
``MAX_RESTARTS_PER_HOUR`` times in a rolling hour — better to alert a human
than to hammer broker auth on a fundamental failure.

Usage::

    python -m scripts.run_forever           # paper mode
    python -m scripts.run_forever --live    # live mode (still prompts inside main)

Restart count + last-restart-reason is written to the state DB so the
dashboard can surface crash cadence.
"""

import argparse
import logging
import os
import signal
import subprocess
import sys
import time
from collections import deque
from datetime import datetime, timezone

from src.config import load_config
from src.data.database import Database

logger = logging.getLogger(__name__)

MIN_BACKOFF_S = 30.0
MAX_BACKOFF_S = 300.0
MAX_RESTARTS_PER_HOUR = 10
BRAKE_WINDOW_S = 3600.0


def _run_once(extra_args: list[str]) -> int:
    """Launch the main loop in a subprocess, forward signals, return exit code.

    The supervisor's own SIGINT/SIGTERM handler re-raises after forwarding so
    ``wait()`` returns and the outer loop can check ``_shutdown_requested``.
    """
    cmd = [sys.executable, "-m", "src.broker.main", *extra_args]
    logger.info(f"Launching: {' '.join(cmd)}")
    proc = subprocess.Popen(cmd)
    try:
        return proc.wait()
    except KeyboardInterrupt:
        proc.send_signal(signal.SIGINT)
        try:
            return proc.wait(timeout=30)
        except subprocess.TimeoutExpired:
            proc.kill()
            return -1


def _record_restart(db_path: str, count: int, reason: str) -> None:
    """Write supervisor state to the DB so the dashboard can display it.

    Best-effort — any DB error here must not keep us from restarting the loop,
    so we log and swallow."""
    try:
        db = Database(db_path)
        db.create_tables()
        db.set_state("supervisor_restarts", str(count))
        db.set_state("supervisor_last_restart_iso", datetime.now(timezone.utc).isoformat())
        db.set_state("supervisor_last_reason", reason)
    except Exception as exc:
        logger.warning(f"Could not record supervisor state: {exc}")


def main() -> int:
    parser = argparse.ArgumentParser(description="Supervisor — restarts the live loop on crash")
    parser.add_argument("--live", action="store_true", help="Pass --live to main")
    args, unknown = parser.parse_known_args()
    extra = (["--live"] if args.live else []) + unknown

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s supervisor: %(message)s",
    )

    config = load_config()
    db_path = config["data"]["db_path"]

    shutdown = {"flag": False}

    def _handle_signal(sig, frame):
        logger.info(f"Supervisor received signal {sig}; no further restarts.")
        shutdown["flag"] = True

    signal.signal(signal.SIGINT, _handle_signal)
    signal.signal(signal.SIGTERM, _handle_signal)

    backoff = MIN_BACKOFF_S
    restart_count = 0
    restart_times: deque[float] = deque()

    while not shutdown["flag"]:
        start = time.monotonic()
        code = _run_once(extra)
        elapsed = time.monotonic() - start

        if shutdown["flag"]:
            logger.info(f"Child exited with code {code} after supervisor shutdown signal — stopping.")
            return code

        if code == 0:
            logger.info("Child exited cleanly (code 0) — supervisor stopping.")
            return 0

        restart_count += 1
        reason = f"exit_code={code}"
        _record_restart(db_path, restart_count, reason)

        now = time.monotonic()
        restart_times.append(now)
        while restart_times and (now - restart_times[0]) > BRAKE_WINDOW_S:
            restart_times.popleft()
        if len(restart_times) >= MAX_RESTARTS_PER_HOUR:
            logger.error(
                f"Crash-loop brake: {len(restart_times)} restarts in the last hour. "
                "Refusing further restarts. Investigate — something is wrong "
                "beyond a transient failure."
            )
            _record_restart(db_path, restart_count, f"crash_loop_brake exit={code}")
            return 2

        # Reset backoff if the child was up for >5min — it crashed later, not
        # immediately, so the retry clock doesn't need to grow.
        if elapsed > 300:
            backoff = MIN_BACKOFF_S
        else:
            backoff = min(backoff * 2, MAX_BACKOFF_S)

        logger.warning(
            f"Child exited with code {code} after {elapsed:.0f}s. "
            f"Restarting in {backoff:.0f}s (restart #{restart_count})."
        )
        _sleep_interruptibly(backoff, shutdown)

    return 0


def _sleep_interruptibly(seconds: float, shutdown: dict) -> None:
    """Sleep in 1s increments so a Ctrl+C during backoff unblocks quickly."""
    end = time.monotonic() + seconds
    while not shutdown["flag"] and time.monotonic() < end:
        time.sleep(min(1.0, end - time.monotonic()))


if __name__ == "__main__":
    sys.exit(main())
