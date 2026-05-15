from __future__ import annotations

"""Process supervisor for the shadow validation framework.

Wraps `python -m src.broker.shadow_main` in a restart loop with exponential
backoff. Mirrors `scripts/run_forever_btc.py` but targets the shadow process
and skips the MT5 health check (shadow tolerates MT5 absence — the runner
itself logs and skips strategies whose bar_source needs MT5 when unavailable).

Usage::

    python -m scripts.run_forever_shadow

Restart count + last-restart-reason is written to the state DB (key prefix
`shadow_supervisor_*`) so the dashboard can surface crash cadence alongside
the bot supervisors.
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
from scripts._supervisor_common import (
    record_restart,
    sleep_interruptibly,
)

logger = logging.getLogger(__name__)

MIN_BACKOFF_S = 30.0
MAX_BACKOFF_S = 300.0
MAX_RESTARTS_PER_HOUR = 10
BRAKE_WINDOW_S = 3600.0


def _run_once(extra_args: list[str], child_handle: dict) -> int:
    cmd = [sys.executable, "-m", "src.broker.shadow_main", *extra_args]
    logger.info(f"Launching: {' '.join(cmd)}")
    proc = subprocess.Popen(cmd)
    child_handle["proc"] = proc
    try:
        return proc.wait()
    except KeyboardInterrupt:
        proc.send_signal(signal.SIGINT)
        try:
            return proc.wait(timeout=30)
        except subprocess.TimeoutExpired:
            proc.kill()
            return -1
    finally:
        child_handle["proc"] = None


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Shadow Supervisor — restarts shadow_main on crash"
    )
    args, unknown = parser.parse_known_args()
    extra = list(unknown)

    from logging.handlers import RotatingFileHandler
    _sup_file_handler = RotatingFileHandler(
        "shadow_supervisor.log", maxBytes=10_000_000, backupCount=10,
        encoding="utf-8",
    )
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s shadow_supervisor: %(message)s",
        handlers=[logging.StreamHandler(sys.stdout), _sup_file_handler],
    )

    config = load_config()
    db_path = config["data"]["db_path"]

    try:
        from src.broker.job_manager import _pid_alive
        _db = Database(db_path)
        _db.create_tables()
        existing_pid_raw = _db.get_state("shadow_supervisor_pid")
        if existing_pid_raw:
            try:
                existing_pid = int(existing_pid_raw)
            except (TypeError, ValueError):
                existing_pid = None
            if (existing_pid and existing_pid != os.getpid()
                    and _pid_alive(existing_pid)):
                logger.error(
                    "Another shadow supervisor is already running (pid=%d). "
                    "Refusing to start a second instance.",
                    existing_pid,
                )
                return 2
    except Exception as exc:
        logger.warning(
            f"Could not check existing shadow supervisor PID: {exc}")

    try:
        _db.set_state("shadow_supervisor_pid", str(os.getpid()))
        _db.set_state(
            "shadow_supervisor_started_at",
            datetime.now(timezone.utc).isoformat(),
        )
    except Exception as exc:
        logger.warning(f"Could not register shadow supervisor PID: {exc}")

    shutdown = {"flag": False}
    child_handle: dict = {"proc": None}

    def _handle_signal(sig, frame):
        logger.info(f"shadow supervisor received signal {sig}; "
                    f"no further restarts.")
        shutdown["flag"] = True
        child = child_handle.get("proc")
        if child is not None and child.poll() is None:
            try:
                if sys.platform == "win32":
                    try:
                        child.send_signal(signal.CTRL_BREAK_EVENT)
                    except (ValueError, OSError):
                        child.terminate()
                else:
                    child.send_signal(signal.SIGTERM)
                logger.info(f"Forwarded {sig} to shadow child pid={child.pid}")
            except Exception as exc:
                logger.warning(f"Could not forward signal to shadow child: {exc}")

    signal.signal(signal.SIGINT, _handle_signal)
    signal.signal(signal.SIGTERM, _handle_signal)
    if sys.platform == "win32":
        try:
            signal.signal(signal.SIGBREAK, _handle_signal)
        except (AttributeError, ValueError):
            pass

    backoff = MIN_BACKOFF_S
    restart_count = 0
    restart_times: deque[float] = deque()

    while not shutdown["flag"]:
        start = time.monotonic()
        code = _run_once(extra, child_handle)
        elapsed = time.monotonic() - start

        if shutdown["flag"]:
            logger.info(
                f"shadow child exited code {code} after supervisor "
                f"shutdown — stopping."
            )
            return code

        if code == 0:
            logger.info("shadow child exited cleanly — supervisor stopping.")
            return 0

        restart_count += 1
        record_restart(db_path, restart_count, f"exit_code={code}",
                       prefix="shadow_supervisor")

        now = time.monotonic()
        restart_times.append(now)
        while restart_times and (now - restart_times[0]) > BRAKE_WINDOW_S:
            restart_times.popleft()
        if len(restart_times) >= MAX_RESTARTS_PER_HOUR:
            logger.error(
                f"shadow crash-loop brake: {len(restart_times)} restarts in "
                "the last hour. Refusing further restarts."
            )
            record_restart(db_path, restart_count,
                           f"crash_loop_brake exit={code}",
                           prefix="shadow_supervisor")
            return 2

        if elapsed > 300:
            backoff = MIN_BACKOFF_S
        else:
            backoff = min(backoff * 2, MAX_BACKOFF_S)

        logger.warning(
            f"shadow child exited code {code} after {elapsed:.0f}s. "
            f"Restarting in {backoff:.0f}s (restart #{restart_count})."
        )
        sleep_interruptibly(backoff, shutdown)

    try:
        _db = Database(db_path)
        _db.set_state("shadow_supervisor_pid", "")
        _db.set_state("shadow_supervisor_started_at", "")
    except Exception as exc:
        logger.warning(f"Could not clear shadow supervisor PID: {exc}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
