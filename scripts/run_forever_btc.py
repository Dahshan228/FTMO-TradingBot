from __future__ import annotations

"""Process supervisor for the BTC trend-following bot.

Wraps ``python -m src.broker.btc_main`` in a restart loop with exponential
backoff.  Mirrors ``scripts/run_forever.py`` exactly — same crash-loop brake,
same backoff curve, same signal forwarding — but targets the BTC process and
carries out an MT5 health check specific to the BTC connection.

Usage::

    python -m scripts.run_forever_btc           # demo / paper mode
    python -m scripts.run_forever_btc --live    # live mode (still prompts inside btc_main)

Restart count + last-restart-reason is written to the state DB (key prefix
``btc_supervisor_*``) so the dashboard can surface crash cadence alongside the
equity-bot supervisor state.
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
    check_mt5_health,
    maybe_ping_deadman,
    record_restart,
    sleep_interruptibly,
)

logger = logging.getLogger(__name__)

MIN_BACKOFF_S = 30.0
MAX_BACKOFF_S = 300.0
MAX_RESTARTS_PER_HOUR = 10
BRAKE_WINDOW_S = 3600.0
MT5_HEALTH_POLL_S = 30.0


def _run_once(extra_args: list[str], child_handle: dict, config: dict) -> int:
    """Launch the BTC main loop in a subprocess; return exit code."""
    cmd = [sys.executable, "-m", "src.broker.btc_main", *extra_args]
    logger.info(f"Launching: {' '.join(cmd)}")
    proc = subprocess.Popen(cmd)
    child_handle["proc"] = proc
    try:
        last_health_check = time.monotonic()
        deadman_state: dict = {}
        while True:
            try:
                code = proc.wait(timeout=1.0)
                return code
            except subprocess.TimeoutExpired:
                pass

            maybe_ping_deadman(deadman_state)
            now = time.monotonic()
            if now - last_health_check >= MT5_HEALTH_POLL_S:
                last_health_check = now
                if not check_mt5_health(config):
                    logger.error(
                        "MT5 terminal disconnected (terminal_info() returned None). "
                        "Terminating BTC child process so supervisor can restart it."
                    )
                    try:
                        proc.terminate()
                        proc.wait(timeout=10)
                    except subprocess.TimeoutExpired:
                        proc.kill()
                    return -2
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
        description="BTC Supervisor — restarts the BTC trend bot on crash"
    )
    parser.add_argument("--live", action="store_true", help="Pass --live to btc_main")
    args, unknown = parser.parse_known_args()
    extra = (["--live"] if args.live else []) + unknown

    from logging.handlers import RotatingFileHandler
    _sup_file_handler = RotatingFileHandler(
        "btc_supervisor.log", maxBytes=10_000_000, backupCount=10, encoding="utf-8",
    )
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s btc_supervisor: %(message)s",
        handlers=[logging.StreamHandler(sys.stdout), _sup_file_handler],
    )

    config = load_config()
    db_path = config["data"]["db_path"]

    # Refuse to start if another BTC supervisor is already alive (audit H3).
    try:
        from src.broker.job_manager import _pid_alive
        _db = Database(db_path)
        _db.create_tables()
        existing_pid_raw = _db.get_state("btc_supervisor_pid")
        if existing_pid_raw:
            try:
                existing_pid = int(existing_pid_raw)
            except (TypeError, ValueError):
                existing_pid = None
            if existing_pid and existing_pid != os.getpid() and _pid_alive(existing_pid):
                logger.error(
                    "Another BTC supervisor is already running (pid=%d). "
                    "Refusing to start a second instance.",
                    existing_pid,
                )
                return 2
    except Exception as exc:
        logger.warning(f"Could not check existing BTC supervisor PID: {exc}")

    try:
        _db.set_state("btc_supervisor_pid", str(os.getpid()))
        _db.set_state("btc_supervisor_started_at", datetime.now(timezone.utc).isoformat())
    except Exception as exc:
        logger.warning(f"Could not register BTC supervisor PID: {exc}")

    shutdown = {"flag": False}
    child_handle: dict = {"proc": None}

    def _handle_signal(sig, frame):
        logger.info(f"BTC supervisor received signal {sig}; no further restarts.")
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
                logger.info(f"Forwarded {sig} to BTC child pid={child.pid}")
            except Exception as exc:
                logger.warning(f"Could not forward signal to BTC child: {exc}")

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
        code = _run_once(extra, child_handle, config)
        elapsed = time.monotonic() - start

        if shutdown["flag"]:
            logger.info(
                f"BTC child exited with code {code} after supervisor shutdown signal — stopping."
            )
            return code

        if code == 0:
            logger.info("BTC child exited cleanly (code 0) — BTC supervisor stopping.")
            return 0

        restart_count += 1
        reason = f"exit_code={code}"
        if code == -2:
            reason = "mt5_terminal_disconnected"
        record_restart(db_path, restart_count, reason, prefix="btc_supervisor")

        now = time.monotonic()
        restart_times.append(now)
        while restart_times and (now - restart_times[0]) > BRAKE_WINDOW_S:
            restart_times.popleft()
        if len(restart_times) >= MAX_RESTARTS_PER_HOUR:
            logger.error(
                f"BTC crash-loop brake: {len(restart_times)} restarts in the last hour. "
                "Refusing further restarts. Investigate — something is wrong "
                "beyond a transient failure."
            )
            record_restart(db_path, restart_count, f"crash_loop_brake exit={code}",
                           prefix="btc_supervisor")
            return 2

        # Don't reset backoff on broker-disconnect failures even after a long
        # child uptime -- MT5 maintenance windows drop the connection after
        # several minutes of operation, and a reset would hammer the broker.
        is_broker_disconnect = (code == -2)
        if elapsed > 300 and not is_broker_disconnect:
            backoff = MIN_BACKOFF_S
        else:
            backoff = min(backoff * 2, MAX_BACKOFF_S)

        logger.warning(
            f"BTC child exited with code {code} after {elapsed:.0f}s. "
            f"Restarting in {backoff:.0f}s (restart #{restart_count})."
        )
        sleep_interruptibly(backoff, shutdown)

    try:
        _db = Database(db_path)
        _db.set_state("btc_supervisor_pid", "")
        _db.set_state("btc_supervisor_started_at", "")
    except Exception as exc:
        logger.warning(f"Could not clear BTC supervisor PID: {exc}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
