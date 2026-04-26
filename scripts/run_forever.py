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
MT5_HEALTH_POLL_S = 30.0


def _check_mt5_health(config: dict) -> bool:
    """Return True if MT5 is healthy or not in use; False if terminal disconnected.

    Called periodically from the supervisor wait loop. When the terminal
    reports disconnected (terminal_info() returns None) the supervisor
    terminates the child so it restarts fresh — MT5 reconnects on the next
    initialize() call inside MT5Adapter.__init__.

    Returns True (healthy / skip) in these cases:
    - provider != "mt5"
    - MetaTrader5 package not importable (non-Windows host, or not installed)
    - Any unexpected exception from the terminal_info() call

    Returns False only when the package is importable AND terminal_info()
    explicitly returns None, which the MT5 API uses to signal disconnection.
    """
    if config.get("broker", {}).get("provider") != "mt5":
        return True
    try:
        import MetaTrader5 as mt5
        if mt5.terminal_info() is None:
            return False
        return True
    except Exception as exc:
        logger.warning(f"MT5 health check failed: {exc}")
        return True  # don't trigger restart on import error


def _run_once(extra_args: list[str], child_handle: dict, config: dict) -> int:
    """Launch the main loop in a subprocess, forward signals, return exit code.

    The subprocess handle is published to ``child_handle["proc"]`` so the
    supervisor's SIGINT/SIGTERM handler can forward the signal to the child.
    Without forwarding, the handler only sets the shutdown flag — the
    supervisor stays blocked in ``proc.wait()`` and the child (live_loop)
    keeps running orphaned. The dashboard then SIGKILLs the supervisor
    after the grace window but the child survives, so the heartbeat keeps
    pulsing and the LIVE badge never clears.

    When provider=mt5, the terminal connection is checked every
    MT5_HEALTH_POLL_S seconds. If the terminal reports disconnected, the
    child is terminated so the supervisor can restart it (MT5Adapter
    re-initializes on __init__).
    """
    cmd = [sys.executable, "-m", "src.broker.main", *extra_args]
    logger.info(f"Launching: {' '.join(cmd)}")
    proc = subprocess.Popen(cmd)
    child_handle["proc"] = proc
    try:
        last_health_check = time.monotonic()
        while True:
            # Poll every second so we remain responsive to the shutdown flag
            # and can run periodic health checks without blocking.
            try:
                code = proc.wait(timeout=1.0)
                return code
            except subprocess.TimeoutExpired:
                pass

            now = time.monotonic()
            if now - last_health_check >= MT5_HEALTH_POLL_S:
                last_health_check = now
                if not _check_mt5_health(config):
                    logger.error(
                        "MT5 terminal disconnected (terminal_info() returned None). "
                        "Terminating child process so supervisor can restart it."
                    )
                    try:
                        proc.terminate()
                        proc.wait(timeout=10)
                    except subprocess.TimeoutExpired:
                        proc.kill()
                    return -2  # distinct exit code so reason is clear in logs
    except KeyboardInterrupt:
        proc.send_signal(signal.SIGINT)
        try:
            return proc.wait(timeout=30)
        except subprocess.TimeoutExpired:
            proc.kill()
            return -1
    finally:
        # Clear the handle so a stale reference can't be re-signalled by
        # a late-firing handler after this child has exited.
        child_handle["proc"] = None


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

    # Publish supervisor PID to state so the dashboard can manage processes
    # the user started manually from a terminal (not just dashboard-spawned
    # ones). job_manager.stop_supervisor reads SUPERVISOR_PID_KEY; without
    # this write, manually-started supervisors are invisible to the Stop
    # button — explaining the "stop bot still says LIVE" report.
    try:
        _db = Database(db_path)
        _db.create_tables()
        _db.set_state("supervisor_pid", str(os.getpid()))
        _db.set_state("supervisor_started_at", datetime.now(timezone.utc).isoformat())
    except Exception as exc:
        logger.warning(f"Could not register supervisor PID: {exc}")

    shutdown = {"flag": False}
    child_handle: dict = {"proc": None}

    def _handle_signal(sig, frame):
        logger.info(f"Supervisor received signal {sig}; no further restarts.")
        shutdown["flag"] = True
        # Forward to child so it begins its graceful shutdown immediately.
        # Without this, proc.wait() in _run_once stays blocked until the
        # child exits on its own — which it never does, since nothing
        # signalled it. Result: supervisor flag set but child still trades.
        child = child_handle.get("proc")
        if child is not None and child.poll() is None:
            try:
                if sys.platform == "win32":
                    # CTRL_BREAK_EVENT only works for processes spawned with
                    # CREATE_NEW_PROCESS_GROUP; SIGTERM on Windows is
                    # equivalent to TerminateProcess which is fine for the
                    # final kill but doesn't let main.py's shutdown handler
                    # run. Try CTRL_BREAK first; fall back to SIGTERM.
                    try:
                        child.send_signal(signal.CTRL_BREAK_EVENT)
                    except (ValueError, OSError):
                        child.terminate()
                else:
                    child.send_signal(signal.SIGTERM)
                logger.info(f"Forwarded {sig} to child pid={child.pid}")
            except Exception as exc:
                logger.warning(f"Could not forward signal to child: {exc}")

    signal.signal(signal.SIGINT, _handle_signal)
    signal.signal(signal.SIGTERM, _handle_signal)
    if sys.platform == "win32":
        # Without this, CTRL_BREAK_EVENT (the signal job_manager sends on
        # Windows) is delivered as the default action — process termination
        # — bypassing our handler entirely. Mapping it to SIGINT routes it
        # through _handle_signal so the child gets a clean shutdown signal.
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
            logger.info(f"Child exited with code {code} after supervisor shutdown signal — stopping.")
            return code

        if code == 0:
            logger.info("Child exited cleanly (code 0) — supervisor stopping.")
            return 0

        restart_count += 1
        reason = f"exit_code={code}"
        if code == -2:
            reason = "mt5_terminal_disconnected"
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

    # Clear our PID record on clean exit so the dashboard immediately stops
    # showing "supervisor RUNNING" once we've decided to stop. Best-effort —
    # dashboard's _pid_alive check would catch it within a render cycle
    # anyway, but explicit cleanup avoids the brief "RUNNING but pid dead"
    # window after Stop.
    try:
        _db = Database(db_path)
        _db.set_state("supervisor_pid", "")
        _db.set_state("supervisor_started_at", "")
    except Exception as exc:
        logger.warning(f"Could not clear supervisor PID: {exc}")

    return 0


def _sleep_interruptibly(seconds: float, shutdown: dict) -> None:
    """Sleep in 1s increments so a Ctrl+C during backoff unblocks quickly."""
    end = time.monotonic() + seconds
    while not shutdown["flag"] and time.monotonic() < end:
        time.sleep(min(1.0, end - time.monotonic()))


if __name__ == "__main__":
    sys.exit(main())
