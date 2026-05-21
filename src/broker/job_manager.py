from __future__ import annotations

"""Dashboard-facing job manager — spawns and tracks detached subprocesses.

Two job categories:

* **Supervisor** — a single long-running ``scripts.run_forever`` process that
  owns the live loop. At most one supervisor instance may run at any time.
  Start/stop is idempotent from the caller's perspective.
* **One-shot** — finite-duration maintenance jobs (retrain, compute baseline,
  refresh calendar). Any number can run concurrently as long as they touch
  different resources; serialization is left to the caller where it matters
  (retrain holds its own lock file).

Lifecycle model
---------------

Streamlit's page-reload cycle discards Python state every 30s, so the job
manager persists everything to SQLite. Process liveness is verified by
``os.kill(pid, 0)`` (portable: no psutil dependency). Completion and exit
code are recovered from a sentinel file written by ``_job_wrapper``.

The manager does **not** run a polling thread; the dashboard calls
``reconcile()`` on each render to transition jobs whose sentinel has
appeared since the last render. This keeps the process model identical
under streamlit's "fresh Python state each reload" behaviour.

PID reuse
---------

When the OS reuses a PID belonging to a long-dead job, ``os.kill(pid, 0)``
on the old row would report "alive". We defend against this by storing the
process creation time (``ps -o lstart`` / Windows equivalent) — but that
requires psutil. Simpler mitigation: reconcile() only marks a job as
"running" → "completed" when the sentinel exists; if the sentinel is
missing AND the pid is alive AND the row is older than the process-startup
clock, we still trust the pid check. In practice supervisor jobs are
unique by PID-slot because there is only ever one.
"""

import json
import logging
import os
import signal
import subprocess
import sys
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from src.data.database import Database

logger = logging.getLogger(__name__)

LOG_DIR = Path("logs/jobs")
SENTINEL_DIR = Path("logs/sentinels")

# Supervisor has a dedicated state key rather than a jobs row — it's a
# singleton and the dashboard needs to read its PID on every render without
# scanning the jobs table.
SUPERVISOR_PID_KEY = "supervisor_pid"
SUPERVISOR_STARTED_AT_KEY = "supervisor_started_at"

# Per-bot supervisor configuration. Each entry maps a "kind" ('equity', 'btc',
# 'forex') to its launcher module and the KV-store keys the supervisor itself
# writes (PID, restart count, last reason). Adding a fourth bot is a one-line
# extension here plus a button in the dashboard.
SUPERVISOR_KINDS: dict[str, dict[str, str]] = {
    "equity": {
        "module": "scripts.run_forever",
        "bot_module": "src.broker.main",
        "pid_key": SUPERVISOR_PID_KEY,
        "started_at_key": SUPERVISOR_STARTED_AT_KEY,
        "restart_count_key": "supervisor_restarts",
        "last_restart_iso_key": "supervisor_last_restart_iso",
        "last_reason_key": "supervisor_last_reason",
        "label": "Equity (LightGBM)",
    },
    "btc": {
        "module": "scripts.run_forever_btc",
        "bot_module": "src.broker.btc_main",
        "pid_key": "btc_supervisor_pid",
        "started_at_key": "btc_supervisor_started_at",
        "restart_count_key": "btc_supervisor_restarts",
        "last_restart_iso_key": "btc_supervisor_last_restart_iso",
        "last_reason_key": "btc_supervisor_last_reason",
        "label": "BTC (trend)",
    },
    "forex": {
        "module": "scripts.run_forever_forex",
        "bot_module": "src.broker.forex_main",
        "pid_key": "forex_supervisor_pid",
        "started_at_key": "forex_supervisor_started_at",
        "restart_count_key": "forex_supervisor_restarts",
        "last_restart_iso_key": "forex_supervisor_last_restart_iso",
        "last_reason_key": "forex_supervisor_last_reason",
        "label": "Forex (multi-pair)",
    },
    "shadow": {
        "module": "scripts.run_forever_shadow",
        "bot_module": "src.broker.shadow_main",
        "pid_key": "shadow_supervisor_pid",
        "started_at_key": "shadow_supervisor_started_at",
        "restart_count_key": "shadow_supervisor_restarts",
        "last_restart_iso_key": "shadow_supervisor_last_restart_iso",
        "last_reason_key": "shadow_supervisor_last_reason",
        "label": "Shadow (validation)",
    },
}


# ---------------------------------------------------------------------------
# Data classes
# ---------------------------------------------------------------------------


@dataclass
class JobRow:
    id: int
    name: str
    pid: int | None
    status: str           # pending | running | completed | failed | killed
    started_at: str | None
    ended_at: str | None
    exit_code: int | None
    log_path: str | None
    sentinel_path: str | None
    args_json: str

    def args(self) -> dict[str, Any]:
        try:
            return json.loads(self.args_json) if self.args_json else {}
        except json.JSONDecodeError:
            return {}


# ---------------------------------------------------------------------------
# Portable process helpers
# ---------------------------------------------------------------------------


def _pid_alive(pid: int | None) -> bool:
    """True if ``pid`` corresponds to a running process.

    On Windows we prefer ``psutil.pid_exists`` because ``os.kill(pid, 0)``
    is unreliable: when a process has terminated but its OS process
    structure isn't fully reaped (open handles still held somewhere),
    ``OpenProcess(SYNCHRONIZE, pid)`` still returns a handle and the
    signal-0 probe "succeeds" — making the dead pid look alive. We hit
    this in production after Stop All: kills succeeded but the post-kill
    verification reported "STILL RUNNING" because of this race.
    ``psutil.pid_exists`` calls ``GetExitCodeProcess`` and returns False
    when the process has exited even if the handle is still open, which
    is what we want.

    On POSIX we use ``os.kill(pid, 0)`` — same primitive psutil uses.

    Fallback to ``os.kill`` if psutil is unavailable. Even there we catch
    ``SystemError`` (a CPython C-API quirk where Windows
    ``ERROR_INVALID_PARAMETER`` propagates as SystemError instead of a
    clean OSError) so the verification path doesn't crash.
    """
    if not pid or pid <= 0:
        return False
    try:
        import psutil
        return bool(psutil.pid_exists(int(pid)))
    except ImportError:
        pass
    except Exception:
        # Defensive: any unexpected psutil error → fall through to os.kill.
        pass
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    except (OSError, SystemError):
        return False
    return True


def _spawn_detached(cmd: list[str]) -> subprocess.Popen:
    """Spawn a subprocess that survives the parent exiting.

    Windows: ``CREATE_NEW_PROCESS_GROUP`` is required so we can send
    ``CTRL_BREAK_EVENT`` to stop it cleanly later; ``DETACHED_PROCESS``
    prevents a console window appearing behind the dashboard. POSIX:
    ``start_new_session=True`` moves the child into its own session so
    closing the dashboard shell doesn't HUP it.
    """
    kwargs: dict[str, Any] = {
        "stdout": subprocess.DEVNULL,
        "stderr": subprocess.DEVNULL,
        "stdin": subprocess.DEVNULL,
        "close_fds": True,
    }
    if sys.platform == "win32":
        kwargs["creationflags"] = (
            subprocess.CREATE_NEW_PROCESS_GROUP
            | getattr(subprocess, "DETACHED_PROCESS", 0)
        )
    else:
        kwargs["start_new_session"] = True
    return subprocess.Popen(cmd, **kwargs)


def _terminate(pid: int, grace_s: float = 10.0) -> bool:
    """Best-effort graceful stop. Returns True if the process exited.

    Windows: CTRL_BREAK_EVENT triggers our run_forever SIGINT handler.
    POSIX: SIGTERM. A kill-hard fallback fires if the process hasn't
    exited within ``grace_s``.
    """
    if not _pid_alive(pid):
        return True
    try:
        if sys.platform == "win32":
            os.kill(pid, signal.CTRL_BREAK_EVENT)
        else:
            os.kill(pid, signal.SIGTERM)
    except (ProcessLookupError, PermissionError, OSError) as exc:
        logger.warning(f"Could not send stop signal to {pid}: {exc}")
        return not _pid_alive(pid)

    deadline = time.monotonic() + grace_s
    while time.monotonic() < deadline:
        if not _pid_alive(pid):
            return True
        time.sleep(0.25)

    try:
        if sys.platform == "win32":
            os.kill(pid, signal.SIGTERM)  # CTRL+C-like
        else:
            os.kill(pid, signal.SIGKILL)
    except OSError:
        pass
    time.sleep(0.5)
    return not _pid_alive(pid)


# Module names that count as "console" parents — when a manually-launched
# bot has one of these as an ancestor, we close it on stop so the user's
# terminal window goes away with the bot.
_CONSOLE_PROCESS_NAMES = {
    "cmd.exe", "powershell.exe", "pwsh.exe",
    "wt.exe", "windowsterminal.exe", "conhost.exe",
}


def _kill_tree(pid: int, grace_s: float = 5.0) -> None:
    """Terminate a process AND every descendant. No-op if pid is dead.

    Used after `_terminate` to guarantee orphan children (e.g. the bot
    spawned by an exited supervisor) don't keep running. A graceful
    SIGTERM/CTRL_BREAK is tried first, then SIGKILL after grace_s.
    """
    try:
        import psutil
    except ImportError:
        # Best-effort fallback: just terminate the head pid.
        _terminate(pid, grace_s=grace_s)
        return
    try:
        parent = psutil.Process(pid)
    except psutil.NoSuchProcess:
        return
    descendants = []
    try:
        descendants = parent.children(recursive=True)
    except psutil.NoSuchProcess:
        pass
    procs = descendants + [parent]
    for p in procs:
        try:
            p.terminate()
        except psutil.NoSuchProcess:
            continue
        except (psutil.AccessDenied, OSError) as exc:
            logger.warning(f"_kill_tree: could not terminate {p.pid}: {exc}")
    gone, alive = psutil.wait_procs(procs, timeout=grace_s)
    for p in alive:
        try:
            p.kill()
        except psutil.NoSuchProcess:
            continue
        except (psutil.AccessDenied, OSError) as exc:
            logger.warning(f"_kill_tree: could not kill {p.pid}: {exc}")


def _close_console_ancestor(pid: int) -> None:
    """Walk UP from pid; if a console wrapper (cmd.exe / powershell / wt.exe)
    is an ancestor, terminate it so the user's terminal window closes.

    Stops at the first console ancestor — won't touch grandparent shells.
    No-op when the bot was launched detached (no console in the chain),
    which is what dashboard's `_spawn_detached` produces.

    SAFETY: skip closing a console that is ALSO an ancestor of the calling
    process. This prevents the case where streamlit was launched from a
    cmd.exe and a separately-launched bot happens to be a child of the
    SAME cmd.exe (e.g. operator opened both in one terminal). Walking
    ancestors blindly would terminate cmd.exe and take the dashboard
    down with it. The "shared console" check uses ancestor-of-self as
    the allow-list.
    """
    try:
        import psutil
    except ImportError:
        return
    try:
        proc = psutil.Process(pid)
    except psutil.NoSuchProcess:
        return
    # Compute the calling process's ancestor PIDs once. If a candidate
    # console is in this set, it's a shared host — don't touch it.
    self_ancestor_pids: set[int] = set()
    try:
        self_proc = psutil.Process(os.getpid())
        for ap in self_proc.parents():
            try:
                self_ancestor_pids.add(ap.pid)
            except (psutil.NoSuchProcess, psutil.AccessDenied):
                continue
    except (psutil.NoSuchProcess, psutil.AccessDenied):
        pass
    try:
        ancestors = proc.parents()
    except psutil.NoSuchProcess:
        return
    for a in ancestors:
        try:
            name = (a.name() or "").lower()
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            continue
        if name in _CONSOLE_PROCESS_NAMES:
            if a.pid in self_ancestor_pids:
                logger.info(
                    "_close_console_ancestor: skipping %s (pid=%d) — "
                    "shared with the calling process; closing it would "
                    "kill the dashboard",
                    name, a.pid,
                )
                return
            try:
                a.terminate()
            except psutil.NoSuchProcess:
                return
            except (psutil.AccessDenied, OSError) as exc:
                logger.warning(
                    f"_close_console_ancestor: could not terminate {a.pid} ({name}): {exc}"
                )
                return
            try:
                a.wait(timeout=3.0)
            except psutil.TimeoutExpired:
                try:
                    a.kill()
                except (psutil.NoSuchProcess, psutil.AccessDenied):
                    pass
            return  # only close the nearest console ancestor


def _find_bot_processes(bot_module: str) -> list[int]:
    """Scan running processes for ``python -m <bot_module>`` invocations.

    Used to clean up orphan bots — i.e., a bot whose supervisor died
    earlier but whose own python process is still trading. Without this,
    Stop All can't reach those processes because the state DB only
    knows about the (now-dead) supervisor PID.
    """
    try:
        import psutil
    except ImportError:
        return []
    pids: list[int] = []
    self_pid = os.getpid()
    for proc in psutil.process_iter(["pid", "name", "cmdline"]):
        try:
            if proc.info["pid"] == self_pid:
                continue
            name = (proc.info["name"] or "").lower()
            if "python" not in name:
                continue
            cmdline = proc.info.get("cmdline") or []
            # Match `-m bot_module` exactly to avoid catching unrelated
            # processes that happen to mention the module name in args.
            for i, arg in enumerate(cmdline):
                if arg == "-m" and i + 1 < len(cmdline) and cmdline[i + 1] == bot_module:
                    pids.append(proc.info["pid"])
                    break
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            continue
    return pids


def _utcnow_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


# ---------------------------------------------------------------------------
# JobManager
# ---------------------------------------------------------------------------


@dataclass
class JobManager:
    """Spawns and tracks subprocess jobs from the dashboard.

    All mutable state lives in SQLite so the dashboard's Streamlit-reload
    loop can resume after a refresh without losing track of running jobs.
    """

    db: Database
    log_dir: Path = LOG_DIR
    sentinel_dir: Path = SENTINEL_DIR

    def __post_init__(self) -> None:
        import threading
        self.log_dir.mkdir(parents=True, exist_ok=True)
        self.sentinel_dir.mkdir(parents=True, exist_ok=True)
        self.db.conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS jobs (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                name TEXT NOT NULL,
                pid INTEGER,
                status TEXT NOT NULL DEFAULT 'pending',
                started_at TEXT,
                ended_at TEXT,
                exit_code INTEGER,
                log_path TEXT,
                sentinel_path TEXT,
                args_json TEXT NOT NULL DEFAULT '{}'
            );
            CREATE INDEX IF NOT EXISTS idx_jobs_status ON jobs(status);
            CREATE INDEX IF NOT EXISTS idx_jobs_name_status ON jobs(name, status);
            """
        )
        self.db.conn.commit()
        # Serialize concurrent supervisor lifecycle ops. Streamlit re-renders
        # and dashboard double-clicks could otherwise pass the running-check
        # before the PID is recorded and spawn duplicate supervisors. The
        # lock covers start/stop/restart so the check-then-spawn (or
        # check-then-kill) sequence is atomic per process.
        self._supervisor_lock = threading.Lock()

    # -- supervisor ------------------------------------------------------

    @staticmethod
    def _kind_cfg(kind: str) -> dict[str, str]:
        if kind not in SUPERVISOR_KINDS:
            raise ValueError(
                f"Unknown supervisor kind {kind!r}; expected one of "
                f"{sorted(SUPERVISOR_KINDS)}"
            )
        return SUPERVISOR_KINDS[kind]

    def supervisor_status(self, kind: str = "equity") -> dict[str, Any]:
        """Dashboard-friendly supervisor status dict for one of the bots.

        Keys: ``kind`` (str), ``label`` (str), ``running`` (bool),
        ``pid`` (int|None), ``started_at`` (iso|None), ``restart_count`` (int),
        ``last_restart_iso`` (str|None), ``last_reason`` (str|None).
        """
        cfg = self._kind_cfg(kind)
        pid_raw = self.db.get_state(cfg["pid_key"])
        started_raw = self.db.get_state(cfg["started_at_key"])
        pid = int(pid_raw) if pid_raw and pid_raw.isdigit() else None
        running = _pid_alive(pid)
        if not running and pid:
            # Stale record — clean up so next read is honest.
            self.db.set_state(cfg["pid_key"], "")
            self.db.set_state(cfg["started_at_key"], "")
            pid = None

        restarts_raw = self.db.get_state(cfg["restart_count_key"]) or "0"
        try:
            restarts = int(restarts_raw)
        except ValueError:
            restarts = 0
        return {
            "kind": kind,
            "label": cfg["label"],
            "running": running,
            "pid": pid,
            "started_at": started_raw or None,
            "restart_count": restarts,
            "last_restart_iso": self.db.get_state(cfg["last_restart_iso_key"]),
            "last_reason": self.db.get_state(cfg["last_reason_key"]),
        }

    def start_supervisor(
        self, live: bool = False, kind: str = "equity"
    ) -> dict[str, Any]:
        """Idempotent: spawns the supervisor of the given kind if not running.

        Returns the ``supervisor_status(kind)`` dict after the operation.
        When already running the spawn is skipped — the dashboard surfaces
        "already running" without raising. Held under ``_supervisor_lock`` so
        a Streamlit double-click cannot pass the running-check before the
        PID is recorded and spawn a duplicate supervisor.
        """
        cfg = self._kind_cfg(kind)
        with self._supervisor_lock:
            status = self.supervisor_status(kind=kind)
            if status["running"]:
                return status

            cmd = [sys.executable, "-m", cfg["module"]]
            if live:
                cmd.append("--live")
            try:
                proc = _spawn_detached(cmd)
            except Exception as exc:
                logger.exception(f"Failed to spawn {kind} supervisor")
                raise RuntimeError(f"{kind} supervisor spawn failed: {exc}") from exc

            self.db.set_state(cfg["pid_key"], str(proc.pid))
            self.db.set_state(cfg["started_at_key"], _utcnow_iso())
            logger.info(f"{cfg['label']} supervisor started pid={proc.pid}")
            return self.supervisor_status(kind=kind)

    def stop_supervisor(
        self, grace_s: float = 15.0, kind: str = "equity"
    ) -> dict[str, Any]:
        """Stop the supervisor AND its descendants AND any orphan bot.

        Three cleanup passes:
          1. Graceful CTRL_BREAK to the recorded supervisor PID, then
             tree-kill any descendants so the child bot can't outlive it.
          2. Scan for any bot process matching this kind's bot module —
             catches the case where the supervisor died earlier and left
             the bot orphaned (state DB no longer has that bot's PID).
          3. For each killed bot, walk UP to find the nearest cmd.exe /
             powershell / wt.exe ancestor and terminate it so the user's
             terminal window closes. No-op for dashboard-spawned bots
             (DETACHED_PROCESS — no console in the chain).
        """
        cfg = self._kind_cfg(kind)
        status = self.supervisor_status(kind=kind)
        bot_module = cfg.get("bot_module")

        # 1. Graceful + tree-kill the recorded supervisor.
        if status["running"] and status["pid"] is not None:
            sup_pid = int(status["pid"])
            ok = _terminate(sup_pid, grace_s=grace_s)
            if not ok:
                logger.warning(
                    f"{cfg['label']} supervisor pid={sup_pid} did not exit "
                    f"within {grace_s}s"
                )
            # Even if _terminate succeeded, tree-kill any straggler
            # descendants (bot subprocess) that didn't honor the signal.
            _kill_tree(sup_pid, grace_s=3.0)

        # 2. Catch orphans: scan for the bot module directly. Necessary
        # when the supervisor exited unexpectedly (e.g. crashed during
        # startup) but its child bot kept running. Also covers manual
        # launches that bypassed the dashboard's start_supervisor.
        orphan_pids: list[int] = []
        if bot_module:
            try:
                orphan_pids = _find_bot_processes(bot_module)
            except Exception as exc:
                logger.warning(
                    f"{cfg['label']} stop: orphan scan failed: {exc}"
                )
        for pid in orphan_pids:
            logger.info(
                f"{cfg['label']} stop: cleaning up orphan bot pid={pid}"
            )
            # Close the user's terminal first so they see the cleanup
            # rather than a blank window after the bot has died.
            _close_console_ancestor(pid)
            _kill_tree(pid, grace_s=3.0)

        # Verify the kill actually took. If the supervisor PID is somehow
        # still alive (AccessDenied, signal swallowed) we MUST NOT clear
        # the state record — wiping the PID makes the dashboard show
        # STOPPED, the operator can click Start again, a second supervisor
        # spawns, and now there are two parallel supervisors potentially
        # double-trading. Surface the failure instead.
        recorded_pid = status.get("pid") if status else None
        if recorded_pid and _pid_alive(int(recorded_pid)):
            logger.error(
                f"{cfg['label']} stop FAILED: pid={recorded_pid} still alive "
                "after _terminate + _kill_tree. Leaving state record intact "
                "so dashboard reports the actual condition (not a phantom "
                "STOPPED). Investigate manually."
            )
            return self.supervisor_status(kind=kind)
        # Clear the state record only when the kill actually took.
        self.db.set_state(cfg["pid_key"], "")
        self.db.set_state(cfg["started_at_key"], "")
        return self.supervisor_status(kind=kind)

    def restart_supervisor(
        self, grace_s: float = 15.0, live: bool = False, kind: str = "equity"
    ) -> dict[str, Any]:
        self.stop_supervisor(grace_s=grace_s, kind=kind)
        # Small gap so the child's cleanup writes land before we spawn a new one.
        time.sleep(0.5)
        return self.start_supervisor(live=live, kind=kind)

    # -- multi-bot helpers ------------------------------------------------

    def all_supervisor_status(self) -> dict[str, dict[str, Any]]:
        """Return ``{kind: status_dict}`` for every configured supervisor.

        Used by the dashboard's All-Bots panel to render one row per bot.
        """
        return {kind: self.supervisor_status(kind=kind) for kind in SUPERVISOR_KINDS}

    def adopt_running_supervisors(self) -> dict[str, int | None]:
        """Re-bind the state DB to running processes the dashboard didn't spawn.

        Two scenarios this handles:
          1. User launched ``python -m scripts.run_forever`` in a terminal —
             the supervisor itself is running; adopt that PID.
          2. The supervisor died but the bot it spawned (``src.broker.main``)
             is still trading — adopt the bot's PID into the same slot so
             the dashboard shows RUNNING. The bot has no auto-restart now,
             but it IS running, and ORPHAN would mislead the operator into
             thinking the bot was crashed.

        Without this, ``supervisor_status`` reports STOPPED while heartbeats
        are fresh and the dashboard renders ORPHAN even though everything
        is operationally fine.

        Logic per kind:
          - If recorded PID is alive, no-op.
          - Else look for the supervisor module; adopt iff exactly one match.
          - Else look for the bot module; adopt iff exactly one match.
          - Multiple matches are ambiguous and skipped (operator must
            reconcile manually).

        Returns ``{kind: adopted_pid|None}``.
        """
        adopted: dict[str, int | None] = {}
        for kind, cfg in SUPERVISOR_KINDS.items():
            adopted[kind] = None
            existing_raw = self.db.get_state(cfg["pid_key"])
            existing_pid = (
                int(existing_raw)
                if existing_raw and existing_raw.strip().isdigit()
                else None
            )
            if existing_pid and _pid_alive(existing_pid):
                continue  # current record is fine

            # Try supervisor first, then fall back to the bot it would spawn.
            for module, source_label in (
                (cfg["module"], "supervisor"),
                (cfg["bot_module"], "bot"),
            ):
                try:
                    pids = _find_bot_processes(module)
                except Exception as exc:
                    logger.warning(
                        "adopt_running_supervisors: scan for %s failed: %s",
                        module, exc,
                    )
                    continue
                if len(pids) > 1:
                    logger.warning(
                        "adopt_running_supervisors: %d %s processes found, "
                        "skipping adoption (operator must reconcile manually)",
                        len(pids), module,
                    )
                    break  # ambiguous; do not fall back to bot for this kind
                if len(pids) == 1:
                    pid = pids[0]
                    self.db.set_state(cfg["pid_key"], str(pid))
                    self.db.set_state(cfg["started_at_key"], _utcnow_iso())
                    logger.info(
                        "%s adopted from %s: pid=%d (was unrecorded)",
                        cfg["label"], source_label, pid,
                    )
                    adopted[kind] = pid
                    break
        return adopted

    def start_all_supervisors(self, live: bool = False) -> dict[str, dict[str, Any]]:
        """Start every supervisor that isn't already running. Best-effort.

        Continues even if one fails; the failed kind's status will report
        ``running=False`` so the dashboard can flag it. Returns the post-op
        status dict for every kind.
        """
        results: dict[str, dict[str, Any]] = {}
        for kind in SUPERVISOR_KINDS:
            try:
                results[kind] = self.start_supervisor(live=live, kind=kind)
            except Exception as exc:
                logger.exception(f"start_all_supervisors: {kind} failed: {exc}")
                results[kind] = self.supervisor_status(kind=kind)
        return results

    def stop_all_supervisors(self, grace_s: float = 15.0) -> dict[str, dict[str, Any]]:
        """Stop every running supervisor. Best-effort, continues on failure."""
        results: dict[str, dict[str, Any]] = {}
        for kind in SUPERVISOR_KINDS:
            try:
                results[kind] = self.stop_supervisor(grace_s=grace_s, kind=kind)
            except Exception as exc:
                logger.exception(f"stop_all_supervisors: {kind} failed: {exc}")
                results[kind] = self.supervisor_status(kind=kind)
        return results

    # -- one-shot jobs ----------------------------------------------------

    def submit_job(self, name: str, cmd: list[str], args: dict | None = None) -> JobRow:
        """Spawn a one-shot job; returns the freshly inserted ``JobRow``.

        ``name`` is a human-readable tag used for display and dedup (the
        dashboard disables the button while a job of the same name is
        running). ``cmd`` is the command to execute; it is wrapped by
        ``_job_wrapper`` so we capture its exit code even after the
        dashboard's Python state is discarded.
        """
        row = self._insert_pending(name, args or {})
        log_path = self.log_dir / f"{name}_{row.id}.log"
        sentinel_path = self.sentinel_dir / f"{name}_{row.id}.exit"

        wrapper_cmd = [
            sys.executable, "-m", "src.broker._job_wrapper",
            str(log_path), str(sentinel_path), *cmd,
        ]

        try:
            proc = _spawn_detached(wrapper_cmd)
        except Exception as exc:
            logger.exception(f"Failed to spawn job {name}")
            self._update_row(
                row.id, status="failed", ended_at=_utcnow_iso(),
                exit_code=-1,
            )
            raise RuntimeError(f"job spawn failed: {exc}") from exc

        self._update_row(
            row.id,
            status="running",
            pid=proc.pid,
            started_at=_utcnow_iso(),
            log_path=str(log_path),
            sentinel_path=str(sentinel_path),
        )
        logger.info(f"Job {name} #{row.id} started pid={proc.pid}")
        return self.get_job(row.id)

    def is_running(self, name: str) -> bool:
        """True if a job with ``name`` is currently in 'running' state.

        Used by the dashboard to disable a "Retrain Now" button while a
        prior run is still in flight. Relies on ``reconcile()`` to have
        transitioned finished jobs out of 'running' state on the last
        render."""
        cur = self.db.conn.execute(
            "SELECT COUNT(*) FROM jobs WHERE name = ? AND status = 'running'",
            (name,),
        )
        return cur.fetchone()[0] > 0

    def cancel_job(self, job_id: int, grace_s: float = 5.0) -> JobRow:
        row = self.get_job(job_id)
        if row is None or row.status != "running" or row.pid is None:
            return row  # type: ignore[return-value]
        _terminate(row.pid, grace_s=grace_s)
        self._update_row(
            job_id,
            status="killed",
            ended_at=_utcnow_iso(),
            exit_code=-signal.SIGTERM,
        )
        return self.get_job(job_id)

    # -- queries ----------------------------------------------------------

    def get_job(self, job_id: int) -> JobRow | None:
        cur = self.db.conn.execute(
            "SELECT id, name, pid, status, started_at, ended_at, exit_code, "
            "log_path, sentinel_path, args_json "
            "FROM jobs WHERE id = ?",
            (job_id,),
        )
        row = cur.fetchone()
        if row is None:
            return None
        return JobRow(*row)

    def list_recent(self, limit: int = 20) -> list[JobRow]:
        cur = self.db.conn.execute(
            "SELECT id, name, pid, status, started_at, ended_at, exit_code, "
            "log_path, sentinel_path, args_json "
            "FROM jobs ORDER BY id DESC LIMIT ?",
            (int(limit),),
        )
        return [JobRow(*r) for r in cur.fetchall()]

    def tail_log(self, job_id: int, n_lines: int = 80) -> str:
        row = self.get_job(job_id)
        if row is None or not row.log_path:
            return ""
        p = Path(row.log_path)
        if not p.exists():
            return ""
        try:
            with p.open("r", errors="replace") as f:
                lines = f.readlines()
        except OSError:
            return ""
        return "".join(lines[-n_lines:])

    # -- reconciliation ---------------------------------------------------

    def reconcile(self) -> list[int]:
        """Promote finished running-jobs to 'completed'/'failed'.

        Checks each 'running' row: if its sentinel file exists, reads the
        exit code and transitions. If the sentinel is absent but the PID
        is no longer alive for >5s (handled by ``_stale_no_sentinel``), we
        mark as 'failed' with exit_code=None — the wrapper crashed before
        writing the sentinel, which is itself a failure.

        Returns the list of job ids that changed state.
        """
        cur = self.db.conn.execute(
            "SELECT id, pid, sentinel_path, started_at "
            "FROM jobs WHERE status = 'running'"
        )
        updated: list[int] = []
        for job_id, pid, sentinel_path, started_at in cur.fetchall():
            rc, reason = self._check_job_done(pid, sentinel_path, started_at)
            if rc is None and reason is None:
                continue  # still running
            if reason == "sentinel":
                self._update_row(
                    job_id,
                    status=("completed" if rc == 0 else "failed"),
                    ended_at=_utcnow_iso(),
                    exit_code=rc,
                )
            else:  # reason == "lost"
                self._update_row(
                    job_id,
                    status="failed",
                    ended_at=_utcnow_iso(),
                    exit_code=rc,  # None
                )
            updated.append(job_id)
        return updated

    # -- internals --------------------------------------------------------

    def _insert_pending(self, name: str, args: dict) -> JobRow:
        with self.db.write_lock:
            cur = self.db.conn.execute(
                "INSERT INTO jobs (name, status, args_json) VALUES (?, 'pending', ?)",
                (name, json.dumps(args)),
            )
            self.db.conn.commit()
        return self.get_job(int(cur.lastrowid))  # type: ignore[return-value]

    def _update_row(self, job_id: int, **fields) -> None:
        if not fields:
            return
        cols = ", ".join(f"{k} = ?" for k in fields.keys())
        vals = list(fields.values()) + [job_id]
        with self.db.write_lock:
            self.db.conn.execute(f"UPDATE jobs SET {cols} WHERE id = ?", vals)
            self.db.conn.commit()

    @staticmethod
    def _check_job_done(
        pid: int | None, sentinel_path: str | None, started_at: str | None,
    ) -> tuple[int | None, str | None]:
        """Return (exit_code, reason) where reason is:
        - "sentinel" — file existed, exit_code is the parsed content
        - "lost" — pid dead but no sentinel; exit_code is None
        - None — still running; exit_code is None

        A brief grace window (2s) avoids a race where the pid exited but
        the sentinel hasn't been flushed yet (we don't own fsync)."""
        if sentinel_path:
            p = Path(sentinel_path)
            if p.exists():
                try:
                    rc = int(p.read_text().strip())
                except (OSError, ValueError):
                    rc = 255
                return rc, "sentinel"
        if pid and _pid_alive(pid):
            return None, None
        # pid dead, no sentinel — allow a short grace window before giving up
        if started_at:
            try:
                started = datetime.fromisoformat(started_at)
            except ValueError:
                return None, "lost"
            # Legacy rows may have written naive ISO timestamps. Subtracting
            # naive from tz-aware now() raises TypeError and crashes the
            # whole reconcile loop. Normalize to tz-aware UTC defensively.
            if started.tzinfo is None:
                started = started.replace(tzinfo=timezone.utc)
            age = (datetime.now(timezone.utc) - started).total_seconds()
            if age < 2.0:
                return None, None
        return None, "lost"
