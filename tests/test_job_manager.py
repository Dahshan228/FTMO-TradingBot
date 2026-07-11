from __future__ import annotations

"""Tests for src/broker/job_manager.py and src/broker/_job_wrapper.py.

Coverage:
- _pid_alive() pure-function edge cases
- JobManager supervisor lifecycle (idempotency, stale-PID cleanup)
- One-shot job submission, queries, and is_running()
- Reconciliation: sentinel-based completion, lost-PID failure, grace window
- cancel_job() and tail_log()
- _job_wrapper integration: real subprocess writes sentinel + log
"""

import os
import signal
import subprocess
import sys
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from src.broker.job_manager import (
    JobManager,
    JobRow,
    SUPERVISOR_PID_KEY,
    SUPERVISOR_STARTED_AT_KEY,
    _pid_alive,
    _spawn_detached,
    _terminate,
)
from src.broker._job_wrapper import _write_sentinel
from src.data.database import Database


# ---------------------------------------------------------------------------
# Shared fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def db(tmp_path):
    """Isolated in-memory-style SQLite DB backed by a temp file."""
    db_file = tmp_path / "test_jobs.db"
    d = Database(str(db_file))
    d.create_tables()
    yield d
    d.close()


@pytest.fixture
def jm(db, tmp_path):
    """JobManager wired to isolated dirs so it never touches logs/."""
    log_dir = tmp_path / "logs" / "jobs"
    sentinel_dir = tmp_path / "logs" / "sentinels"
    return JobManager(db=db, log_dir=log_dir, sentinel_dir=sentinel_dir)


# ---------------------------------------------------------------------------
# 1. _pid_alive — pure function tests
# ---------------------------------------------------------------------------


class TestPidAlive:
    def test_returns_false_for_zero(self):
        assert _pid_alive(0) is False

    def test_returns_false_for_negative(self):
        assert _pid_alive(-1) is False

    def test_returns_false_for_none(self):
        assert _pid_alive(None) is False

    def test_returns_true_for_current_process(self):
        assert _pid_alive(os.getpid()) is True

    def test_returns_false_for_implausibly_high_pid(self):
        # PID 999999999 should not exist on any real OS
        assert _pid_alive(999999999) is False

    def test_returns_false_when_os_kill_raises_oserror(self):
        # Force os.kill fallback by disabling psutil
        with patch.dict("sys.modules", {"psutil": None}):
            with patch("src.broker.job_manager.os.kill", side_effect=OSError("generic")):
                assert _pid_alive(os.getpid()) is False

    def test_returns_true_when_os_kill_raises_permission_error(self):
        # PermissionError means the process exists but we can't signal it.
        # This case only fires on the os.kill fallback path; force it.
        with patch.dict("sys.modules", {"psutil": None}):
            with patch("src.broker.job_manager.os.kill", side_effect=PermissionError):
                assert _pid_alive(12345) is True

    def test_returns_false_when_process_lookup_error(self):
        with patch.dict("sys.modules", {"psutil": None}):
            with patch("src.broker.job_manager.os.kill", side_effect=ProcessLookupError):
                assert _pid_alive(12345) is False

    def test_returns_false_when_os_kill_raises_systemerror(self):
        """On Windows, os.kill(dead_pid, 0) can raise SystemError instead of
        OSError due to a CPython C-API quirk (WinError 87 propagated as a
        SystemError 'returned a result with an exception set'). Without
        catching this, supervisor_status crashes mid-stop and leaves the
        state DB with stale supervisor PIDs — Stop All then appears buggy.
        """
        # Force the os.kill fallback path (skip psutil) to test the
        # SystemError catch.
        with patch.dict("sys.modules", {"psutil": None}):
            with patch("src.broker.job_manager.os.kill",
                       side_effect=SystemError("returned a result with an exception set")):
                assert _pid_alive(12345) is False

    def test_uses_psutil_pid_exists_when_available(self):
        """On Windows, os.kill(pid, 0) is unreliable — a terminated process
        with handles still open looks alive via OpenProcess+SYNCHRONIZE.
        psutil.pid_exists uses GetExitCodeProcess to detect this state
        correctly. Verify _pid_alive prefers psutil over os.kill.
        """
        fake_psutil = MagicMock()
        fake_psutil.pid_exists.return_value = False
        with patch.dict("sys.modules", {"psutil": fake_psutil}):
            # Even if os.kill would say alive, psutil's False wins
            with patch("src.broker.job_manager.os.kill",
                       return_value=None):
                assert _pid_alive(12345) is False
        fake_psutil.pid_exists.assert_called_once_with(12345)

    def test_falls_back_to_os_kill_if_psutil_pid_exists_raises(self):
        """If psutil errors unexpectedly, fall through to os.kill rather
        than crashing. Defensive — psutil is a 3rd-party dep and we don't
        want one bad psutil call to take out the supervisor cleanup path.
        """
        fake_psutil = MagicMock()
        fake_psutil.pid_exists.side_effect = RuntimeError("psutil broken")
        with patch.dict("sys.modules", {"psutil": fake_psutil}):
            with patch("src.broker.job_manager.os.kill",
                       side_effect=ProcessLookupError):
                # ProcessLookupError → not alive
                assert _pid_alive(12345) is False


# ---------------------------------------------------------------------------
# 2. JobManager supervisor lifecycle
# ---------------------------------------------------------------------------


class TestSupervisorStatus:
    def test_fresh_db_returns_not_running(self, jm):
        status = jm.supervisor_status()
        assert status["running"] is False
        assert status["pid"] is None
        assert status["restart_count"] == 0

    def test_reads_restart_fields_from_state(self, jm):
        jm.db.set_state("supervisor_restarts", "3")
        jm.db.set_state("supervisor_last_restart_iso", "2026-04-23T10:00:00+00:00")
        jm.db.set_state("supervisor_last_reason", "oom")
        status = jm.supervisor_status()
        assert status["restart_count"] == 3
        assert status["last_restart_iso"] == "2026-04-23T10:00:00+00:00"
        assert status["last_reason"] == "oom"

    def test_invalid_restart_count_defaults_to_zero(self, jm):
        jm.db.set_state("supervisor_restarts", "notanumber")
        status = jm.supervisor_status()
        assert status["restart_count"] == 0

    def test_stale_pid_cleared_from_state(self, jm):
        # Store a PID that _pid_alive reports dead
        jm.db.set_state(SUPERVISOR_PID_KEY, "999999999")
        jm.db.set_state(SUPERVISOR_STARTED_AT_KEY, "2026-04-23T09:00:00+00:00")

        with patch("src.broker.job_manager._pid_alive", return_value=False):
            status = jm.supervisor_status()

        assert status["running"] is False
        assert status["pid"] is None
        # State must be cleared
        assert jm.db.get_state(SUPERVISOR_PID_KEY) == ""
        assert jm.db.get_state(SUPERVISOR_STARTED_AT_KEY) == ""

    def test_live_pid_reported_as_running(self, jm):
        jm.db.set_state(SUPERVISOR_PID_KEY, str(os.getpid()))
        status = jm.supervisor_status()
        assert status["running"] is True
        assert status["pid"] == os.getpid()


class TestStartSupervisor:
    def test_spawns_and_writes_pid(self, jm):
        fake_proc = MagicMock()
        fake_proc.pid = 42000

        # _pid_alive is called twice:
        #   1st: supervisor_status() at start — no pid stored → pid=None → False
        #   2nd: supervisor_status() at end — pid=42000 stored → should be True
        def pid_alive_side_effect(pid):
            return pid == 42000

        with patch("src.broker.job_manager._spawn_detached", return_value=fake_proc) as mock_spawn, \
             patch("src.broker.job_manager._pid_alive", side_effect=pid_alive_side_effect):
            result = jm.start_supervisor()

        mock_spawn.assert_called_once()
        assert result["running"] is True
        assert jm.db.get_state(SUPERVISOR_PID_KEY) == "42000"

    def test_idempotent_when_already_running(self, jm):
        jm.db.set_state(SUPERVISOR_PID_KEY, str(os.getpid()))

        with patch("src.broker.job_manager._spawn_detached") as mock_spawn, \
             patch("src.broker.job_manager._pid_alive", return_value=True):
            result = jm.start_supervisor()

        mock_spawn.assert_not_called()
        assert result["running"] is True

    def test_live_flag_appended_to_cmd(self, jm):
        fake_proc = MagicMock()
        fake_proc.pid = 43000

        with patch("src.broker.job_manager._spawn_detached", return_value=fake_proc) as mock_spawn, \
             patch("src.broker.job_manager._pid_alive", return_value=False):
            jm.start_supervisor(live=True)

        cmd_used = mock_spawn.call_args[0][0]
        assert "--live" in cmd_used

    def test_no_live_flag_in_paper_mode(self, jm):
        fake_proc = MagicMock()
        fake_proc.pid = 44000

        with patch("src.broker.job_manager._spawn_detached", return_value=fake_proc) as mock_spawn, \
             patch("src.broker.job_manager._pid_alive", return_value=False):
            jm.start_supervisor(live=False)

        cmd_used = mock_spawn.call_args[0][0]
        assert "--live" not in cmd_used

    def test_spawn_failure_raises_runtime_error(self, jm):
        with patch("src.broker.job_manager._spawn_detached", side_effect=OSError("no exe")), \
             patch("src.broker.job_manager._pid_alive", return_value=False):
            with pytest.raises(RuntimeError, match="supervisor spawn failed"):
                jm.start_supervisor()


class TestStopSupervisor:
    def test_stop_calls_terminate_and_clears_pid(self, jm):
        jm.db.set_state(SUPERVISOR_PID_KEY, "55555")

        # D15 fix: stop_supervisor now verifies the kill took before
        # clearing state. The mock must report the pid alive on the
        # initial supervisor_status() probe, then dead after _terminate.
        call_count = {"n": 0}

        def pid_alive_side_effect(pid):
            call_count["n"] += 1
            return call_count["n"] == 1  # alive on first call only

        with patch("src.broker.job_manager._pid_alive", side_effect=pid_alive_side_effect), \
             patch("src.broker.job_manager._terminate", return_value=True) as mock_term, \
             patch("src.broker.job_manager._kill_tree"):
            result = jm.stop_supervisor(grace_s=0.0)

        mock_term.assert_called_once_with(55555, grace_s=0.0)
        assert result["running"] is False
        assert jm.db.get_state(SUPERVISOR_PID_KEY) == ""

    def test_stop_noop_when_not_running(self, jm):
        with patch("src.broker.job_manager._pid_alive", return_value=False), \
             patch("src.broker.job_manager._terminate") as mock_term:
            result = jm.stop_supervisor()

        mock_term.assert_not_called()
        assert result["running"] is False

    def test_stop_clears_started_at(self, jm):
        jm.db.set_state(SUPERVISOR_PID_KEY, "55556")
        jm.db.set_state(SUPERVISOR_STARTED_AT_KEY, "2026-04-23T10:00:00+00:00")

        # D15: alive only on initial probe, dead after _terminate.
        call_count = {"n": 0}
        def pid_alive_side_effect(pid):
            call_count["n"] += 1
            return call_count["n"] == 1

        with patch("src.broker.job_manager._pid_alive", side_effect=pid_alive_side_effect), \
             patch("src.broker.job_manager._terminate", return_value=True):
            jm.stop_supervisor(grace_s=0.0)

        assert jm.db.get_state(SUPERVISOR_STARTED_AT_KEY) == ""


class TestRestartSupervisor:
    def test_restart_calls_stop_then_start(self, jm):
        jm.db.set_state(SUPERVISOR_PID_KEY, "66666")

        fake_proc = MagicMock()
        fake_proc.pid = 77777

        call_order = []

        def fake_terminate(pid, grace_s):
            call_order.append("stop")
            return True

        def fake_spawn(cmd):
            call_order.append("start")
            return fake_proc

        # D15 fix: stop_supervisor verifies kill took.
        # Call sequence:
        #   1. supervisor_status at top of stop → True (alive)
        #   2. D15 post-kill check → False (kill took)
        #   3. supervisor_status return at end of stop → False (state cleared)
        #   4. start_supervisor's status probe → False (cleared, can spawn)
        pid_alive_responses = iter([True, False, False, False])

        with patch("src.broker.job_manager._pid_alive", side_effect=lambda p: next(pid_alive_responses, False)), \
             patch("src.broker.job_manager._terminate", side_effect=fake_terminate), \
             patch("src.broker.job_manager._spawn_detached", side_effect=fake_spawn), \
             patch("src.broker.job_manager.time.sleep"):
            jm.restart_supervisor(grace_s=0.0)

        assert "stop" in call_order
        assert "start" in call_order
        assert call_order.index("stop") < call_order.index("start")


# ---------------------------------------------------------------------------
# 3. One-shot job submission and queries
# ---------------------------------------------------------------------------


class TestSubmitJob:
    def test_submit_returns_job_row(self, jm):
        fake_proc = MagicMock()
        fake_proc.pid = 11111

        with patch("src.broker.job_manager._spawn_detached", return_value=fake_proc):
            row = jm.submit_job("retrain", [sys.executable, "-c", "pass"])

        assert isinstance(row, JobRow)
        assert row.name == "retrain"
        assert row.status == "running"
        assert row.pid == 11111

    def test_submit_uses_job_wrapper_cmd(self, jm):
        fake_proc = MagicMock()
        fake_proc.pid = 22222

        with patch("src.broker.job_manager._spawn_detached", return_value=fake_proc) as mock_spawn:
            jm.submit_job("retrain", ["some_script.py", "--arg", "val"])

        cmd = mock_spawn.call_args[0][0]
        # Must include wrapper invocation
        assert cmd[0] == sys.executable
        assert cmd[1] == "-m"
        assert cmd[2] == "src.broker._job_wrapper"
        # log_path is 4th element, sentinel_path 5th
        assert "retrain_" in cmd[3]  # log_path contains job name
        assert "retrain_" in cmd[4]  # sentinel_path contains job name
        # Original command is appended
        assert "some_script.py" in cmd
        assert "--arg" in cmd
        assert "val" in cmd

    def test_log_path_under_log_dir(self, jm):
        fake_proc = MagicMock()
        fake_proc.pid = 33333

        with patch("src.broker.job_manager._spawn_detached", return_value=fake_proc):
            row = jm.submit_job("retrain", [sys.executable, "-c", "pass"])

        assert row.log_path is not None
        assert str(jm.log_dir) in row.log_path

    def test_sentinel_path_under_sentinel_dir(self, jm):
        fake_proc = MagicMock()
        fake_proc.pid = 33334

        with patch("src.broker.job_manager._spawn_detached", return_value=fake_proc):
            row = jm.submit_job("retrain", [sys.executable, "-c", "pass"])

        assert row.sentinel_path is not None
        assert str(jm.sentinel_dir) in row.sentinel_path

    def test_sentinel_path_contains_job_id(self, jm):
        fake_proc = MagicMock()
        fake_proc.pid = 33335

        with patch("src.broker.job_manager._spawn_detached", return_value=fake_proc):
            row = jm.submit_job("retrain", [sys.executable, "-c", "pass"])

        # Sentinel file must encode the job id so multiple jobs don't collide
        assert str(row.id) in row.sentinel_path

    def test_spawn_failure_marks_row_failed(self, jm):
        with patch("src.broker.job_manager._spawn_detached", side_effect=OSError("boom")):
            with pytest.raises(RuntimeError, match="job spawn failed"):
                jm.submit_job("retrain", [sys.executable, "-c", "pass"])

        rows = jm.list_recent(limit=5)
        assert len(rows) == 1
        assert rows[0].status == "failed"
        assert rows[0].exit_code == -1


class TestIsRunning:
    def test_returns_true_while_running(self, jm):
        fake_proc = MagicMock()
        fake_proc.pid = 44444

        with patch("src.broker.job_manager._spawn_detached", return_value=fake_proc):
            jm.submit_job("refresh_cal", [sys.executable, "-c", "pass"])

        assert jm.is_running("refresh_cal") is True

    def test_returns_false_when_no_job(self, jm):
        assert jm.is_running("nonexistent_job") is False

    def test_returns_false_after_reconcile_completes(self, jm, tmp_path):
        fake_proc = MagicMock()
        fake_proc.pid = 55555
        sentinel_file = None

        def capture_spawn(cmd):
            nonlocal sentinel_file
            # cmd[4] is the sentinel path argument passed to the wrapper
            sentinel_file = Path(cmd[4])
            return fake_proc

        with patch("src.broker.job_manager._spawn_detached", side_effect=capture_spawn):
            row = jm.submit_job("refresh_cal", [sys.executable, "-c", "pass"])

        # Write the sentinel to simulate completion
        sentinel_file.parent.mkdir(parents=True, exist_ok=True)
        sentinel_file.write_text("0")

        with patch("src.broker.job_manager._pid_alive", return_value=False):
            jm.reconcile()

        assert jm.is_running("refresh_cal") is False


class TestGetJob:
    def test_get_existing_job(self, jm):
        fake_proc = MagicMock()
        fake_proc.pid = 12345

        with patch("src.broker.job_manager._spawn_detached", return_value=fake_proc):
            submitted = jm.submit_job("retrain", [sys.executable, "-c", "pass"])

        fetched = jm.get_job(submitted.id)
        assert fetched is not None
        assert fetched.id == submitted.id
        assert fetched.name == "retrain"

    def test_get_missing_job_returns_none(self, jm):
        assert jm.get_job(99999) is None


class TestListRecent:
    def test_returns_most_recent_first(self, jm):
        fake_proc = MagicMock()
        fake_proc.pid = 99

        with patch("src.broker.job_manager._spawn_detached", return_value=fake_proc):
            a = jm.submit_job("job_a", [sys.executable, "-c", "pass"])
            b = jm.submit_job("job_b", [sys.executable, "-c", "pass"])
            c = jm.submit_job("job_c", [sys.executable, "-c", "pass"])

        rows = jm.list_recent(limit=10)
        ids = [r.id for r in rows]
        assert ids == [c.id, b.id, a.id]

    def test_respects_limit(self, jm):
        fake_proc = MagicMock()
        fake_proc.pid = 100

        with patch("src.broker.job_manager._spawn_detached", return_value=fake_proc):
            for _ in range(6):
                jm.submit_job("job", [sys.executable, "-c", "pass"])

        assert len(jm.list_recent(limit=5)) == 5


# ---------------------------------------------------------------------------
# 4. Reconciliation
# ---------------------------------------------------------------------------


class TestReconcile:
    def _make_running_job(self, jm, pid, started_at=None):
        """Insert a 'running' job row directly without spawning."""
        if started_at is None:
            started_at = datetime.now(timezone.utc).isoformat()
        jm.db.conn.execute(
            "INSERT INTO jobs (name, pid, status, started_at, sentinel_path, log_path, args_json) "
            "VALUES (?, ?, 'running', ?, NULL, NULL, '{}')",
            ("test_job", pid, started_at),
        )
        jm.db.conn.commit()
        cur = jm.db.conn.execute("SELECT last_insert_rowid()")
        return cur.fetchone()[0]

    def _set_sentinel(self, jm, job_id, sentinel_dir, content: str):
        """Write a sentinel file and update the row to point to it."""
        sentinel = sentinel_dir / f"test_job_{job_id}.exit"
        sentinel.write_text(content)
        jm.db.conn.execute(
            "UPDATE jobs SET sentinel_path = ? WHERE id = ?",
            (str(sentinel), job_id),
        )
        jm.db.conn.commit()
        return sentinel

    def test_sentinel_exit_0_marks_completed(self, jm, tmp_path):
        sentinel_dir = tmp_path / "sentinels"
        sentinel_dir.mkdir()
        job_id = self._make_running_job(jm, pid=None)
        self._set_sentinel(jm, job_id, sentinel_dir, "0")

        updated = jm.reconcile()

        assert job_id in updated
        row = jm.get_job(job_id)
        assert row.status == "completed"
        assert row.exit_code == 0

    def test_sentinel_exit_1_marks_failed(self, jm, tmp_path):
        sentinel_dir = tmp_path / "sentinels"
        sentinel_dir.mkdir()
        job_id = self._make_running_job(jm, pid=None)
        self._set_sentinel(jm, job_id, sentinel_dir, "1")

        updated = jm.reconcile()

        assert job_id in updated
        row = jm.get_job(job_id)
        assert row.status == "failed"
        assert row.exit_code == 1

    def test_sentinel_garbage_uses_exit_code_255(self, jm, tmp_path):
        sentinel_dir = tmp_path / "sentinels"
        sentinel_dir.mkdir()
        job_id = self._make_running_job(jm, pid=None)
        self._set_sentinel(jm, job_id, sentinel_dir, "not_a_number")

        jm.reconcile()

        row = jm.get_job(job_id)
        assert row.status == "failed"
        assert row.exit_code == 255

    def test_no_sentinel_pid_alive_stays_running(self, jm):
        job_id = self._make_running_job(jm, pid=12345)

        with patch("src.broker.job_manager._pid_alive", return_value=True):
            updated = jm.reconcile()

        assert job_id not in updated
        assert jm.get_job(job_id).status == "running"

    def test_no_sentinel_pid_dead_old_job_marks_failed(self, jm):
        # started_at is well in the past (> 2s grace window)
        old_started = "2026-04-01T00:00:00+00:00"
        job_id = self._make_running_job(jm, pid=99999, started_at=old_started)

        with patch("src.broker.job_manager._pid_alive", return_value=False):
            updated = jm.reconcile()

        assert job_id in updated
        row = jm.get_job(job_id)
        assert row.status == "failed"
        assert row.exit_code is None

    def test_no_sentinel_pid_dead_within_grace_stays_running(self, jm):
        # started_at is right now — within the 2s grace window
        recent_started = datetime.now(timezone.utc).isoformat()
        job_id = self._make_running_job(jm, pid=99999, started_at=recent_started)

        with patch("src.broker.job_manager._pid_alive", return_value=False):
            updated = jm.reconcile()

        assert job_id not in updated
        assert jm.get_job(job_id).status == "running"

    def test_reconcile_returns_list_of_updated_ids(self, jm, tmp_path):
        sentinel_dir = tmp_path / "sentinels"
        sentinel_dir.mkdir()
        id1 = self._make_running_job(jm, pid=None)
        id2 = self._make_running_job(jm, pid=None)
        self._set_sentinel(jm, id1, sentinel_dir, "0")
        self._set_sentinel(jm, id2, sentinel_dir, "1")

        updated = jm.reconcile()

        assert set(updated) == {id1, id2}

    def test_non_running_rows_untouched(self, jm, tmp_path):
        # Insert a completed row
        jm.db.conn.execute(
            "INSERT INTO jobs (name, status, args_json) VALUES ('done_job', 'completed', '{}')"
        )
        jm.db.conn.commit()
        cur = jm.db.conn.execute("SELECT last_insert_rowid()")
        done_id = cur.fetchone()[0]

        updated = jm.reconcile()

        assert done_id not in updated
        assert jm.get_job(done_id).status == "completed"

    def test_ended_at_set_on_completion(self, jm, tmp_path):
        sentinel_dir = tmp_path / "sentinels"
        sentinel_dir.mkdir()
        job_id = self._make_running_job(jm, pid=None)
        self._set_sentinel(jm, job_id, sentinel_dir, "0")

        jm.reconcile()

        row = jm.get_job(job_id)
        assert row.ended_at is not None


# ---------------------------------------------------------------------------
# 5. cancel_job
# ---------------------------------------------------------------------------


class TestCancelJob:
    def test_cancels_running_job(self, jm):
        fake_proc = MagicMock()
        fake_proc.pid = 77777

        with patch("src.broker.job_manager._spawn_detached", return_value=fake_proc):
            row = jm.submit_job("retrain", [sys.executable, "-c", "pass"])

        with patch("src.broker.job_manager._terminate", return_value=True) as mock_term, \
             patch("src.broker.job_manager._pid_alive", return_value=True):
            cancelled = jm.cancel_job(row.id, grace_s=0.0)

        mock_term.assert_called_once_with(77777, grace_s=0.0)
        assert cancelled.status == "killed"

    def test_cancel_noop_when_not_running(self, jm):
        # Insert a completed job
        jm.db.conn.execute(
            "INSERT INTO jobs (name, pid, status, args_json) "
            "VALUES ('done', 88888, 'completed', '{}')"
        )
        jm.db.conn.commit()
        cur = jm.db.conn.execute("SELECT last_insert_rowid()")
        job_id = cur.fetchone()[0]

        with patch("src.broker.job_manager._terminate") as mock_term:
            result = jm.cancel_job(job_id)

        mock_term.assert_not_called()
        # Row remains completed
        assert result.status == "completed"

    def test_cancel_nonexistent_job_returns_none(self, jm):
        with patch("src.broker.job_manager._terminate") as mock_term:
            result = jm.cancel_job(99999)

        mock_term.assert_not_called()
        assert result is None

    def test_cancel_sets_ended_at(self, jm):
        fake_proc = MagicMock()
        fake_proc.pid = 88881

        with patch("src.broker.job_manager._spawn_detached", return_value=fake_proc):
            row = jm.submit_job("retrain", [sys.executable, "-c", "pass"])

        with patch("src.broker.job_manager._terminate", return_value=True), \
             patch("src.broker.job_manager._pid_alive", return_value=True):
            cancelled = jm.cancel_job(row.id, grace_s=0.0)

        assert cancelled.ended_at is not None

    def test_cancel_sets_negative_sigterm_exit_code(self, jm):
        fake_proc = MagicMock()
        fake_proc.pid = 88882

        with patch("src.broker.job_manager._spawn_detached", return_value=fake_proc):
            row = jm.submit_job("retrain", [sys.executable, "-c", "pass"])

        with patch("src.broker.job_manager._terminate", return_value=True), \
             patch("src.broker.job_manager._pid_alive", return_value=True):
            cancelled = jm.cancel_job(row.id, grace_s=0.0)

        assert cancelled.exit_code == -signal.SIGTERM


# ---------------------------------------------------------------------------
# 6. tail_log
# ---------------------------------------------------------------------------


class TestTailLog:
    def test_nonexistent_job_returns_empty(self, jm):
        assert jm.tail_log(99999) == ""

    def test_job_with_no_log_path_returns_empty(self, jm):
        # Insert a job with no log_path
        jm.db.conn.execute(
            "INSERT INTO jobs (name, status, args_json) VALUES ('nolog', 'running', '{}')"
        )
        jm.db.conn.commit()
        cur = jm.db.conn.execute("SELECT last_insert_rowid()")
        job_id = cur.fetchone()[0]

        assert jm.tail_log(job_id) == ""

    def test_missing_log_file_returns_empty(self, jm, tmp_path):
        log_path = tmp_path / "missing.log"
        jm.db.conn.execute(
            "INSERT INTO jobs (name, status, log_path, args_json) "
            "VALUES ('job', 'running', ?, '{}')",
            (str(log_path),),
        )
        jm.db.conn.commit()
        cur = jm.db.conn.execute("SELECT last_insert_rowid()")
        job_id = cur.fetchone()[0]

        assert jm.tail_log(job_id) == ""

    def test_returns_last_n_lines(self, jm, tmp_path):
        log_path = tmp_path / "job.log"
        lines = [f"line {i}\n" for i in range(50)]
        log_path.write_text("".join(lines))

        jm.db.conn.execute(
            "INSERT INTO jobs (name, status, log_path, args_json) "
            "VALUES ('job', 'running', ?, '{}')",
            (str(log_path),),
        )
        jm.db.conn.commit()
        cur = jm.db.conn.execute("SELECT last_insert_rowid()")
        job_id = cur.fetchone()[0]

        result = jm.tail_log(job_id, n_lines=10)
        tail_lines = result.splitlines()
        assert len(tail_lines) == 10
        assert "line 49" in tail_lines[-1]
        assert "line 40" in tail_lines[0]

    def test_returns_all_lines_when_fewer_than_n(self, jm, tmp_path):
        log_path = tmp_path / "short.log"
        log_path.write_text("only one line\n")

        jm.db.conn.execute(
            "INSERT INTO jobs (name, status, log_path, args_json) "
            "VALUES ('job', 'running', ?, '{}')",
            (str(log_path),),
        )
        jm.db.conn.commit()
        cur = jm.db.conn.execute("SELECT last_insert_rowid()")
        job_id = cur.fetchone()[0]

        result = jm.tail_log(job_id, n_lines=80)
        assert "only one line" in result

    def test_handles_encoding_errors_with_replace(self, jm, tmp_path):
        log_path = tmp_path / "binary.log"
        # Write a file with invalid UTF-8 bytes
        log_path.write_bytes(b"good text\n\xff\xfe bad bytes\ngood again\n")

        jm.db.conn.execute(
            "INSERT INTO jobs (name, status, log_path, args_json) "
            "VALUES ('job', 'running', ?, '{}')",
            (str(log_path),),
        )
        jm.db.conn.commit()
        cur = jm.db.conn.execute("SELECT last_insert_rowid()")
        job_id = cur.fetchone()[0]

        # Should not raise; replacement characters are inserted
        result = jm.tail_log(job_id, n_lines=80)
        assert isinstance(result, str)
        assert "good text" in result
        assert "good again" in result


# ---------------------------------------------------------------------------
# 7. _job_wrapper integration — actually spawns real subprocesses
# ---------------------------------------------------------------------------


class TestJobWrapperIntegration:
    """These tests do spawn real processes via subprocess.run (not _spawn_detached),
    so they exercise the sentinel + log logic end-to-end without touching JobManager."""

    def _run_wrapper(self, tmp_path, extra_cmd: list[str]) -> subprocess.CompletedProcess:
        log_path = tmp_path / "wrapper_test.log"
        sentinel_path = tmp_path / "wrapper_test.exit"
        cmd = [
            sys.executable, "-m", "src.broker._job_wrapper",
            str(log_path), str(sentinel_path),
        ] + extra_cmd
        return subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=30,
        ), log_path, sentinel_path

    def test_zero_exit_writes_sentinel_0(self, tmp_path):
        result, log_path, sentinel_path = self._run_wrapper(
            tmp_path, [sys.executable, "-c", "import sys; sys.exit(0)"]
        )
        assert sentinel_path.exists(), "Sentinel file must be created"
        assert sentinel_path.read_text().strip() == "0"

    def test_log_file_created(self, tmp_path):
        _, log_path, _ = self._run_wrapper(
            tmp_path, [sys.executable, "-c", "print('hello from job')"]
        )
        assert log_path.exists()

    def test_nonzero_exit_writes_correct_code(self, tmp_path):
        _, _, sentinel_path = self._run_wrapper(
            tmp_path, [sys.executable, "-c", "import sys; sys.exit(3)"]
        )
        assert sentinel_path.exists()
        assert sentinel_path.read_text().strip() == "3"

    def test_exit_1_writes_sentinel_1(self, tmp_path):
        _, _, sentinel_path = self._run_wrapper(
            tmp_path, [sys.executable, "-c", "import sys; sys.exit(1)"]
        )
        assert sentinel_path.read_text().strip() == "1"

    def test_stdout_captured_to_log(self, tmp_path):
        _, log_path, _ = self._run_wrapper(
            tmp_path,
            [sys.executable, "-c", "print('captured_output_marker')"],
        )
        content = log_path.read_text()
        assert "captured_output_marker" in content

    def test_stderr_captured_to_log(self, tmp_path):
        _, log_path, _ = self._run_wrapper(
            tmp_path,
            [sys.executable, "-c",
             "import sys; sys.stderr.write('error_marker\\n')"],
        )
        content = log_path.read_text()
        assert "error_marker" in content

    def test_atomic_sentinel_write(self, tmp_path):
        """Sentinel file must not leave a .tmp partial file on success."""
        _, _, sentinel_path = self._run_wrapper(
            tmp_path, [sys.executable, "-c", "import sys; sys.exit(0)"]
        )
        tmp_sentinel = sentinel_path.with_suffix(sentinel_path.suffix + ".tmp")
        # The .tmp file must be gone after atomic rename
        assert not tmp_sentinel.exists()
        # The real sentinel must exist and be valid
        assert sentinel_path.exists()
        assert sentinel_path.read_text().strip() == "0"

    def test_missing_args_exits_with_2(self, tmp_path):
        """Wrapper invoked with too few args should exit 2 (usage error)."""
        result = subprocess.run(
            [sys.executable, "-m", "src.broker._job_wrapper"],
            capture_output=True,
            text=True,
            timeout=10,
        )
        assert result.returncode == 2


# ---------------------------------------------------------------------------
# 8. _write_sentinel unit tests (wrapper helper)
# ---------------------------------------------------------------------------


class TestWriteSentinel:
    def test_writes_exit_code(self, tmp_path):
        sentinel = tmp_path / "sub" / "test.exit"
        _write_sentinel(str(sentinel), 0)
        assert sentinel.read_text() == "0"

    def test_creates_parent_dirs(self, tmp_path):
        deep_sentinel = tmp_path / "a" / "b" / "c" / "test.exit"
        _write_sentinel(str(deep_sentinel), 42)
        assert deep_sentinel.exists()
        assert deep_sentinel.read_text() == "42"

    def test_overwrites_existing(self, tmp_path):
        sentinel = tmp_path / "test.exit"
        sentinel.write_text("99")
        _write_sentinel(str(sentinel), 0)
        assert sentinel.read_text() == "0"

    def test_no_tmp_file_after_write(self, tmp_path):
        sentinel = tmp_path / "test.exit"
        _write_sentinel(str(sentinel), 7)
        tmp_file = sentinel.with_suffix(sentinel.suffix + ".tmp")
        assert not tmp_file.exists()

    def test_nonzero_code_written(self, tmp_path):
        sentinel = tmp_path / "test.exit"
        _write_sentinel(str(sentinel), 127)
        assert sentinel.read_text() == "127"


# ---------------------------------------------------------------------------
# 9. JobManager schema and init
# ---------------------------------------------------------------------------


class TestJobManagerInit:
    def test_creates_jobs_table(self, jm):
        cur = jm.db.conn.execute(
            "SELECT name FROM sqlite_master WHERE type='table' AND name='jobs'"
        )
        assert cur.fetchone() is not None

    def test_creates_log_dir(self, tmp_path, db):
        log_dir = tmp_path / "custom_logs" / "jobs"
        sentinel_dir = tmp_path / "custom_sentinels"
        JobManager(db=db, log_dir=log_dir, sentinel_dir=sentinel_dir)
        assert log_dir.exists()

    def test_creates_sentinel_dir(self, tmp_path, db):
        log_dir = tmp_path / "logs"
        sentinel_dir = tmp_path / "custom_sentinels" / "deep"
        JobManager(db=db, log_dir=log_dir, sentinel_dir=sentinel_dir)
        assert sentinel_dir.exists()

    def test_idempotent_init(self, db, tmp_path):
        log_dir = tmp_path / "logs"
        sentinel_dir = tmp_path / "sentinels"
        JobManager(db=db, log_dir=log_dir, sentinel_dir=sentinel_dir)
        JobManager(db=db, log_dir=log_dir, sentinel_dir=sentinel_dir)  # must not raise


# ---------------------------------------------------------------------------
# 10. JobRow.args() helper
# ---------------------------------------------------------------------------


class TestJobRowArgs:
    def test_parses_json_args(self, jm):
        fake_proc = MagicMock()
        fake_proc.pid = 5000

        with patch("src.broker.job_manager._spawn_detached", return_value=fake_proc):
            row = jm.submit_job("retrain", [sys.executable, "-c", "pass"], args={"fold": 7})

        assert row.args() == {"fold": 7}

    def test_empty_args_json_returns_empty_dict(self):
        row = JobRow(
            id=1, name="x", pid=None, status="pending",
            started_at=None, ended_at=None, exit_code=None,
            log_path=None, sentinel_path=None, args_json="",
        )
        assert row.args() == {}

    def test_invalid_json_returns_empty_dict(self):
        row = JobRow(
            id=1, name="x", pid=None, status="pending",
            started_at=None, ended_at=None, exit_code=None,
            log_path=None, sentinel_path=None, args_json="not-json",
        )
        assert row.args() == {}


# ---------------------------------------------------------------------------
# 11. _check_job_done static method
# ---------------------------------------------------------------------------


class TestCheckJobDone:
    def test_sentinel_exists_exit_0(self, tmp_path):
        sentinel = tmp_path / "test.exit"
        sentinel.write_text("0")
        rc, reason = JobManager._check_job_done(None, str(sentinel), None)
        assert rc == 0
        assert reason == "sentinel"

    def test_sentinel_exists_exit_1(self, tmp_path):
        sentinel = tmp_path / "test.exit"
        sentinel.write_text("1")
        rc, reason = JobManager._check_job_done(None, str(sentinel), None)
        assert rc == 1
        assert reason == "sentinel"

    def test_sentinel_garbage_returns_255(self, tmp_path):
        sentinel = tmp_path / "test.exit"
        sentinel.write_text("GARBAGE")
        rc, reason = JobManager._check_job_done(None, str(sentinel), None)
        assert rc == 255
        assert reason == "sentinel"

    def test_no_sentinel_pid_alive_returns_none(self):
        with patch("src.broker.job_manager._pid_alive", return_value=True):
            rc, reason = JobManager._check_job_done(12345, None, None)
        assert rc is None
        assert reason is None

    def test_no_sentinel_dead_pid_old_job_returns_lost(self):
        with patch("src.broker.job_manager._pid_alive", return_value=False):
            rc, reason = JobManager._check_job_done(
                99999, None, "2026-01-01T00:00:00+00:00"
            )
        assert rc is None
        assert reason == "lost"

    def test_no_sentinel_dead_pid_within_grace_returns_none(self):
        started_at = datetime.now(timezone.utc).isoformat()
        with patch("src.broker.job_manager._pid_alive", return_value=False):
            rc, reason = JobManager._check_job_done(99999, None, started_at)
        assert rc is None
        assert reason is None

    def test_invalid_started_at_returns_lost(self):
        with patch("src.broker.job_manager._pid_alive", return_value=False):
            rc, reason = JobManager._check_job_done(99999, None, "not-a-date")
        # Invalid date can't parse → lost
        assert reason == "lost"


class TestCloseConsoleAncestorSafety:
    """_close_console_ancestor must NOT terminate a console that's also
    an ancestor of the dashboard process. Audit found that an orphan
    bot launched from the same cmd.exe that hosts streamlit would lead
    to terminating cmd.exe, taking down the dashboard.
    """

    def test_skips_console_shared_with_calling_process(self):
        """When the candidate console PID is in the calling process's
        ancestor chain, don't terminate it.
        """
        from unittest.mock import MagicMock, patch
        from src.broker.job_manager import _close_console_ancestor

        # Mock psutil with: bot pid → cmd.exe (PID 100) → ...
        # AND self process → cmd.exe (PID 100) → ... (shared!)
        bot_proc = MagicMock()
        cmd_proc = MagicMock()
        cmd_proc.pid = 100
        cmd_proc.name.return_value = "cmd.exe"
        cmd_proc.terminate = MagicMock()
        bot_proc.parents.return_value = [cmd_proc]

        self_proc = MagicMock()
        self_proc.parents.return_value = [cmd_proc]  # SAME cmd.exe

        fake_psutil = MagicMock()
        fake_psutil.Process.side_effect = lambda pid: (
            bot_proc if pid == 999 else self_proc
        )
        fake_psutil.NoSuchProcess = type("NSP", (Exception,), {})
        fake_psutil.AccessDenied = type("AD", (Exception,), {})

        with patch.dict("sys.modules", {"psutil": fake_psutil}):
            _close_console_ancestor(999)

        # cmd.exe must NOT have been terminated — it's the dashboard's host
        cmd_proc.terminate.assert_not_called()

    def test_terminates_unshared_console(self):
        """When the bot's console is NOT in the calling process's chain,
        the console SHOULD be terminated (normal cleanup case).
        """
        from unittest.mock import MagicMock, patch
        from src.broker.job_manager import _close_console_ancestor

        bot_proc = MagicMock()
        bot_cmd = MagicMock()
        bot_cmd.pid = 200  # bot's console
        bot_cmd.name.return_value = "cmd.exe"
        bot_cmd.terminate = MagicMock()
        bot_cmd.wait = MagicMock()
        bot_proc.parents.return_value = [bot_cmd]

        self_proc = MagicMock()
        self_cmd = MagicMock()
        self_cmd.pid = 300  # different cmd.exe
        self_cmd.name.return_value = "cmd.exe"
        self_proc.parents.return_value = [self_cmd]

        fake_psutil = MagicMock()
        fake_psutil.Process.side_effect = lambda pid: (
            bot_proc if pid == 999 else self_proc
        )
        fake_psutil.NoSuchProcess = type("NSP", (Exception,), {})
        fake_psutil.AccessDenied = type("AD", (Exception,), {})
        fake_psutil.TimeoutExpired = type("TE", (Exception,), {})

        with patch.dict("sys.modules", {"psutil": fake_psutil}):
            _close_console_ancestor(999)

        # bot's cmd.exe terminated; self's cmd.exe untouched
        bot_cmd.terminate.assert_called_once()
        self_cmd.terminate.assert_not_called()


class TestAdoptRunningSupervisors:
    """Cover the adoption logic that re-binds the state DB to running
    supervisor / bot processes the dashboard didn't spawn."""

    def test_no_processes_returns_all_none(self, jm):
        with patch("src.broker.job_manager._find_bot_processes", return_value=[]):
            adopted = jm.adopt_running_supervisors()
        # 4th kind "shadow" added 2026-05-15.
        assert adopted == {"equity": None, "btc": None, "forex": None,
                           "shadow": None}

    def test_skips_kind_when_existing_pid_alive(self, jm, db):
        """If state DB already records a live PID, do not overwrite it."""
        db.set_state("supervisor_pid", str(os.getpid()))  # alive (us)
        with patch("src.broker.job_manager._find_bot_processes",
                   return_value=[12345]):
            adopted = jm.adopt_running_supervisors()
        assert adopted["equity"] is None
        # State unchanged
        assert db.get_state("supervisor_pid") == str(os.getpid())

    def test_adopts_supervisor_pid_when_one_match(self, jm, db):
        """One supervisor-module process found → adopt it."""
        def fake_find(module):
            return [11111] if module == "scripts.run_forever" else []
        with patch("src.broker.job_manager._find_bot_processes", side_effect=fake_find):
            adopted = jm.adopt_running_supervisors()
        assert adopted["equity"] == 11111
        assert db.get_state("supervisor_pid") == "11111"
        # Started_at stamped
        assert db.get_state("supervisor_started_at")

    def test_falls_back_to_bot_module_when_supervisor_missing(self, jm, db):
        """No supervisor process but bot is running → adopt bot PID.

        This is the user's case: they killed the supervisor terminal but
        the bot keeps trading. ORPHAN red was misleading; bot adoption
        keeps the dashboard accurate.
        """
        def fake_find(module):
            if module == "scripts.run_forever":
                return []
            if module == "src.broker.main":
                return [22222]
            return []
        with patch("src.broker.job_manager._find_bot_processes", side_effect=fake_find):
            adopted = jm.adopt_running_supervisors()
        assert adopted["equity"] == 22222
        assert db.get_state("supervisor_pid") == "22222"

    def test_skips_kind_when_multiple_supervisors_match(self, jm, db):
        """Two processes matching = ambiguous; do not pick one randomly."""
        def fake_find(module):
            return [11111, 11112] if module == "scripts.run_forever" else []
        with patch("src.broker.job_manager._find_bot_processes", side_effect=fake_find):
            adopted = jm.adopt_running_supervisors()
        assert adopted["equity"] is None
        assert (db.get_state("supervisor_pid") or "") == ""

    def test_does_not_fall_back_to_bot_when_supervisor_ambiguous(self, jm, db):
        """If two supervisors are running, don't adopt the bot — operator
        must intervene first to clear the duplicate supervisor."""
        def fake_find(module):
            if module == "scripts.run_forever":
                return [11111, 11112]
            if module == "src.broker.main":
                return [22222]
            return []
        with patch("src.broker.job_manager._find_bot_processes", side_effect=fake_find):
            adopted = jm.adopt_running_supervisors()
        assert adopted["equity"] is None

    def test_adopts_per_kind_independently(self, jm, db):
        """One kind ambiguous shouldn't block adoption of the other kinds."""
        def fake_find(module):
            mapping = {
                "scripts.run_forever": [33333],
                "scripts.run_forever_btc": [],
                "src.broker.btc_main": [44444],
                "scripts.run_forever_forex": [55555, 55556],  # ambiguous
            }
            return mapping.get(module, [])
        with patch("src.broker.job_manager._find_bot_processes", side_effect=fake_find):
            adopted = jm.adopt_running_supervisors()
        assert adopted["equity"] == 33333
        assert adopted["btc"] == 44444
        assert adopted["forex"] is None

    def test_handles_psutil_exception_gracefully(self, jm, db):
        """A psutil failure on one module should not crash the loop."""
        def fake_find(module):
            if module == "scripts.run_forever":
                raise OSError("simulated psutil failure")
            return []
        with patch("src.broker.job_manager._find_bot_processes", side_effect=fake_find):
            # Should not raise
            adopted = jm.adopt_running_supervisors()
        # Other kinds may still adopt; equity returns None due to exception
        assert adopted["equity"] is None
