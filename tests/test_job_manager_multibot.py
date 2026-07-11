from __future__ import annotations

"""Tests for multi-bot supervisor support in JobManager.

Existing single-bot tests live in test_job_manager.py and continue to pass
because the new ``kind`` parameter defaults to ``"equity"`` for backward
compatibility.
"""

import os
from unittest.mock import MagicMock, patch

import pytest

from src.broker.job_manager import (
    JobManager,
    SUPERVISOR_KINDS,
    _pid_alive,
)
from src.data.database import Database


@pytest.fixture
def jm(tmp_path):
    db_file = tmp_path / "test_jobs.db"
    d = Database(str(db_file))
    d.create_tables()
    log_dir = tmp_path / "logs" / "jobs"
    sentinel_dir = tmp_path / "logs" / "sentinels"
    yield JobManager(db=d, log_dir=log_dir, sentinel_dir=sentinel_dir)
    d.close()


# ---------------------------------------------------------------------------
# Kind config sanity
# ---------------------------------------------------------------------------


def test_three_supervisor_kinds_registered():
    # 4th kind "shadow" added 2026-05-15 for shadow validation framework.
    assert set(SUPERVISOR_KINDS) == {"equity", "btc", "forex", "shadow"}


def test_unknown_kind_raises():
    cfg = JobManager._kind_cfg
    with pytest.raises(ValueError, match="Unknown supervisor kind"):
        cfg("nonexistent")


def test_each_kind_has_required_keys():
    required = {
        "module", "pid_key", "started_at_key", "restart_count_key",
        "last_restart_iso_key", "last_reason_key", "label",
    }
    for kind, cfg in SUPERVISOR_KINDS.items():
        missing = required - set(cfg)
        assert not missing, f"{kind} missing keys: {missing}"


def test_kinds_use_unique_pid_keys():
    pid_keys = [cfg["pid_key"] for cfg in SUPERVISOR_KINDS.values()]
    assert len(pid_keys) == len(set(pid_keys)), "PID keys must be unique"


def test_kinds_use_distinct_modules():
    modules = [cfg["module"] for cfg in SUPERVISOR_KINDS.values()]
    assert len(modules) == len(set(modules)), "supervisor modules must differ"


# ---------------------------------------------------------------------------
# supervisor_status per kind
# ---------------------------------------------------------------------------


def test_btc_supervisor_status_reads_btc_pid_key(jm):
    jm.db.set_state("btc_supervisor_pid", str(os.getpid()))
    jm.db.set_state("btc_supervisor_restarts", "5")
    status = jm.supervisor_status(kind="btc")
    assert status["running"] is True
    assert status["pid"] == os.getpid()
    assert status["restart_count"] == 5
    assert status["kind"] == "btc"


def test_forex_supervisor_status_reads_forex_pid_key(jm):
    jm.db.set_state("forex_supervisor_pid", str(os.getpid()))
    jm.db.set_state("forex_supervisor_restarts", "2")
    status = jm.supervisor_status(kind="forex")
    assert status["running"] is True
    assert status["pid"] == os.getpid()
    assert status["restart_count"] == 2
    assert status["kind"] == "forex"


def test_equity_status_does_not_see_btc_pid(jm):
    """Equity status reads supervisor_pid, not btc_supervisor_pid."""
    jm.db.set_state("btc_supervisor_pid", str(os.getpid()))
    status = jm.supervisor_status(kind="equity")
    assert status["running"] is False
    assert status["pid"] is None


def test_btc_stale_pid_clears_btc_keys_only(jm):
    """A dead BTC pid clears btc_supervisor_pid but leaves equity untouched."""
    jm.db.set_state("supervisor_pid", str(os.getpid()))  # equity alive
    jm.db.set_state("btc_supervisor_pid", "999999999")   # btc dead

    with patch("src.broker.job_manager._pid_alive",
               side_effect=lambda pid: pid == os.getpid()):
        jm.supervisor_status(kind="btc")  # triggers cleanup

    assert jm.db.get_state("btc_supervisor_pid") == ""
    # Equity record untouched.
    assert jm.db.get_state("supervisor_pid") == str(os.getpid())


# ---------------------------------------------------------------------------
# start_supervisor per kind
# ---------------------------------------------------------------------------


def test_start_btc_spawns_run_forever_btc(jm):
    fake = MagicMock()
    fake.pid = 11111

    with patch("src.broker.job_manager._spawn_detached", return_value=fake) as mock_spawn, \
         patch("src.broker.job_manager._pid_alive",
               side_effect=lambda pid: pid == 11111):
        jm.start_supervisor(kind="btc")

    cmd = mock_spawn.call_args[0][0]
    assert "scripts.run_forever_btc" in cmd
    assert "scripts.run_forever_forex" not in cmd
    assert jm.db.get_state("btc_supervisor_pid") == "11111"


def test_start_forex_spawns_run_forever_forex(jm):
    fake = MagicMock()
    fake.pid = 22222

    with patch("src.broker.job_manager._spawn_detached", return_value=fake) as mock_spawn, \
         patch("src.broker.job_manager._pid_alive",
               side_effect=lambda pid: pid == 22222):
        jm.start_supervisor(kind="forex")

    cmd = mock_spawn.call_args[0][0]
    assert "scripts.run_forever_forex" in cmd
    assert jm.db.get_state("forex_supervisor_pid") == "22222"


def test_start_equity_default_kind_unchanged(jm):
    """No kind argument behaves identically to the original API."""
    fake = MagicMock()
    fake.pid = 33333

    with patch("src.broker.job_manager._spawn_detached", return_value=fake) as mock_spawn, \
         patch("src.broker.job_manager._pid_alive",
               side_effect=lambda pid: pid == 33333):
        jm.start_supervisor()

    cmd = mock_spawn.call_args[0][0]
    assert "scripts.run_forever" in cmd
    # Must NOT be the btc / forex variant.
    assert "scripts.run_forever_btc" not in cmd
    assert "scripts.run_forever_forex" not in cmd
    assert jm.db.get_state("supervisor_pid") == "33333"


def test_start_btc_idempotent_when_already_running(jm):
    jm.db.set_state("btc_supervisor_pid", str(os.getpid()))

    with patch("src.broker.job_manager._spawn_detached") as mock_spawn, \
         patch("src.broker.job_manager._pid_alive", return_value=True):
        jm.start_supervisor(kind="btc")

    mock_spawn.assert_not_called()


def test_start_forex_with_live_flag(jm):
    fake = MagicMock()
    fake.pid = 44444

    with patch("src.broker.job_manager._spawn_detached", return_value=fake) as mock_spawn, \
         patch("src.broker.job_manager._pid_alive",
               side_effect=lambda pid: pid == 44444):
        jm.start_supervisor(kind="forex", live=True)

    cmd = mock_spawn.call_args[0][0]
    assert "--live" in cmd


# ---------------------------------------------------------------------------
# stop_supervisor per kind
# ---------------------------------------------------------------------------


def test_stop_btc_clears_btc_pid_only(jm):
    jm.db.set_state("btc_supervisor_pid", "55555")
    jm.db.set_state("supervisor_pid", "66666")  # equity untouched

    # D15: pid_alive returns True on initial probe, False post-kill.
    seen: list[int] = []
    def pid_alive_side_effect(pid):
        seen.append(pid)
        # First call for the targeted btc PID = alive; subsequent = dead.
        return seen.count(55555) == 1 if pid == 55555 else pid == 66666

    with patch("src.broker.job_manager._pid_alive", side_effect=pid_alive_side_effect), \
         patch("src.broker.job_manager._terminate", return_value=True):
        jm.stop_supervisor(grace_s=0.0, kind="btc")

    assert jm.db.get_state("btc_supervisor_pid") == ""
    # Equity untouched.
    assert jm.db.get_state("supervisor_pid") == "66666"


def test_stop_forex_clears_forex_pid_only(jm):
    jm.db.set_state("forex_supervisor_pid", "77777")
    jm.db.set_state("supervisor_pid", "88888")

    seen: list[int] = []
    def pid_alive_side_effect(pid):
        seen.append(pid)
        return seen.count(77777) == 1 if pid == 77777 else pid == 88888

    with patch("src.broker.job_manager._pid_alive", side_effect=pid_alive_side_effect), \
         patch("src.broker.job_manager._terminate", return_value=True):
        jm.stop_supervisor(grace_s=0.0, kind="forex")

    assert jm.db.get_state("forex_supervisor_pid") == ""
    assert jm.db.get_state("supervisor_pid") == "88888"


# ---------------------------------------------------------------------------
# all_supervisor_status / start_all / stop_all
# ---------------------------------------------------------------------------


def test_all_supervisor_status_returns_one_row_per_kind(jm):
    statuses = jm.all_supervisor_status()
    # 4th kind "shadow" added 2026-05-15.
    assert set(statuses.keys()) == {"equity", "btc", "forex", "shadow"}
    for kind, s in statuses.items():
        assert s["kind"] == kind
        assert s["running"] is False  # nothing seeded


def test_start_all_spawns_three_processes(jm):
    fake_pids = iter([10001, 10002, 10003, 10004])

    def fake_spawn(cmd):
        m = MagicMock()
        m.pid = next(fake_pids)
        return m

    with patch("src.broker.job_manager._spawn_detached", side_effect=fake_spawn) as mock_spawn, \
         patch("src.broker.job_manager._pid_alive",
               side_effect=lambda pid: pid is not None and pid > 10000):
        results = jm.start_all_supervisors()

    assert mock_spawn.call_count == 4  # equity + btc + forex + shadow
    modules = {call.args[0][2] for call in mock_spawn.call_args_list}
    assert modules == {
        "scripts.run_forever",
        "scripts.run_forever_btc",
        "scripts.run_forever_forex",
        "scripts.run_forever_shadow",
    }
    for kind in ("equity", "btc", "forex", "shadow"):
        assert results[kind]["running"] is True


def test_start_all_continues_when_one_fails(jm):
    """If one supervisor's spawn raises, the others still get started."""
    call_count = {"n": 0}

    def fake_spawn(cmd):
        call_count["n"] += 1
        if "run_forever_btc" in cmd[2]:
            raise OSError("simulated btc spawn failure")
        m = MagicMock()
        m.pid = 90000 + call_count["n"]
        return m

    with patch("src.broker.job_manager._spawn_detached", side_effect=fake_spawn), \
         patch("src.broker.job_manager._pid_alive",
               side_effect=lambda pid: pid is not None and pid >= 90000):
        results = jm.start_all_supervisors()

    assert results["equity"]["running"] is True
    assert results["btc"]["running"] is False  # spawn failed
    assert results["forex"]["running"] is True


def test_stop_all_terminates_each_running_kind(jm):
    jm.db.set_state("supervisor_pid", "10001")
    jm.db.set_state("btc_supervisor_pid", "10002")
    jm.db.set_state("forex_supervisor_pid", "10003")

    terminated: list[int] = []

    def fake_term(pid, grace_s=0.0):
        terminated.append(pid)
        return True

    # D15: per-PID first call alive, subsequent dead (verify-after-kill).
    seen_per_pid: dict[int, int] = {}
    def pid_alive_side_effect(pid):
        seen_per_pid[pid] = seen_per_pid.get(pid, 0) + 1
        if pid in (10001, 10002, 10003):
            return seen_per_pid[pid] == 1
        return False

    with patch("src.broker.job_manager._pid_alive",
               side_effect=pid_alive_side_effect), \
         patch("src.broker.job_manager._terminate", side_effect=fake_term), \
         patch("src.broker.job_manager._kill_tree"):
        jm.stop_all_supervisors(grace_s=0.0)

    assert sorted(terminated) == [10001, 10002, 10003]
    # All keys cleared.
    assert jm.db.get_state("supervisor_pid") == ""
    assert jm.db.get_state("btc_supervisor_pid") == ""
    assert jm.db.get_state("forex_supervisor_pid") == ""
