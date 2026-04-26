from __future__ import annotations

"""Tests for scripts/run_forever_forex.py forex supervisor.

Mirrors test_supervisor_btc.py — no real subprocess spawning, only mock.
"""

from unittest.mock import patch

from scripts import run_forever_forex


def test_forex_supervisor_clean_exit_stops():
    """Exit code 0 from forex child must stop the supervisor immediately."""
    with patch.object(run_forever_forex, "_run_once", return_value=0), \
         patch("scripts.run_forever_forex.record_restart"), \
         patch.object(run_forever_forex, "load_config",
                      return_value={"data": {"db_path": ":memory:"}}):
        rc = run_forever_forex.main()
    assert rc == 0


def test_forex_supervisor_crash_loop_brake(monkeypatch):
    """Too many forex bot crashes in one hour must trip the crash-loop brake."""
    monkeypatch.setattr(run_forever_forex, "MIN_BACKOFF_S", 0.0)
    monkeypatch.setattr(run_forever_forex, "MAX_BACKOFF_S", 0.0)
    monkeypatch.setattr(run_forever_forex, "MAX_RESTARTS_PER_HOUR", 3)

    calls = {"n": 0}

    def fake_run(extra, child_handle, config):
        calls["n"] += 1
        return 1  # always crash

    with patch.object(run_forever_forex, "_run_once", side_effect=fake_run), \
         patch("scripts.run_forever_forex.record_restart"), \
         patch.object(run_forever_forex, "load_config",
                      return_value={"data": {"db_path": ":memory:"}}):
        rc = run_forever_forex.main()

    assert rc == 2
    assert calls["n"] == 3


def test_forex_supervisor_shutdown_flag_stops_restart(monkeypatch):
    """SIGTERM mid-wait must cause forex supervisor to exit without another restart."""
    monkeypatch.setattr(run_forever_forex, "MIN_BACKOFF_S", 0.0)

    def crash_run(extra, child_handle, config):
        return 1

    def sleep_flips_flag(seconds, shutdown):
        shutdown["flag"] = True

    with patch.object(run_forever_forex, "_run_once", side_effect=crash_run), \
         patch("scripts.run_forever_forex.sleep_interruptibly",
               side_effect=sleep_flips_flag), \
         patch("scripts.run_forever_forex.record_restart"), \
         patch.object(run_forever_forex, "load_config",
                      return_value={"data": {"db_path": ":memory:"}}):
        rc = run_forever_forex.main()
    assert rc == 0


def test_forex_supervisor_mt5_disconnect_triggers_restart(monkeypatch):
    """Exit code -2 (MT5 disconnect) increments restart count and continues."""
    monkeypatch.setattr(run_forever_forex, "MIN_BACKOFF_S", 0.0)
    monkeypatch.setattr(run_forever_forex, "MAX_RESTARTS_PER_HOUR", 100)

    calls = {"n": 0}

    def controlled_run(extra, child_handle, config):
        calls["n"] += 1
        return -2 if calls["n"] == 1 else 0

    with patch.object(run_forever_forex, "_run_once", side_effect=controlled_run), \
         patch("scripts.run_forever_forex.record_restart") as rec, \
         patch("scripts.run_forever_forex.sleep_interruptibly"), \
         patch.object(run_forever_forex, "load_config",
                      return_value={"data": {"db_path": ":memory:"}}):
        rc = run_forever_forex.main()

    assert rc == 0
    assert calls["n"] == 2
    rec.assert_called()
    first_call = rec.call_args_list[0]
    assert first_call[0][2] == "mt5_terminal_disconnected"


def test_forex_supervisor_uses_separate_state_prefix():
    """forex supervisor records restart state with the forex_supervisor_ prefix."""
    from scripts._supervisor_common import record_restart
    # Just verify the call site uses the right prefix — covered indirectly by
    # the disconnect test (record_restart is called with prefix="forex_supervisor"),
    # but make it explicit here.
    import inspect
    src = inspect.getsource(run_forever_forex)
    assert 'prefix="forex_supervisor"' in src
