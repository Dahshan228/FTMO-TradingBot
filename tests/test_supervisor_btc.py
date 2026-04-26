from __future__ import annotations

"""Tests for scripts/run_forever_btc.py BTC supervisor and shared helpers.

Same pattern as test_supervisor.py — no real subprocess spawning, only mock.
"""

from unittest.mock import patch

import pytest

from scripts import run_forever_btc


# ---------------------------------------------------------------------------
# H1: BTC supervisor restart behavior
# ---------------------------------------------------------------------------


def test_btc_supervisor_clean_exit_stops():
    """Exit code 0 from BTC child must stop the supervisor immediately."""
    with patch.object(run_forever_btc, "_run_once", return_value=0), \
         patch("scripts.run_forever_btc.record_restart"), \
         patch.object(run_forever_btc, "load_config", return_value={"data": {"db_path": ":memory:"}}):
        rc = run_forever_btc.main()
    assert rc == 0


def test_btc_supervisor_crash_loop_brake(monkeypatch):
    """Too many BTC bot crashes in one hour must trip the crash-loop brake."""
    monkeypatch.setattr(run_forever_btc, "MIN_BACKOFF_S", 0.0)
    monkeypatch.setattr(run_forever_btc, "MAX_BACKOFF_S", 0.0)
    monkeypatch.setattr(run_forever_btc, "MAX_RESTARTS_PER_HOUR", 3)

    calls = {"n": 0}

    def fake_run(extra, child_handle, config):
        calls["n"] += 1
        return 1  # always crash

    with patch.object(run_forever_btc, "_run_once", side_effect=fake_run), \
         patch("scripts.run_forever_btc.record_restart"), \
         patch.object(run_forever_btc, "load_config", return_value={"data": {"db_path": ":memory:"}}):
        rc = run_forever_btc.main()

    assert rc == 2
    assert calls["n"] == 3


def test_btc_supervisor_shutdown_flag_stops_restart(monkeypatch):
    """SIGTERM mid-wait must cause BTC supervisor to exit without another restart."""
    monkeypatch.setattr(run_forever_btc, "MIN_BACKOFF_S", 0.0)

    def crash_run(extra, child_handle, config):
        return 1

    def sleep_flips_flag(seconds, shutdown):
        shutdown["flag"] = True

    with patch.object(run_forever_btc, "_run_once", side_effect=crash_run), \
         patch("scripts.run_forever_btc.sleep_interruptibly", side_effect=sleep_flips_flag), \
         patch("scripts.run_forever_btc.record_restart"), \
         patch.object(run_forever_btc, "load_config", return_value={"data": {"db_path": ":memory:"}}):
        rc = run_forever_btc.main()
    assert rc == 0


def test_btc_supervisor_mt5_disconnect_triggers_restart(monkeypatch):
    """Exit code -2 (MT5 disconnect) increments restart count and continues."""
    monkeypatch.setattr(run_forever_btc, "MIN_BACKOFF_S", 0.0)
    monkeypatch.setattr(run_forever_btc, "MAX_RESTARTS_PER_HOUR", 100)

    calls = {"n": 0}

    def controlled_run(extra, child_handle, config):
        calls["n"] += 1
        return -2 if calls["n"] == 1 else 0  # disconnect then clean exit

    with patch.object(run_forever_btc, "_run_once", side_effect=controlled_run), \
         patch("scripts.run_forever_btc.record_restart") as rec, \
         patch("scripts.run_forever_btc.sleep_interruptibly"), \
         patch.object(run_forever_btc, "load_config", return_value={"data": {"db_path": ":memory:"}}):
        rc = run_forever_btc.main()

    assert rc == 0
    assert calls["n"] == 2
    # Restart was recorded with reason "mt5_terminal_disconnected"
    rec.assert_called()
    first_call = rec.call_args_list[0]
    assert first_call[0][2] == "mt5_terminal_disconnected"


# ---------------------------------------------------------------------------
# L1: MT5 health check init fix (shared helper)
# ---------------------------------------------------------------------------


def test_check_mt5_health_not_mt5_provider_skips():
    """health check returns True immediately when provider != 'mt5'."""
    from scripts._supervisor_common import check_mt5_health
    config = {"broker": {"provider": "alpaca"}}
    assert check_mt5_health(config) is True


def test_check_mt5_health_initializes_before_query(monkeypatch):
    """check_mt5_health must call mt5.initialize() before terminal_info()."""
    from scripts._supervisor_common import check_mt5_health

    calls = []

    class _FakeMT5:
        def initialize(self):
            calls.append("initialize")
            return True

        def terminal_info(self):
            calls.append("terminal_info")
            # Return a truthy object to signal healthy
            return object()

        def shutdown(self):
            calls.append("shutdown")

    import sys
    import types
    fake_module = types.ModuleType("MetaTrader5")
    fake_mt5 = _FakeMT5()
    fake_module.initialize = fake_mt5.initialize
    fake_module.terminal_info = fake_mt5.terminal_info
    fake_module.shutdown = fake_mt5.shutdown

    monkeypatch.setitem(sys.modules, "MetaTrader5", fake_module)
    config = {"broker": {"provider": "mt5"}}
    result = check_mt5_health(config)

    assert result is True
    assert calls[0] == "initialize", f"Expected initialize first, got {calls}"
    assert "terminal_info" in calls


def test_check_mt5_health_returns_false_when_terminal_info_none(monkeypatch):
    """When terminal_info() returns None after successful init, returns False."""
    from scripts._supervisor_common import check_mt5_health

    import sys
    import types
    fake_module = types.ModuleType("MetaTrader5")
    fake_module.initialize = lambda: True
    fake_module.terminal_info = lambda: None
    fake_module.shutdown = lambda: None

    monkeypatch.setitem(sys.modules, "MetaTrader5", fake_module)
    config = {"broker": {"provider": "mt5"}}
    result = check_mt5_health(config)
    assert result is False


def test_check_mt5_health_returns_true_when_initialize_fails(monkeypatch):
    """When initialize() fails, returns True (let the child deal with it)."""
    from scripts._supervisor_common import check_mt5_health

    import sys
    import types
    fake_module = types.ModuleType("MetaTrader5")
    fake_module.initialize = lambda: False  # initialization failed
    fake_module.terminal_info = lambda: None
    fake_module.shutdown = lambda: None

    monkeypatch.setitem(sys.modules, "MetaTrader5", fake_module)
    config = {"broker": {"provider": "mt5"}}
    result = check_mt5_health(config)
    assert result is True
