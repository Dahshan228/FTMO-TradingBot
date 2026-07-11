from __future__ import annotations

"""Tests for scripts/run_forever.py supervisor logic.

We don't actually spawn a subprocess — we patch ``_run_once`` and
``_record_restart`` so the loop can be exercised deterministically without
touching the database or the real CLI."""

from collections import deque
from unittest.mock import patch

import pytest

from scripts import run_forever


class _ShutdownAfterNCalls:
    """Callable that returns given exit codes; flips shutdown flag after last."""

    def __init__(self, codes: list[int], shutdown: dict) -> None:
        self._codes = list(codes)
        self._shutdown = shutdown

    def __call__(self, extra):
        if not self._codes:
            self._shutdown["flag"] = True
            return 0
        code = self._codes.pop(0)
        if not self._codes:
            self._shutdown["flag"] = True
        return code


def test_clean_exit_stops_supervisor():
    """Exit code 0 from the child must stop the supervisor immediately."""
    with patch.object(run_forever, "_run_once", return_value=0), \
         patch.object(run_forever, "_record_restart") as rec, \
         patch.object(run_forever, "load_config", return_value={"data": {"db_path": ":memory:"}}):
        rc = run_forever.main()
    assert rc == 0
    rec.assert_not_called()


def test_crash_loop_brake_after_threshold(monkeypatch):
    """Too many restarts in the rolling hour window must halt supervision."""
    # Force tight windows so the test runs fast.
    monkeypatch.setattr(run_forever, "MIN_BACKOFF_S", 0.0)
    monkeypatch.setattr(run_forever, "MAX_BACKOFF_S", 0.0)
    monkeypatch.setattr(run_forever, "MAX_RESTARTS_PER_HOUR", 3)

    calls = {"n": 0}

    def fake_run(extra, child_handle, config):
        calls["n"] += 1
        return 1  # always crash

    with patch.object(run_forever, "_run_once", side_effect=fake_run), \
         patch.object(run_forever, "_record_restart"), \
         patch.object(run_forever, "load_config", return_value={"data": {"db_path": ":memory:"}}):
        rc = run_forever.main()

    # 3 restarts should trip the brake on the 3rd — supervisor returns 2.
    assert rc == 2
    assert calls["n"] == 3


def test_backoff_resets_after_long_uptime(monkeypatch):
    """A child that ran for >5min before crashing should NOT escalate backoff."""
    monkeypatch.setattr(run_forever, "MIN_BACKOFF_S", 1.0)
    monkeypatch.setattr(run_forever, "MAX_BACKOFF_S", 10.0)
    monkeypatch.setattr(run_forever, "MAX_RESTARTS_PER_HOUR", 100)

    sleeps: list[float] = []

    def fake_sleep(seconds, shutdown):
        sleeps.append(seconds)

    calls = {"n": 0}

    def controlled_run(extra, child_handle, config):
        calls["n"] += 1
        return 1 if calls["n"] < 3 else 0  # 2 crashes then clean exit

    # Simulate 3 iterations of main loop. Each crash iteration uses 3 monotonic
    # calls (start, elapsed, brake-window-now); the clean-exit one uses 2.
    # Iter 1: start=0, elapsed=10 (uptime 10s → escalate), now=11
    # Iter 2: start=11, elapsed=611 (uptime 600s → reset), now=612
    # Iter 3: start=612, elapsed=612 (clean exit)
    times = iter([0.0, 10.0, 11.0,
                  11.0, 611.0, 612.0,
                  612.0, 612.0])

    with patch.object(run_forever.time, "monotonic", side_effect=lambda: next(times)), \
         patch.object(run_forever, "_run_once", side_effect=controlled_run), \
         patch.object(run_forever, "_record_restart"), \
         patch.object(run_forever, "_sleep_interruptibly", side_effect=fake_sleep), \
         patch.object(run_forever, "load_config", return_value={"data": {"db_path": ":memory:"}}):
        rc = run_forever.main()

    assert rc == 0
    # 2 crashes → 2 sleeps. First escalates from MIN=1 to MIN*2=2, second resets to MIN=1.
    assert sleeps == [2.0, 1.0]


def test_shutdown_flag_stops_restart(monkeypatch):
    """A SIGTERM mid-wait must cause the supervisor to exit without another restart."""
    monkeypatch.setattr(run_forever, "MIN_BACKOFF_S", 0.0)

    # Mock _run_once to return crash; _sleep_interruptibly sets shutdown.
    def crash_and_signal(extra, child_handle, config):
        # Simulate SIGTERM by flipping shutdown flag between child exit and sleep
        return 1

    def sleep_flips_flag(seconds, shutdown):
        shutdown["flag"] = True

    with patch.object(run_forever, "_run_once", side_effect=crash_and_signal), \
         patch.object(run_forever, "_sleep_interruptibly", side_effect=sleep_flips_flag), \
         patch.object(run_forever, "_record_restart"), \
         patch.object(run_forever, "load_config", return_value={"data": {"db_path": ":memory:"}}):
        rc = run_forever.main()
    assert rc == 0


def test_record_restart_uses_timezone_aware_datetime(tmp_path):
    """_record_restart must store a timezone-aware ISO timestamp (not naive utcnow)."""
    from datetime import timezone
    import tempfile
    from src.data.database import Database

    db_path = str(tmp_path / "sup.db")
    db = Database(db_path)
    db.create_tables()
    db.close()

    run_forever._record_restart(db_path, count=1, reason="test")

    db2 = Database(db_path)
    db2.create_tables()
    raw = db2.get_state("supervisor_last_restart_iso")
    db2.close()

    assert raw is not None
    from datetime import datetime
    dt = datetime.fromisoformat(raw)
    assert dt.tzinfo is not None, (
        f"supervisor_last_restart_iso must be timezone-aware; got: {raw!r}"
    )


class TestDeadmanPing:
    """maybe_ping_deadman: external dead-man's-switch ping from the supervisor tick."""

    def test_noop_when_env_unset(self, monkeypatch):
        from scripts import _supervisor_common as sc

        monkeypatch.delenv("DEADMAN_PING_URL", raising=False)
        with patch("requests.get") as get:
            sc.maybe_ping_deadman({})
        get.assert_not_called()

    def test_pings_configured_url(self, monkeypatch):
        from scripts import _supervisor_common as sc

        monkeypatch.setenv("DEADMAN_PING_URL", "https://hc-ping.com/abc")
        state: dict = {}
        with patch("requests.get") as get:
            sc.maybe_ping_deadman(state)
        get.assert_called_once_with("https://hc-ping.com/abc", timeout=5)

    def test_throttles_to_interval(self, monkeypatch):
        from scripts import _supervisor_common as sc

        monkeypatch.setenv("DEADMAN_PING_URL", "https://hc-ping.com/abc")
        state: dict = {}
        with patch("requests.get") as get:
            sc.maybe_ping_deadman(state)  # fires
            sc.maybe_ping_deadman(state)  # throttled
            sc.maybe_ping_deadman(state)  # throttled
        assert get.call_count == 1
        # Simulate the interval elapsing; next call fires again.
        state["last_deadman_ping"] -= sc.DEADMAN_PING_INTERVAL_S + 1
        with patch("requests.get") as get2:
            sc.maybe_ping_deadman(state)
        get2.assert_called_once()

    def test_request_failure_never_raises(self, monkeypatch):
        from scripts import _supervisor_common as sc

        monkeypatch.setenv("DEADMAN_PING_URL", "https://hc-ping.com/abc")
        with patch("requests.get", side_effect=OSError("network down")):
            sc.maybe_ping_deadman({})  # must not raise
