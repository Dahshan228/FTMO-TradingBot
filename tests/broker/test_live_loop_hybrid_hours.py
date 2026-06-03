"""Hybrid hours: entries gated to NYSE cash session, stops fire 23/5.
FTMO gate enforcement: daily-limit pauses, overall-limit kills."""
from __future__ import annotations

from unittest.mock import MagicMock, call


def _stub_decision_lock(loop):
    """Attach a context-manager-capable lock stub. MagicMock(spec=) doesn't
    surface instance attributes set in __init__ so _decision_lock is missing
    by default; the production _on_bar wraps its body in `with self._decision_lock:`."""
    import threading
    loop._decision_lock = threading.RLock()


def test_off_cash_session_skips_signal_eval_but_runs_stops():
    from src.broker.live_loop import LiveTradingLoop

    loop = MagicMock(spec=LiveTradingLoop)
    _stub_decision_lock(loop)
    # 22:00 ET on a weekday -- CFD open, NYSE closed
    loop._is_cfd_session_open = MagicMock(return_value=True)
    loop._is_cash_session_open = MagicMock(return_value=False)
    loop._update_mtm_and_stops = MagicMock()
    loop._evaluate_signal_and_decide = MagicMock()

    LiveTradingLoop._on_bar(loop, bar=MagicMock())

    loop._update_mtm_and_stops.assert_called_once()
    loop._evaluate_signal_and_decide.assert_not_called()


def test_cfd_closed_skips_everything():
    from src.broker.live_loop import LiveTradingLoop

    loop = MagicMock(spec=LiveTradingLoop)
    loop._is_cfd_session_open = MagicMock(return_value=False)
    loop._is_cash_session_open = MagicMock(return_value=False)
    loop._update_mtm_and_stops = MagicMock()
    loop._evaluate_signal_and_decide = MagicMock()

    LiveTradingLoop._on_bar(loop, bar=MagicMock())

    loop._update_mtm_and_stops.assert_not_called()
    loop._evaluate_signal_and_decide.assert_not_called()


def test_cash_session_runs_both():
    from src.broker.live_loop import LiveTradingLoop

    loop = MagicMock(spec=LiveTradingLoop)
    _stub_decision_lock(loop)
    loop._is_cfd_session_open = MagicMock(return_value=True)
    loop._is_cash_session_open = MagicMock(return_value=True)
    loop._update_mtm_and_stops = MagicMock()
    loop._evaluate_signal_and_decide = MagicMock()

    LiveTradingLoop._on_bar(loop, bar=MagicMock())

    loop._update_mtm_and_stops.assert_called_once()
    loop._evaluate_signal_and_decide.assert_called_once()


def test_ftmo_daily_limit_pauses_loop():
    """When FTMOCompliance.check_daily_limit returns False, loop pauses."""
    from src.broker.live_loop import LiveTradingLoop

    loop = MagicMock(spec=LiveTradingLoop)
    loop._ftmo_compliance = MagicMock()
    loop._ftmo_compliance.check_daily_limit.return_value = False
    loop._ftmo_compliance.check_overall_limit.return_value = True
    loop._ftmo_compliance.daily_loss_baseline = 100_000.0
    loop._ftmo_compliance.initial_balance = 100_000.0
    loop._ftmo_compliance.daily_loss_pct = 0.05
    loop.broker = MagicMock()
    loop.broker.get_account.return_value = MagicMock(equity=94_000.0)
    loop._set_paused = MagicMock()
    loop._set_killed = MagicMock()
    loop._notifier = MagicMock()

    LiveTradingLoop._enforce_ftmo_gates(loop)

    loop._set_paused.assert_called_once()
    loop._set_killed.assert_not_called()


def test_ftmo_overall_limit_kills_loop():
    """When FTMOCompliance.check_overall_limit returns False, kill switch fires."""
    from src.broker.live_loop import LiveTradingLoop

    loop = MagicMock(spec=LiveTradingLoop)
    loop._ftmo_compliance = MagicMock()
    loop._ftmo_compliance.check_daily_limit.return_value = True  # not relevant
    loop._ftmo_compliance.check_overall_limit.return_value = False
    loop._ftmo_compliance.initial_balance = 100_000.0
    loop.broker = MagicMock()
    loop.broker.get_account.return_value = MagicMock(equity=89_000.0)
    loop._set_paused = MagicMock()
    loop._set_killed = MagicMock()
    loop._notifier = MagicMock()

    LiveTradingLoop._enforce_ftmo_gates(loop)

    loop._set_killed.assert_called_once()


def test_ftmo_gates_noop_when_compliance_is_none():
    """No FTMOCompliance => Alpaca path => no gate check, no pause/kill."""
    from src.broker.live_loop import LiveTradingLoop

    loop = MagicMock(spec=LiveTradingLoop)
    loop._ftmo_compliance = None
    loop._set_paused = MagicMock()
    loop._set_killed = MagicMock()

    LiveTradingLoop._enforce_ftmo_gates(loop)

    loop._set_paused.assert_not_called()
    loop._set_killed.assert_not_called()


def test_ftmo_gate_fails_closed_after_3_consecutive_equity_fetch_failures():
    """Equity bot must mirror BTC/forex: after N consecutive get_account()
    exceptions we can't confirm the FTMO floor, so fail-closed by pausing.
    Previous behavior (warn + return) was fail-OPEN — equity kept accepting
    entries believing the floor was intact."""
    from src.broker.live_loop import LiveTradingLoop

    loop = MagicMock(spec=LiveTradingLoop)
    loop._ftmo_compliance = MagicMock()
    loop._ftmo_compliance.initial_balance = 100_000.0
    loop.broker = MagicMock()
    loop.broker.get_account.side_effect = RuntimeError("MT5 disconnected")
    loop._set_paused = MagicMock()
    loop._set_killed = MagicMock()
    loop._notifier = MagicMock()
    loop._ftmo_consecutive_fetch_failures = 0
    loop._FTMO_FETCH_FAIL_LIMIT = 3

    # First two failures should NOT pause (tolerate brief blips)
    LiveTradingLoop._enforce_ftmo_gates(loop)
    LiveTradingLoop._enforce_ftmo_gates(loop)
    loop._set_paused.assert_not_called()
    loop._set_killed.assert_not_called()

    # Third consecutive failure must pause + alert
    LiveTradingLoop._enforce_ftmo_gates(loop)
    loop._set_paused.assert_called_once()
    loop._notifier.send_error.assert_called()
    # Counter should be at 3
    assert loop._ftmo_consecutive_fetch_failures == 3


def test_ftmo_gate_failure_counter_resets_on_successful_fetch():
    """Two failures in a row, then a success — counter should reset to 0
    so the next blip starts fresh, not on the cusp of halting."""
    from src.broker.live_loop import LiveTradingLoop

    loop = MagicMock(spec=LiveTradingLoop)
    loop._ftmo_compliance = MagicMock()
    loop._ftmo_compliance.check_daily_limit.return_value = True
    loop._ftmo_compliance.check_overall_limit.return_value = True
    loop._ftmo_compliance.initial_balance = 100_000.0
    loop.broker = MagicMock()
    # Two raises then a successful account fetch
    loop.broker.get_account.side_effect = [
        RuntimeError("blip 1"),
        RuntimeError("blip 2"),
        MagicMock(equity=100_500.0),
    ]
    loop._set_paused = MagicMock()
    loop._set_killed = MagicMock()
    loop._notifier = MagicMock()
    loop._ftmo_consecutive_fetch_failures = 0
    loop._FTMO_FETCH_FAIL_LIMIT = 3

    LiveTradingLoop._enforce_ftmo_gates(loop)
    LiveTradingLoop._enforce_ftmo_gates(loop)
    LiveTradingLoop._enforce_ftmo_gates(loop)

    # No halt; counter reset by the successful fetch
    loop._set_paused.assert_not_called()
    loop._set_killed.assert_not_called()
    assert loop._ftmo_consecutive_fetch_failures == 0


def test_daily_reset_does_not_clear_pause_when_mt5_provider():
    """When provider=mt5 and FTMO pause is active, NYSE _daily_reset must NOT
    clear _paused -- only the FTMO 17:00 Prague baseline reset should."""
    from src.broker.live_loop import LiveTradingLoop
    from datetime import date

    loop = MagicMock(spec=LiveTradingLoop)
    loop._config = {"broker": {"provider": "mt5"}}
    loop._ftmo_compliance = MagicMock()
    loop._paused = True
    loop._engine = MagicMock()
    loop._entries_today = 0
    loop._entries_today_date = date.today()
    loop._last_entry_signal_score = None
    loop._now = MagicMock(return_value=MagicMock(date=MagicMock(return_value=date.today())))
    loop._set_paused = MagicMock()  # should NOT be called with False

    LiveTradingLoop._daily_reset(loop)

    # Verify _set_paused was not called with False (pause stays)
    for call in loop._set_paused.call_args_list:
        args, kwargs = call
        assert not (len(args) > 0 and args[0] is False), (
            "_set_paused(False) was called — MT5 daily reset must not clear FTMO pause"
        )


def test_daily_reset_clears_pause_when_alpaca_provider():
    """Alpaca path: _daily_reset must still clear a daily-loss pause as before."""
    from src.broker.live_loop import LiveTradingLoop
    from datetime import date

    loop = MagicMock(spec=LiveTradingLoop)
    loop._config = {"broker": {"provider": "alpaca"}}
    loop._ftmo_compliance = None
    loop._paused = True
    loop._killed = False
    loop._fetch_circuit_tripped = False
    loop._manual_pause = False
    loop._engine = MagicMock()
    loop._entries_today = 0
    loop._entries_today_date = date.today()
    loop._last_entry_signal_score = None
    loop._now = MagicMock(return_value=MagicMock(date=MagicMock(return_value=date.today())))
    loop._save_halt_flags = MagicMock()

    LiveTradingLoop._daily_reset(loop)

    loop._save_halt_flags.assert_called_once()


# ---------------------------------------------------------------------------
# H1 — FTMO gates fire on every CFD bar (not only NYSE cash session)
# ---------------------------------------------------------------------------

def test_ftmo_gates_fire_during_off_cash_session():
    """FTMO daily/overall limits must be checked on every CFD bar, not only
    during NYSE cash session."""
    from src.broker.live_loop import LiveTradingLoop

    loop = MagicMock(spec=LiveTradingLoop)
    _stub_decision_lock(loop)
    loop._is_cfd_session_open = MagicMock(return_value=True)
    loop._is_cash_session_open = MagicMock(return_value=False)
    loop._update_mtm_and_stops = MagicMock()
    loop._enforce_ftmo_gates = MagicMock()
    loop._evaluate_signal_and_decide = MagicMock()

    LiveTradingLoop._on_bar(loop, bar=MagicMock())

    # _update_mtm_and_stops runs (which internally calls _enforce_ftmo_gates).
    # Signal eval is skipped because cash session is closed.
    loop._update_mtm_and_stops.assert_called_once()
    loop._evaluate_signal_and_decide.assert_not_called()


def test_update_mtm_and_stops_calls_ftmo_gates_first():
    """_update_mtm_and_stops must call _enforce_ftmo_gates before
    _check_mtm_kill_switch so FTMO trip path takes precedence."""
    from src.broker.live_loop import LiveTradingLoop

    call_order: list[str] = []

    loop = MagicMock(spec=LiveTradingLoop)
    bar = MagicMock()
    bar.close = 5500.0
    loop._update_unrealized_pnl = MagicMock(
        side_effect=lambda _: call_order.append("unrealized_pnl")
    )
    loop._enforce_ftmo_gates = MagicMock(
        side_effect=lambda: call_order.append("ftmo_gates")
    )
    loop._check_mtm_kill_switch = MagicMock(
        side_effect=lambda _: call_order.append("mtm_kill") or (False, None)
    )
    loop._maybe_push_sl_to_broker = MagicMock()
    loop._now = MagicMock()

    LiveTradingLoop._update_mtm_and_stops(loop, bar)

    assert loop._enforce_ftmo_gates.call_count == 1
    assert loop._check_mtm_kill_switch.call_count == 1
    # FTMO gate must run BEFORE MTM kill switch check.
    assert call_order.index("ftmo_gates") < call_order.index("mtm_kill")


def test_update_mtm_and_stops_persists_risk_state():
    """_update_mtm_and_stops must persist the updated unrealized P&L so a
    crash during off-NYSE hours rehydrates an accurate kill-switch reference.

    Without persistence, the in-memory ``rm._unrealized_pnl`` is recomputed
    23/5 by ``_update_unrealized_pnl`` for live MTM gating, but SQLite stays
    frozen at the value from the last NYSE-session bar — leaving an 18hr/day
    window where a restart reloads stale state until the next polled bar.
    """
    from src.broker.live_loop import LiveTradingLoop

    loop = MagicMock(spec=LiveTradingLoop)
    bar = MagicMock()
    bar.close = 5500.0
    loop._update_unrealized_pnl = MagicMock()
    loop._enforce_ftmo_gates = MagicMock()
    loop._check_mtm_kill_switch = MagicMock(return_value=(False, None))
    loop._maybe_push_sl_to_broker = MagicMock()
    loop._persist_risk_state = MagicMock()
    loop._now = MagicMock()

    LiveTradingLoop._update_mtm_and_stops(loop, bar)

    loop._persist_risk_state.assert_called_once()


# ---------------------------------------------------------------------------
# M1 — Bar-handler exception circuit breaker
# ---------------------------------------------------------------------------

def test_bar_handler_circuit_breaker_pauses_after_three_failures():
    """After 3 consecutive _on_stream_bar exceptions, the loop must auto-pause
    and send a Discord alert. The counter resets on success."""
    from src.broker.live_loop import LiveTradingLoop

    loop = MagicMock(spec=LiveTradingLoop)
    loop._consecutive_bar_exceptions = 0
    loop._notifier = MagicMock()
    loop._set_paused = MagicMock()
    # _on_stream_bar raises on every call.
    loop._on_stream_bar = MagicMock(side_effect=RuntimeError("boom"))

    bar = MagicMock()
    # First two failures — no pause yet.
    LiveTradingLoop._evaluate_signal_and_decide(loop, bar)
    assert loop._consecutive_bar_exceptions == 1
    loop._set_paused.assert_not_called()

    LiveTradingLoop._evaluate_signal_and_decide(loop, bar)
    assert loop._consecutive_bar_exceptions == 2
    loop._set_paused.assert_not_called()

    # Third consecutive failure — circuit trips.
    LiveTradingLoop._evaluate_signal_and_decide(loop, bar)
    assert loop._consecutive_bar_exceptions == 3
    loop._set_paused.assert_called_once_with(True)
    loop._notifier.send_error.assert_called_once()


def test_bar_handler_circuit_breaker_resets_on_success():
    """A successful bar handler call must reset the consecutive failure counter."""
    from src.broker.live_loop import LiveTradingLoop

    loop = MagicMock(spec=LiveTradingLoop)
    loop._consecutive_bar_exceptions = 2  # one away from tripping
    loop._notifier = MagicMock()
    loop._set_paused = MagicMock()
    loop._on_stream_bar = MagicMock()  # succeeds

    LiveTradingLoop._evaluate_signal_and_decide(loop, MagicMock())

    assert loop._consecutive_bar_exceptions == 0
    loop._set_paused.assert_not_called()
