"""Hybrid hours: entries gated to NYSE cash session, stops fire 23/5.
FTMO gate enforcement: daily-limit pauses, overall-limit kills."""
from __future__ import annotations

from unittest.mock import MagicMock


def test_off_cash_session_skips_signal_eval_but_runs_stops():
    from src.broker.live_loop import LiveTradingLoop

    loop = MagicMock(spec=LiveTradingLoop)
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
