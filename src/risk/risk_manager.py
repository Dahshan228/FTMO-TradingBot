from __future__ import annotations

from datetime import datetime, timedelta


class RiskManager:
    """Stateful risk manager enforcing three independent trading halts:

    - Kill switch: cumulative P&L loss >= kill_switch_pct → halt permanently
      (only cleared by re-instantiation, NOT by reset_daily).
    - Daily loss limit: daily P&L loss >= daily_loss_limit_pct → halt until
      reset_daily() is called.
    - Circuit breaker: N stop-loss exits within a rolling window → block for
      2 hours. Cleared by reset_daily() or after the cooldown expires.
    """

    _CB_COOLDOWN_HOURS = 2

    def __init__(
        self,
        circuit_breaker_count: int,
        circuit_breaker_window_min: int,
        kill_switch_pct: float,
        daily_loss_limit_pct: float,
    ) -> None:
        self._cb_count = circuit_breaker_count
        self._cb_window = timedelta(minutes=circuit_breaker_window_min)
        self._kill_switch_pct = kill_switch_pct
        self._daily_loss_limit_pct = daily_loss_limit_pct

        self._stop_loss_times: list[datetime] = []
        self._cumulative_pnl: float = 0.0
        self._daily_pnl: float = 0.0
        self._circuit_breaker_until: datetime | None = None

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def can_trade(self, current_time: datetime) -> tuple[bool, str]:
        """Return (allowed, reason).

        reason is "" when trading is allowed, otherwise one of:
        "kill_switch", "daily_loss", "circuit_breaker".

        Check order: kill_switch → daily_loss_limit → circuit_breaker.
        """
        # 1. Kill switch — permanent until re-instantiation
        if self._cumulative_pnl <= -abs(self._kill_switch_pct):
            return False, "kill_switch"

        # 2. Daily loss limit
        if self._daily_pnl <= -abs(self._daily_loss_limit_pct):
            return False, "daily_loss"

        # 3. Circuit breaker
        if self._is_circuit_breaker_active(current_time):
            return False, "circuit_breaker"

        return True, ""

    def record_exit(self, pnl: float, exit_reason: str, exit_time: datetime) -> None:
        """Update internal state after a trade exit.

        Only "stop_loss" exit_reason counts toward the circuit breaker.
        """
        self._cumulative_pnl += pnl
        self._daily_pnl += pnl

        if exit_reason == "stop_loss":
            self._stop_loss_times.append(exit_time)

    def reset_daily(self) -> None:
        """Reset daily state.

        Resets: daily P&L, stop-loss timestamps, circuit breaker cooldown.
        Does NOT reset cumulative P&L (kill switch is unaffected).
        """
        self._daily_pnl = 0.0
        self._stop_loss_times = []
        self._circuit_breaker_until = None

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _is_circuit_breaker_active(self, current_time: datetime) -> bool:
        """Return True if the circuit breaker is currently blocking trading.

        Logic:
        1. If a cooldown is already active and hasn't expired, return True.
        2. Otherwise count stop-loss exits within the rolling window. If the
           count reaches the threshold, activate a new 2-hour cooldown and
           return True.
        """
        # Step 1: existing cooldown still running
        if self._circuit_breaker_until is not None:
            if current_time < self._circuit_breaker_until:
                return True
            # cooldown expired — clear it
            self._circuit_breaker_until = None

        # Step 2: check rolling window
        window_start = current_time - self._cb_window
        recent = [t for t in self._stop_loss_times if t >= window_start]
        if len(recent) >= self._cb_count:
            self._circuit_breaker_until = current_time + timedelta(hours=self._CB_COOLDOWN_HOURS)
            return True

        return False
