from __future__ import annotations

from datetime import datetime, timedelta


class RiskManager:
    """Stateful risk manager enforcing three independent trading halts:

    - Kill switch: peak-relative drawdown (realized equity) >= kill_switch_pct
      → halt permanently (only cleared by re-instantiation).
      Peak is tracked on realized P&L only (``_peak_cumulative_pnl``); unrealized
      spikes are deliberately excluded to avoid falsely ratcheting the peak on
      fast intraday moves that immediately retrace.
    - Daily loss limit: (realized + unrealized) daily loss >= daily_loss_limit_pct
      → halt until reset_daily() is called.
    - Circuit breaker: N stop-loss exits within a rolling window → block for
      2 hours. Cleared by reset_daily() or after the cooldown expires.

    Unrealized P&L is tracked via ``update_unrealized(pnl_fraction)`` — the live
    loop calls this each bar so an intraday drawdown on an open position trips
    the limits before the stop fires. Realized P&L comes from ``record_exit``.
    """

    _CB_COOLDOWN_HOURS = 2

    def __init__(
        self,
        circuit_breaker_count: int,
        circuit_breaker_window_min: int,
        kill_switch_pct: float,
        daily_loss_limit_pct: float,
    ) -> None:
        # Catch unit-mistake migrations early. The fractions are compared
        # against (cumulative_pnl + unrealized_pnl) which is also a fraction,
        # so a stray 6.0 (i.e. percent-points) makes the kill switch
        # effectively infinite — silently disabling the FTMO outer ring.
        if kill_switch_pct >= 1.0 or daily_loss_limit_pct >= 1.0:
            raise ValueError(
                f"RiskManager pct values must be fractions in [0, 1); "
                f"got kill_switch_pct={kill_switch_pct}, "
                f"daily_loss_limit_pct={daily_loss_limit_pct}"
            )
        self._cb_count = circuit_breaker_count
        self._cb_window = timedelta(minutes=circuit_breaker_window_min)
        self._kill_switch_pct = kill_switch_pct
        self._daily_loss_limit_pct = daily_loss_limit_pct

        self._stop_loss_times: list[datetime] = []
        self._cumulative_pnl: float = 0.0
        self._peak_cumulative_pnl: float = 0.0
        self._daily_pnl: float = 0.0
        self._unrealized_pnl: float = 0.0
        self._circuit_breaker_until: datetime | None = None

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def can_trade(self, current_time: datetime) -> tuple[bool, str]:
        """Return (allowed, reason).

        reason is "" when trading is allowed, otherwise one of:
        "kill_switch", "daily_loss", "circuit_breaker".

        Check order: kill_switch → daily_loss_limit → circuit_breaker. Both
        kill-switch and daily-loss include ``_unrealized_pnl`` so intraday
        drawdown on an open position trips limits before the stop fires.

        Kill switch uses peak-relative drawdown: the threshold is measured from
        the highest realized cumulative P&L seen since instantiation, not from
        inception. This prevents a bot that earned +8% from absorbing -14% of
        drawdown before halting at -6% net. The peak is tracked on realized P&L
        only — unrealized spikes are excluded to avoid ratcheting the peak on
        fast moves that immediately retrace.
        """
        # 1. Kill switch — permanent until re-instantiation
        # Drawdown is measured from peak realized P&L (not from inception).
        # Unrealized is included in the drawdown numerator so intraday losses
        # trip the switch before the stop fires, but NOT included in the peak
        # denominator to avoid false peak ratchets on transient spikes.
        drawdown = (self._cumulative_pnl + self._unrealized_pnl) - self._peak_cumulative_pnl
        if drawdown <= -abs(self._kill_switch_pct):
            return False, "kill_switch"

        # 2. Daily loss limit
        if (self._daily_pnl + self._unrealized_pnl) <= -abs(self._daily_loss_limit_pct):
            return False, "daily_loss"

        # 3. Circuit breaker
        if self._is_circuit_breaker_active(current_time):
            return False, "circuit_breaker"

        return True, ""

    # Reasons that count as a "stop-out" for the rolling-window circuit
    # breaker. ``stop_loss`` is the engine-driven exit; ``broker_stop_loss``
    # is the broker-fired SL fill (MT5 fires attached stops autonomously,
    # the close handler in live_loop maps to this reason). Both must count
    # — the breaker exists to halt the bot after a streak of stop-outs
    # regardless of which side detected the level cross.
    _STOP_OUT_REASONS = frozenset({"stop_loss", "broker_stop_loss"})

    def record_exit(self, pnl: float, exit_reason: str, exit_time: datetime) -> None:
        """Update internal state after a trade exit.

        Only stop-out reasons (``stop_loss`` / ``broker_stop_loss``) count
        toward the circuit breaker. Unrealized P&L is cleared — the position
        that produced it is gone, and the live loop resets it to 0 anyway
        once engine.position is None.

        The peak realized P&L is updated here (realized-only) so that transient
        intraday unrealized spikes do not falsely ratchet the kill-switch peak.
        """
        self._cumulative_pnl += pnl
        self._peak_cumulative_pnl = max(self._peak_cumulative_pnl, self._cumulative_pnl)
        self._daily_pnl += pnl
        self._unrealized_pnl = 0.0

        if exit_reason in self._STOP_OUT_REASONS:
            self._stop_loss_times.append(exit_time)

    def peak_drawdown(self) -> float:
        """Return current peak-relative drawdown as a signed fraction (<= 0).

        Defined as ``(cumulative_pnl + unrealized_pnl) - peak_cumulative_pnl``.
        A value of -0.06 means the account is 6% below its realized peak.
        Returns 0.0 when the account is at or above peak.
        Exposed for dashboard/metrics use.
        """
        return (self._cumulative_pnl + self._unrealized_pnl) - self._peak_cumulative_pnl

    def reset_peak_to_current(self) -> None:
        """Ratchet the peak DOWN to current cumulative P&L.

        Standard high-water-mark behavior only ratchets peak UP. After a
        kill-switch trip, cumulative may sit deep below peak — and the
        peak-relative drawdown stays at-or-near the kill threshold. The
        very first realized or unrealized loss after a manual resume
        re-trips the kill, which surprises the operator who expected the
        manual resume to "reset" the kill-switch baseline.

        This method explicitly accepts the current loss as the new
        baseline. It does NOT clear ``_cumulative_pnl`` itself — the
        realized P&L history is preserved. It only resets the peak so
        the kill-switch headroom is fresh.

        Intended to be called from an operator-initiated control command
        AFTER a kill-switch trip, never automatically.
        """
        self._peak_cumulative_pnl = self._cumulative_pnl

    def update_unrealized(self, pnl_fraction: float) -> None:
        """Set current unrealized P&L as account-weighted fraction.

        Called each bar by the live loop with
        ``raw_pnl * position_size`` so the kill-switch and daily-loss checks
        see the intraday drawdown of any open position. Reset to 0 when the
        position is flat.
        """
        self._unrealized_pnl = pnl_fraction

    def reset_daily(self) -> None:
        """Reset daily state.

        Resets: daily P&L, stop-loss timestamps, circuit breaker cooldown.
        Does NOT reset cumulative P&L (kill switch is unaffected) or
        unrealized P&L (driven by position state, cleared separately).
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
