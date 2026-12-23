from __future__ import annotations

"""FTMO compliance overlay.

FTMO Swing rules (verified against FTMO Academy 2026 — same loss limits as
Standard; Swing only adds weekend/news holding):
- Max daily loss: daily floor = (account BALANCE at 00:00 CE(S)T)
  - daily_loss_pct (5%, or 3% on some accounts) of the INITIAL capital. It is
  a FIXED dollar amount off the initial balance, NOT a percentage of the (possibly higher) day-start balance.
  Measured against live equity (floating P/L + commissions + swaps count).
- Max overall loss: 10% from initial balance (static; never updates).
- Consistency rule: no single trading day's profit can exceed 50% of
  total challenge profit (warn-only — only enforced at payout).

Baseline reset cadence: 00:00 Europe/Prague (midnight CE(S)T) daily incl.
weekends, capturing broker.get_account().balance at that moment as the new
day-start reference. The reset job is wired in the runners/live_loop; this
module implements the pure-logic gates and the state holder.

Corrected 2026-06-02 (was: 5% of max(prev-day equity, initial), reset 17:00
Prague on equity) — the old form was permissive vs FTMO when in profit.
"""

import json
import logging
from dataclasses import dataclass, field
from datetime import datetime, timezone

logger = logging.getLogger(__name__)


@dataclass
class FTMOCompliance:
    initial_balance: float
    profit_target_pct: float          # 0.10 phase 1, 0.05 phase 2, 0 funded
    daily_loss_pct: float = 0.05
    overall_loss_pct: float = 0.10

    _day_start_balance: float | None = field(default=None, init=False)

    def __post_init__(self) -> None:
        # "5" typed for "0.05" would put the floor below zero and silently
        # switch the daily gate off.
        if not 0 < self.daily_loss_pct <= self.overall_loss_pct < 1:
            raise ValueError(
                f"daily_loss_pct={self.daily_loss_pct} must be a fraction above 0 "
                f"and at most overall_loss_pct={self.overall_loss_pct} (5% is 0.05)"
            )

    @property
    def daily_loss_baseline(self) -> float:
        """Day-start reference = account BALANCE captured at 00:00 CE(S)T.

        FTMO references the actual day-start balance (which can be BELOW the
        initial balance after a losing day) — it does NOT clamp to initial.
        Falls back to ``initial_balance`` only when no reset has run yet.
        """
        if self._day_start_balance is None:
            return self.initial_balance
        return self._day_start_balance

    def update_daily_baseline(self, day_start_balance: float) -> None:
        """Capture the account balance at the 00:00 CE(S)T daily reset.

        FTMO's daily-loss reference is the BALANCE (realized only) at the start
        of the FTMO day, not equity. The live reset job passes
        ``broker.get_account().balance``.
        """
        self._day_start_balance = day_start_balance

    def check_daily_limit(self, equity: float) -> bool:
        """True = OK to keep trading; False = daily-loss limit hit (or within 1 cent of it).

        FTMO Swing daily floor = day-start balance - 5% of the INITIAL capital
        (a FIXED dollar amount), measured against live equity (floating P/L,
        commissions and swaps all count). The 1-cent buffer trips the gate
        slightly early so float noise never allows a trade at the exact floor —
        FTMO counts equity AT the floor as a violation.
        """
        floor = self.daily_loss_baseline - self.daily_loss_pct * self.initial_balance
        return equity > floor + 0.01

    def check_overall_limit(self, equity: float) -> bool:
        """True = OK; False = overall-loss limit hit (or within 1 cent of it).

        Mirrors check_daily_limit's 1-cent buffer. Equity exactly AT the
        floor counts as a FTMO violation, and float-comparison noise can
        leave a real-floor case looking equal-to-floor; biasing the gate
        defensively is strictly safer than letting a borderline tick pass.
        """
        floor = self.initial_balance * (1.0 - self.overall_loss_pct)
        return equity > floor + 0.01

    def check_consistency(self, today_pnl: float, total_profit: float) -> bool:
        """True = no violation; False = today's profit exceeds 50% of total.

        Vacuously true when total_profit <= 0 (no profit accumulated yet).
        Warn-only; never used to block trading.
        """
        if total_profit <= 0:
            return True
        return today_pnl <= 0.5 * total_profit

    def progress(self, equity: float) -> dict:
        """Risk-distance + target-progress metrics for the dashboard panel.

        Both daily and overall loss-distances use ``initial_balance`` as the
        denominator, because FTMO's limits are 5% / 10% **of the initial
        capital** (fixed dollar amounts). With initial-denominated distances,
        the identity ``drawdown_pct + headroom_pct == FTMO_limit_pct`` holds
        exactly at the day-start reference.
        """
        daily_floor = self.daily_loss_baseline - self.daily_loss_pct * self.initial_balance
        overall_floor = self.initial_balance * (1.0 - self.overall_loss_pct)
        target_dollars = self.initial_balance * self.profit_target_pct
        return {
            "equity": equity,
            "daily_loss_baseline": self.daily_loss_baseline,
            "daily_loss_floor": daily_floor,
            "overall_loss_floor": overall_floor,
            "distance_to_daily_loss_pct": (
                (equity - daily_floor) / self.initial_balance
                if self.initial_balance else 0.0
            ),
            "distance_to_overall_loss_pct": (
                (equity - overall_floor) / self.initial_balance
                if self.initial_balance else 0.0
            ),
            "profit_to_target_pct": (
                (equity - self.initial_balance) / target_dollars if target_dollars else 0.0
            ),
        }

    @classmethod
    def from_store(
        cls,
        initial_balance: float,
        profit_target_pct: float,
        store: "FTMOStateStore",
        daily_loss_pct: float = 0.05,
        overall_loss_pct: float = 0.10,
        max_age_hours: float = 26.0,
    ) -> "FTMOCompliance":
        """Rehydrate an FTMOCompliance instance from a persisted store.

        The prev_day_close_equity is loaded from the store so that the daily
        loss baseline is restored correctly across process restarts.

        ``max_age_hours`` guards against a multi-day outage rehydrating a
        stale day-start balance as today's floor. If the persisted row's
        age exceeds the threshold, the baseline falls back to
        ``initial_balance`` and a warning is logged. The default of 26
        hours leaves a 2-hour margin past the 00:00 Europe/Prague daily
        reset cadence to absorb cron jitter on a healthy system.
        """
        fc = cls(
            initial_balance=initial_balance,
            profit_target_pct=profit_target_pct,
            daily_loss_pct=daily_loss_pct,
            overall_loss_pct=overall_loss_pct,
        )
        prev_close, age_seconds = store.load_prev_day_close_with_age()
        if prev_close is None:
            return fc
        # If we can't determine age (None), trust the value rather than
        # discard it — older stores didn't carry timestamps and we don't
        # want a schema migration to silently widen the daily floor.
        if age_seconds is not None and age_seconds > max_age_hours * 3600:
            logger.warning(
                "FTMOCompliance.from_store: ignoring stale prev_day_close "
                "(age %.1fh > %.1fh) for provider=%r — falling back to "
                "initial_balance=%s as daily-loss baseline",
                age_seconds / 3600.0,
                max_age_hours,
                getattr(store, "_provider", "?"),
                initial_balance,
            )
            return fc
        fc._day_start_balance = prev_close
        return fc


class FTMOStateStore:
    """Persist and retrieve FTMO compliance state in the ``ftmo_state`` SQLite table.

    All rows are scoped by ``provider`` so that multiple broker adapters can
    share the same database without leaking state across accounts.
    """

    def __init__(self, db: "Database", provider: str = "mt5") -> None:  # type: ignore[name-defined]
        self._db = db
        self._provider = provider

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _set(self, key: str, value: str) -> None:
        with self._db.write_lock, self._db.get_connection() as conn:
            conn.execute(
                "INSERT INTO ftmo_state (provider, key, value, updated_at) "
                "VALUES (?, ?, ?, ?) "
                "ON CONFLICT(provider, key) DO UPDATE SET "
                "value = excluded.value, updated_at = excluded.updated_at",
                (self._provider, key, value, datetime.now(timezone.utc).isoformat()),
            )
            conn.commit()

    def _get(self, key: str) -> str | None:
        with self._db.get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute(
                "SELECT value FROM ftmo_state WHERE provider = ? AND key = ?",
                (self._provider, key),
            )
            row = cursor.fetchone()
            return row[0] if row else None

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def save_prev_day_close(self, equity: float) -> None:
        """Persist the previous-day closing equity used as the daily loss baseline."""
        self._set("prev_day_close_equity", str(equity))

    def load_prev_day_close(self) -> float | None:
        """Return the persisted previous-day closing equity, or None if unset."""
        v = self._get("prev_day_close_equity")
        return float(v) if v is not None else None

    def load_prev_day_close_with_age(self) -> tuple[float | None, float | None]:
        """Return (equity, age_seconds_since_update). Either field may be None.

        Used by BTC/forex bots to detect stale baselines: if the equity bot
        is delayed past its 00:00 Prague reset, BTC's 00:01 read would
        otherwise grab yesterday's number and gate against the wrong floor
        (audit H4). Comparing age against the expected reset window lets the
        caller retry or fall back deliberately rather than silently.
        """
        with self._db.get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute(
                "SELECT value, updated_at FROM ftmo_state "
                "WHERE provider = ? AND key = ?",
                (self._provider, "prev_day_close_equity"),
            )
            row = cursor.fetchone()
        if row is None or row[0] is None:
            return None, None
        try:
            equity = float(row[0])
        except (TypeError, ValueError):
            return None, None
        updated_at_iso = row[1]
        if not updated_at_iso:
            return equity, None
        try:
            updated_at = datetime.fromisoformat(updated_at_iso)
        except (TypeError, ValueError):
            return equity, None
        if updated_at.tzinfo is None:
            updated_at = updated_at.replace(tzinfo=timezone.utc)
        age = (datetime.now(timezone.utc) - updated_at).total_seconds()
        return equity, age

    def save_daily_pnl_history(self, history: list[tuple[str, float]]) -> None:
        """Persist daily PnL history as a JSON-encoded list of (date, pnl) tuples."""
        self._set("daily_pnl_history", json.dumps(history))

    def load_daily_pnl_history(self) -> list[tuple[str, float]]:
        """Return the persisted daily PnL history, or an empty list if unset."""
        v = self._get("daily_pnl_history")
        if not v:
            return []
        return [tuple(item) for item in json.loads(v)]  # type: ignore[return-value]
