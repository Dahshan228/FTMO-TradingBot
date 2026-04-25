from __future__ import annotations

"""State persistence — save/restore engine state across restarts via SQLite."""

import json
import logging
from datetime import datetime
from typing import Any

from src.data.database import Database
from src.execution.engine import Position
from src.execution.stops import StopState

logger = logging.getLogger(__name__)


class StateManager:
    """Persists engine state (position, risk, timing) to SQLite."""

    def __init__(self, db: Database) -> None:
        self._db = db

    def set_state(self, key: str, value: str) -> None:
        """Write an arbitrary key-value pair to the state table."""
        self._db.set_state(key, value)

    def set_state_many(self, items: dict[str, str]) -> None:
        """Batch-write multiple key-value pairs in one transaction.

        Heartbeat-style writers should prefer this over many set_state calls
        because each individual call commits its own transaction; on a busy
        SQLite WAL the per-call commit serializes against other writers
        (websocket bar handler, control bus). Batching ~20 keys cuts the
        write-lock contention window proportionally.
        """
        self._db.set_state_many(items)

    def get_state(self, key: str) -> str | None:
        """Read an arbitrary key-value pair from the state table."""
        return self._db.get_state(key)

    def save_position(self, position: Position | None) -> None:
        if position is None:
            self._db.set_state("open_position", "")
            return
        data = {
            "side": position.side,
            "entry_price": position.entry_price,
            "entry_bar": position.entry_bar,
            "entry_time": position.entry_time.isoformat(),
            "size": position.size,
            "qty": position.qty,
            "stop_state": {
                "side": position.stop_state.side,
                "entry_price": position.stop_state.entry_price,
                "entry_bar": position.stop_state.entry_bar,
                "stop_loss_price": position.stop_state.stop_loss_price,
                "take_profit_price": position.stop_state.take_profit_price,
                "trailing_stop_pct": position.stop_state.trailing_stop_pct,
                "trailing_active": position.stop_state.trailing_active,
                "trailing_stop_price": position.stop_state.trailing_stop_price,
                "highest_price": position.stop_state.highest_price,
                "lowest_price": position.stop_state.lowest_price,
                "partial_profit_pct": position.stop_state.partial_profit_pct,
                "partial_profit_threshold": position.stop_state.partial_profit_threshold,
                "partial_taken": position.stop_state.partial_taken,
                "time_stop_bars": position.stop_state.time_stop_bars,
            },
        }
        self._db.set_state("open_position", json.dumps(data))

    def load_position(self) -> Position | None:
        raw = self._db.get_state("open_position")
        if not raw:
            return None
        try:
            data = json.loads(raw)
        except json.JSONDecodeError:
            logger.warning("Corrupt position state in DB, returning None")
            return None

        ss = data["stop_state"]
        stop_state = StopState(
            side=ss["side"],
            entry_price=ss["entry_price"],
            entry_bar=ss["entry_bar"],
            stop_loss_price=ss["stop_loss_price"],
            take_profit_price=ss["take_profit_price"],
            trailing_stop_pct=ss["trailing_stop_pct"],
            trailing_active=ss["trailing_active"],
            trailing_stop_price=ss["trailing_stop_price"],
            highest_price=ss["highest_price"],
            lowest_price=ss["lowest_price"],
            partial_profit_pct=ss["partial_profit_pct"],
            partial_profit_threshold=ss["partial_profit_threshold"],
            partial_taken=ss["partial_taken"],
            time_stop_bars=ss["time_stop_bars"],
        )
        return Position(
            side=data["side"],
            entry_price=data["entry_price"],
            entry_bar=data["entry_bar"],
            entry_time=datetime.fromisoformat(data["entry_time"]),
            size=data["size"],
            qty=int(data.get("qty", 0)),
            stop_state=stop_state,
        )

    def save_risk_state(
        self,
        cumulative_pnl: float,
        daily_pnl: float,
        unrealized_pnl: float = 0.0,
        peak_cumulative_pnl: float = 0.0,
    ) -> None:
        """Persist realized and unrealized risk state atomically.

        ``unrealized_pnl`` and ``peak_cumulative_pnl`` default to 0.0 so that
        existing callers that only pass ``cumulative_pnl`` and ``daily_pnl``
        continue to work without modification. live_loop.py should be updated
        to pass all four values for full crash-recovery correctness.
        """
        # Atomic so a crash mid-batch can't restore mixed state.
        self._db.set_state_many({
            "risk_cumulative_pnl": str(cumulative_pnl),
            "risk_daily_pnl": str(daily_pnl),
            "risk_unrealized_pnl": str(unrealized_pnl),
            "risk_peak_cumulative_pnl": str(peak_cumulative_pnl),
        })

    def load_risk_state(self) -> tuple[float, float, float, float]:
        """Load persisted risk state.

        Returns ``(cumulative_pnl, daily_pnl, unrealized_pnl, peak_cumulative_pnl)``.
        Missing keys default to 0.0 for backwards compatibility with databases
        written before these fields were added.
        """
        cum_raw = self._db.get_state("risk_cumulative_pnl")
        daily_raw = self._db.get_state("risk_daily_pnl")
        unreal_raw = self._db.get_state("risk_unrealized_pnl")
        peak_raw = self._db.get_state("risk_peak_cumulative_pnl")
        cum = float(cum_raw) if cum_raw else 0.0
        daily = float(daily_raw) if daily_raw else 0.0
        unreal = float(unreal_raw) if unreal_raw else 0.0
        peak = float(peak_raw) if peak_raw else 0.0
        return cum, daily, unreal, peak

    def save_last_trade_time(self, timestamp: datetime | None) -> None:
        if timestamp is None:
            self._db.set_state("last_trade_time", "")
            return
        self._db.set_state("last_trade_time", timestamp.isoformat())

    def load_last_trade_time(self) -> datetime | None:
        raw = self._db.get_state("last_trade_time")
        if not raw:
            return None
        try:
            return datetime.fromisoformat(raw)
        except ValueError:
            logger.warning(f"Corrupt last_trade_time in DB: {raw}")
            return None

    def save_bar_count(self, bar_count: int) -> None:
        self._db.set_state("bar_count", str(bar_count))

    def load_bar_count(self) -> int:
        raw = self._db.get_state("bar_count")
        if not raw:
            return 0
        try:
            return int(raw)
        except ValueError:
            logger.warning(f"Corrupt bar_count in DB: {raw}")
            return 0

    def save_last_trade_bar(self, last_trade_bar: int) -> None:
        """Persist the bar index of the last exit for cooldown continuity.

        The engine's cooldown check compares bar distance. last_trade_time
        already survives restart; without last_trade_bar, bars_elapsed resets
        to a large value after reboot and a fresh entry can fire immediately
        even though only minutes have passed since the last exit. The
        minutes-based cooldown covers most cases but doesn't protect against
        a clock-slew reboot where bar_count lags wall-clock time.
        """
        self._db.set_state("last_trade_bar", str(last_trade_bar))

    def load_last_trade_bar(self) -> int:
        raw = self._db.get_state("last_trade_bar")
        if not raw:
            return -999999  # matches ExecutionEngine's "never traded" sentinel
        try:
            return int(raw)
        except ValueError:
            logger.warning(f"Corrupt last_trade_bar in DB: {raw}")
            return -999999

    def save_halt_flags(
        self,
        *,
        paused: bool,
        killed: bool,
        fetch_circuit_tripped: bool,
        manual_pause: bool = False,
    ) -> None:
        """Persist the binary halt flags driven by the live loop.

        Without this, a restart during a data outage clears the in-memory
        pause flag and the loop starts trading again on whatever the fetcher
        serves — possibly zeroed signals/ATR. Rehydrating the flags on
        startup keeps a halt durable until an operator explicitly resumes.

        ``manual_pause`` is a sub-flag of ``paused``: it records that the pause
        came from a dashboard/operator command, not from a daily-loss trip.
        Without it, the daily reset can't tell the difference and either leaves
        manual pauses stuck forever or clears them unintentionally.
        """
        self._db.set_state_many({
            "halt_paused": "1" if paused else "0",
            "halt_killed": "1" if killed else "0",
            "halt_fetch_circuit": "1" if fetch_circuit_tripped else "0",
            "halt_manual_pause": "1" if manual_pause else "0",
        })

    def load_halt_flags(self) -> tuple[bool, bool, bool, bool]:
        """Load (paused, killed, fetch_circuit_tripped, manual_pause). Missing → False."""
        def _get(key: str) -> bool:
            raw = self._db.get_state(key)
            return raw == "1"
        return (
            _get("halt_paused"),
            _get("halt_killed"),
            _get("halt_fetch_circuit"),
            _get("halt_manual_pause"),
        )

    def save_circuit_breaker(self, stop_loss_times: list[datetime],
                             cooldown_until: datetime | None) -> None:
        times_iso = [t.isoformat() for t in stop_loss_times]
        self._db.set_state_many({
            "cb_stop_loss_times": json.dumps(times_iso),
            "cb_cooldown_until": cooldown_until.isoformat() if cooldown_until else "",
        })

    def load_circuit_breaker(self) -> tuple[list[datetime], datetime | None]:
        raw_times = self._db.get_state("cb_stop_loss_times")
        raw_cd = self._db.get_state("cb_cooldown_until")
        times: list[datetime] = []
        if raw_times:
            try:
                times = [datetime.fromisoformat(t) for t in json.loads(raw_times)]
            except (json.JSONDecodeError, ValueError):
                logger.warning("Corrupt cb_stop_loss_times in DB, returning empty")
        cooldown: datetime | None = None
        if raw_cd:
            try:
                cooldown = datetime.fromisoformat(raw_cd)
            except ValueError:
                logger.warning("Corrupt cb_cooldown_until in DB, returning None")
        return times, cooldown
