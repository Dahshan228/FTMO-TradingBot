from __future__ import annotations

"""State persistence — save/restore engine state across restarts via SQLite."""

import dataclasses
import json
import logging
from datetime import datetime

from src.data.database import Database
from src.execution.engine import Position
from src.execution.stops import StopState

logger = logging.getLogger(__name__)


class StateManager:
    """Persists engine state (position, risk, timing) to SQLite.

    All reads and writes are scoped to ``provider`` so that an Alpaca paper
    session and an MT5 session can share the same database file without
    leaking state across providers.

    Position data is stored in the dedicated ``positions`` table (one active
    row per provider at most). All other state (risk PnL, halt flags, circuit
    breaker, trade timing) is stored in the ``state`` key-value table with
    provider-prefixed keys (e.g. ``"alpaca:risk_cumulative_pnl"``).
    """

    def __init__(self, db: Database, provider: str = "alpaca") -> None:
        self._db = db
        self._provider = provider
        self._migrate()

    # ------------------------------------------------------------------
    # Schema migration — idempotent, safe on fresh and existing DBs.
    # ------------------------------------------------------------------

    def _migrate(self) -> None:
        """Idempotent schema migrations. Adds columns missing from older DBs."""
        with self._db.get_connection() as conn:
            cursor = conn.cursor()

            # Ensure the positions table has the broker_ref and provider
            # columns that were added in the MT5 integration. ALTER TABLE
            # is guarded by PRAGMA table_info so it is safe to run on fresh
            # DBs that already have the columns from create_tables().
            cursor.execute("PRAGMA table_info(positions)")
            pos_cols = {row[1] for row in cursor.fetchall()}

            if pos_cols:  # table exists
                if "provider" not in pos_cols:
                    cursor.execute(
                        "ALTER TABLE positions ADD COLUMN provider TEXT "
                        "NOT NULL DEFAULT 'alpaca'"
                    )
                if "broker_ref" not in pos_cols:
                    cursor.execute(
                        "ALTER TABLE positions ADD COLUMN broker_ref TEXT"
                    )
                if "stop_state_json" not in pos_cols:
                    cursor.execute(
                        "ALTER TABLE positions ADD COLUMN stop_state_json TEXT"
                    )
                # qty column: originally INTEGER, now REAL. SQLite is
                # dynamically typed so no ALTER is needed — existing INTEGER
                # values round-trip cleanly when read as REAL.

            conn.commit()

    # ------------------------------------------------------------------
    # KV helpers — thin wrappers that keep provider-neutral callers working.
    # ------------------------------------------------------------------

    def set_state(self, key: str, value: str) -> None:
        """Write an arbitrary key-value pair to the state table.

        WARNING: this method writes the raw ``key`` AS-IS — it does NOT apply
        the StateManager's provider prefix. Callers must pass already-scoped
        keys (e.g. ``"mt5_btc:halted"``) or use ``_set_scoped`` / a typed
        helper. A bare key like ``"halted"`` would be written into a global
        slot that other providers also see, leaking state across bots.
        """
        self._warn_if_unscoped(key, "set_state")
        self._db.set_state(key, value)

    def set_state_many(self, items: dict[str, str]) -> None:
        """Batch-write multiple key-value pairs in one transaction.

        Same scoping caveat as ``set_state``: keys are written as-is.

        Heartbeat-style writers should prefer this over many set_state calls
        because each individual call commits its own transaction; on a busy
        SQLite WAL the per-call commit serializes against other writers
        (websocket bar handler, control bus). Batching ~20 keys cuts the
        write-lock contention window proportionally.
        """
        for k in items:
            self._warn_if_unscoped(k, "set_state_many")
        self._db.set_state_many(items)

    def get_state(self, key: str) -> str | None:
        """Read an arbitrary key-value pair from the state table.

        Same scoping caveat as ``set_state``: ``key`` is used as-is.
        """
        self._warn_if_unscoped(key, "get_state")
        return self._db.get_state(key)

    # Legacy unscoped keys that are intentionally global. The equity bot's
    # live_loop heartbeat owns this whole set exclusively (BTC and forex
    # bots write only mt5_btc:* / mt5_forex:* prefixed keys), so there's no
    # cross-bot collision to warn about. Adding to this list is a deliberate
    # decision — every entry should be a key that's read globally by the
    # dashboard or a per-bot key that no other bot will ever touch.
    _ALLOWED_UNSCOPED_KEYS: frozenset[str] = frozenset({
        # Heartbeat / liveness (equity bot)
        "heartbeat_iso",
        "model_path",
        "stream_mode",
        "regime",
        # Dashboard intent — equity bot writes this every bar tick; BTC/forex
        # use 'mt5_btc:last_intent' / 'mt5_forex:last_intent:<sym>'. Read by
        # health.check_bot_activity and the dashboard at this bare key.
        "last_intent",
        # Account snapshot for the dashboard
        "account_equity",
        "account_cash",
        "account_buying_power",
        "account_equity_iso",
        # Equity-bot fallback / circuit / drift state
        "atr_fallback_active",
        "atr_staleness_age_days",
        "fetch_circuit_tripped",
        "signal_fallback_active",
        "drift_strikes",
        "drift_last_z",
        "drift_last_live_n",
        "metrics_write_failures",
        "metrics_last_write_error",
        "vix_close",
        # Adaptive threshold (equity bot)
        "adaptive_threshold_mult",
        "adaptive_threshold_value",
        "adaptive_threshold_sharpe",
        # Dashboard baseline (global)
        "dashboard_baseline_equity",
    })

    def _warn_if_unscoped(self, key: str, method: str) -> None:
        """Log a warning if ``key`` doesn't carry a provider prefix.

        A scoped key contains a colon and starts with one of the known
        providers (mt5 / mt5_btc / mt5_forex / alpaca). A bare key is
        almost certainly a bug — bots sharing the same DB file would
        overwrite each other's halt flags / position rows / signal
        baselines. Warning rather than raising preserves backwards
        compatibility for any external caller still on the old API.

        Keys in ``_ALLOWED_UNSCOPED_KEYS`` are exempt: they're legacy
        single-writer globals (mostly equity-bot heartbeat) and would
        otherwise fill the log with one warning per heartbeat cycle.
        """
        if ":" not in key and key not in self._ALLOWED_UNSCOPED_KEYS:
            logger.warning(
                f"StateManager.{method} called with unscoped key {key!r} "
                "— callers should use provider-scoped keys "
                "(e.g. 'mt5_btc:halted') to avoid cross-bot collisions."
            )

    # ------------------------------------------------------------------
    # Provider-prefixed KV helpers (internal).
    # ------------------------------------------------------------------

    def _pkey(self, key: str) -> str:
        """Return ``provider:key`` for scoped KV lookups."""
        return f"{self._provider}:{key}"

    def _set_scoped(self, key: str, value: str) -> None:
        self._db.set_state(self._pkey(key), value)

    def _set_scoped_many(self, items: dict[str, str]) -> None:
        prefixed = {self._pkey(k): v for k, v in items.items()}
        self._db.set_state_many(prefixed)

    def _get_scoped(self, key: str) -> str | None:
        return self._db.get_state(self._pkey(key))

    # ------------------------------------------------------------------
    # Position persistence — dedicated ``positions`` table.
    # ------------------------------------------------------------------

    def save_position(self, position: Position | None) -> None:
        """Persist (or clear) the current open position for this provider.

        DELETE + INSERT are wrapped in an explicit ``BEGIN IMMEDIATE`` /
        ``COMMIT`` so a crash (or any exception) between the two statements
        rolls back the DELETE — preserving the prior row. The Database
        connection runs in autocommit mode (``isolation_level=None``), so a
        bare DELETE auto-commits independently of the INSERT, which would
        otherwise leave the positions table empty after a torn write while
        the real broker still has a position open. This mirrors the pattern
        used in ``Database.set_state_many`` and ``Database.insert_bars``.
        """
        with self._db.write_lock, self._db.get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("BEGIN IMMEDIATE")
            try:
                # Always remove the existing row for this provider first so that
                # save_position(None) reliably clears state and save_position(pos)
                # never accumulates duplicates.
                cursor.execute(
                    "DELETE FROM positions WHERE provider = ?",
                    (self._provider,),
                )
                if position is not None:
                    ss = position.stop_state
                    stop_state_json = json.dumps(dataclasses.asdict(ss))
                    cursor.execute(
                        """
                        INSERT INTO positions
                            (provider, side, entry_price, entry_bar, entry_time,
                             size, qty, sl_price, tp_price, atr, broker_ref,
                             stop_state_json)
                        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                        """,
                        (
                            self._provider,
                            position.side,
                            position.entry_price,
                            position.entry_bar,
                            position.entry_time.isoformat(),
                            position.size,
                            float(position.qty),
                            ss.stop_loss_price,
                            ss.take_profit_price,
                            ss.atr,  # real ATR value used at entry
                            position.broker_ref,
                            stop_state_json,
                        ),
                    )
            except Exception:
                cursor.execute("ROLLBACK")
                raise
            cursor.execute("COMMIT")

    def load_position(self) -> Position | None:
        """Restore the persisted open position for this provider, or None."""
        with self._db.get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute(
                """
                SELECT side, entry_price, entry_bar, entry_time, size, qty,
                       sl_price, tp_price, atr, broker_ref, stop_state_json
                FROM positions
                WHERE provider = ?
                ORDER BY id DESC
                LIMIT 1
                """,
                (self._provider,),
            )
            row = cursor.fetchone()

        if row is None:
            return None

        (
            side, entry_price, entry_bar, entry_time_str,
            size, qty, sl_price, tp_price, atr, broker_ref, stop_state_json_raw,
        ) = row

        try:
            entry_time = datetime.fromisoformat(entry_time_str)
        except (ValueError, TypeError):
            logger.warning("Corrupt entry_time in positions table, returning None")
            return None

        # Full-fidelity rehydration from the JSON blob when available.
        # Legacy rows (written before this fix) have stop_state_json=NULL and
        # fall back to reconstructing only from the 3 columnar fields.
        if stop_state_json_raw is not None:
            try:
                stop_data = json.loads(stop_state_json_raw)
                stop_state = StopState(**stop_data)
            except (json.JSONDecodeError, TypeError, ValueError) as exc:
                logger.warning(
                    "Corrupt stop_state_json in positions table (%s), "
                    "falling back to columnar reconstruction",
                    exc,
                )
                stop_state = None
        else:
            stop_state = None

        if stop_state is None:
            # Legacy fallback: reconstruct from the 3 columnar fields only.
            # Trailing-stop high-water marks and partial-profit state reset to
            # safe defaults (trailing inactive, no partial taken).
            stop_state = StopState(
                side=side,
                entry_price=entry_price,
                entry_bar=entry_bar,
                stop_loss_price=sl_price if sl_price is not None else 0.0,
                take_profit_price=tp_price if tp_price is not None else 0.0,
                trailing_stop_pct=0.0,
                trailing_active=False,
                trailing_stop_price=0.0,
                highest_price=entry_price,
                lowest_price=entry_price,
                partial_profit_pct=0.0,
                partial_profit_threshold=0.0,
                partial_taken=False,
                time_stop_bars=0,
            )

        return Position(
            side=side,
            entry_price=entry_price,
            entry_bar=entry_bar,
            entry_time=entry_time,
            size=size,
            qty=float(qty) if qty is not None else 0.0,
            stop_state=stop_state,
            broker_ref=broker_ref,
        )

    # ------------------------------------------------------------------
    # Risk state — provider-scoped KV.
    # ------------------------------------------------------------------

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
        self._set_scoped_many({
            "risk_cumulative_pnl": str(cumulative_pnl),
            "risk_daily_pnl": str(daily_pnl),
            "risk_unrealized_pnl": str(unrealized_pnl),
            "risk_peak_cumulative_pnl": str(peak_cumulative_pnl),
        })

    def load_risk_state(self) -> tuple[float, float, float, float]:
        """Load persisted risk state.

        Returns ``(cumulative_pnl, daily_pnl, unrealized_pnl, peak_cumulative_pnl)``.
        Missing keys default to 0.0 (backwards compatibility with databases
        written before these fields were added). MALFORMED keys (present but
        unparseable) raise — a torn write would otherwise zero-out cumulative
        P&L, silently giving the bot a fresh kill-switch headroom on top of
        a real drawdown.
        """
        def _parse(name: str) -> float:
            raw = self._get_scoped(name)
            if raw is None or raw == "":
                return 0.0
            try:
                return float(raw)
            except (TypeError, ValueError) as exc:
                raise ValueError(
                    f"load_risk_state: malformed value for {name!r} "
                    f"(provider={self._provider}): {raw!r}. Refusing to "
                    "default to 0.0 — operator must investigate before resuming."
                ) from exc
        cum = _parse("risk_cumulative_pnl")
        daily = _parse("risk_daily_pnl")
        unreal = _parse("risk_unrealized_pnl")
        peak = _parse("risk_peak_cumulative_pnl")
        return cum, daily, unreal, peak

    # ------------------------------------------------------------------
    # Trade timing — provider-scoped KV.
    # ------------------------------------------------------------------

    def save_last_trade_time(self, timestamp: datetime | None) -> None:
        if timestamp is None:
            self._set_scoped("last_trade_time", "")
            return
        self._set_scoped("last_trade_time", timestamp.isoformat())

    def load_last_trade_time(self) -> datetime | None:
        raw = self._get_scoped("last_trade_time")
        if not raw:
            return None
        try:
            return datetime.fromisoformat(raw)
        except ValueError:
            logger.warning(f"Corrupt last_trade_time in DB: {raw}")
            return None

    def save_bar_count(self, bar_count: int) -> None:
        self._set_scoped("bar_count", str(bar_count))

    def load_bar_count(self) -> int:
        raw = self._get_scoped("bar_count")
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
        self._set_scoped("last_trade_bar", str(last_trade_bar))

    def load_last_trade_bar(self) -> int:
        raw = self._get_scoped("last_trade_bar")
        if not raw:
            return -999999  # matches ExecutionEngine's "never traded" sentinel
        try:
            return int(raw)
        except ValueError:
            logger.warning(f"Corrupt last_trade_bar in DB: {raw}")
            return -999999

    # ------------------------------------------------------------------
    # Halt flags — provider-scoped KV.
    # ------------------------------------------------------------------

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
        self._set_scoped_many({
            "halt_paused": "1" if paused else "0",
            "halt_killed": "1" if killed else "0",
            "halt_fetch_circuit": "1" if fetch_circuit_tripped else "0",
            "halt_manual_pause": "1" if manual_pause else "0",
        })

    def load_halt_flags(self) -> tuple[bool, bool, bool, bool]:
        """Load (paused, killed, fetch_circuit_tripped, manual_pause). Missing -> False."""
        def _get(key: str) -> bool:
            raw = self._get_scoped(key)
            return raw == "1"
        return (
            _get("halt_paused"),
            _get("halt_killed"),
            _get("halt_fetch_circuit"),
            _get("halt_manual_pause"),
        )

    # ------------------------------------------------------------------
    # Circuit breaker — provider-scoped KV.
    # ------------------------------------------------------------------

    def save_circuit_breaker(self, stop_loss_times: list[datetime],
                             cooldown_until: datetime | None) -> None:
        times_iso = [t.isoformat() for t in stop_loss_times]
        self._set_scoped_many({
            "cb_stop_loss_times": json.dumps(times_iso),
            "cb_cooldown_until": cooldown_until.isoformat() if cooldown_until else "",
        })

    def load_circuit_breaker(self) -> tuple[list[datetime], datetime | None]:
        raw_times = self._get_scoped("cb_stop_loss_times")
        raw_cd = self._get_scoped("cb_cooldown_until")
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
