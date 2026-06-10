from __future__ import annotations

"""Multi-pair forex trend runner.

Runs the same golden-cross trend strategy as the BTC bot, parametric over a
list of forex pairs.  One scheduler manages all pairs; each pair carries its
own MA windows, ATR stop multiplier, and position size.  Positions are kept
per-symbol in ``_positions`` and persisted under
``mt5_forex:position:{symbol}`` keys so the dashboard / combined-exposure
checker can see them all at once.

State scoping:
  - StateManager(provider="mt5_forex") so KV state is isolated from the
    equity (mt5) and BTC (mt5_btc) bots.
  - FTMOCompliance and FTMOStateStore use the same provider so the daily
    baseline is held separately; current equity is read from the live MT5
    account so all three bots share the true combined P&L.

Halt semantics:
  - Same as the BTC bot: ``mt5_forex:halted`` KV flag set when an FTMO limit
    trips.  The flag is rehydrated on restart and never auto-cleared.
  - When halted, every open pair is closed before the flag is set.
"""

import json
import logging
import threading
from datetime import datetime, timedelta, timezone
from typing import TYPE_CHECKING

import pandas as pd

from src.strategies.btc_trend import (
    _atr_pct,
    drop_forming_daily_bar,
    golden_cross_signals,
)

if TYPE_CHECKING:
    from src.broker.adapter import BrokerAdapter
    from src.broker.control_bus import ControlBus
    from src.broker.discord import DiscordNotifier
    from src.broker.state import StateManager
    from src.risk.ftmo_compliance import FTMOCompliance, FTMOStateStore

logger = logging.getLogger(__name__)

_HALTED_KEY = "mt5_forex:halted"
# Manual-pause flag — distinct from halt. Pause blocks new entries but lets
# existing-position monitoring (ATR stop, FTMO compliance) continue.
_PAUSED_KEY = "mt5_forex:paused"
_POSITION_KEY_PREFIX = "mt5_forex:position:"
_MIN_BARS_FOR_SIGNAL = 200

# Forex market hours: opens Sunday 17:00 ET, closes Friday 17:00 ET.
# In UTC that's 21:00 (US summer / DST) to 22:00 (US winter / standard).
# Hardcoding UTC boundaries off-by-1 during the wrong half of the year
# either delays the open-detection by an hour (harmless on a daily bar)
# or — more dangerously — admits Friday entries between 21:00 and 22:00 UTC
# when the broker has already shut the session, leading to a flurry of
# Discord-spamming MARKET_CLOSED errors. Resolve dynamically via ET tz.
def _is_forex_market_open(now: datetime | None = None) -> bool:
    """Return True if the forex market is currently open.

    The session opens Sunday 17:00 ET and closes Friday 17:00 ET. Computing
    this against America/New_York (which observes DST) keeps the boundary
    correct year-round.
    """
    from zoneinfo import ZoneInfo
    if now is None:
        now = datetime.now(timezone.utc)
    et = now.astimezone(ZoneInfo("America/New_York"))
    weekday = et.weekday()  # Monday=0 ... Sunday=6
    hour = et.hour
    if weekday == 5:                       # Saturday - all day closed
        return False
    if weekday == 6 and hour < 17:         # Sunday before 17:00 ET - closed
        return False
    if weekday == 4 and hour >= 17:        # Friday at/after 17:00 ET - closed
        return False
    return True


def _within_pre_close_buffer(now_utc: datetime, buffer_minutes: int) -> bool:
    """True if forex closes within ``buffer_minutes`` minutes of ``now_utc``.

    Forex closes Friday 17:00 ET → Sunday 17:00 ET (~65h gap), satisfying the
    FTMO "close lasts >=2 hours" trigger. Other weekday transitions are
    continuous (no >=2h close), so only the Friday afternoon window matters.
    A buffer of 0 disables the check.
    """
    from zoneinfo import ZoneInfo
    if buffer_minutes <= 0:
        return False
    et = now_utc.astimezone(ZoneInfo("America/New_York"))
    if et.weekday() != 4:           # Only Friday has a >=2h close ahead
        return False
    if et.hour >= 17:                # Already at/past close
        return False
    minutes_to_close = (17 * 60) - (et.hour * 60 + et.minute)
    return minutes_to_close <= buffer_minutes


def _to_yfinance_symbol(broker_symbol: str) -> str:
    """Map an MT5 broker symbol to the yfinance ticker for fallback bars.

    E.g. ``EURUSD.sim`` → ``EURUSD=X`` (yfinance forex format).
    Funded accounts drop the ``.sim`` suffix; the mapping handles both.
    """
    base = broker_symbol.replace(".sim", "")
    return f"{base}=X"


class ForexTrendRunner:
    """APScheduler-based live runner for the multi-pair forex trend strategy."""

    def __init__(
        self,
        config: dict,
        broker: "BrokerAdapter",
        state_manager: "StateManager",
        notifier: "DiscordNotifier",
        ftmo_compliance: "FTMOCompliance | None" = None,
        ftmo_store: "FTMOStateStore | None" = None,
        control_bus: "ControlBus | None" = None,
        news_gate: "NewsGate | None" = None,
    ) -> None:
        self._config = config
        self._broker = broker
        self._state = state_manager
        self._notifier = notifier
        self._ftmo = ftmo_compliance
        self._ftmo_store = ftmo_store
        self._control_bus = control_bus
        # News gate — blocks entries near high-impact macro events. With
        # the BoJ/BoE/ECB country expansion this is the primary defense
        # against forex pairs trading through central-bank decisions.
        self._news_gate = news_gate

        fx_cfg = config["broker"]["forex"]
        pairs_cfg = fx_cfg["pairs"]
        if not pairs_cfg:
            raise ValueError("ForexTrendRunner requires at least one pair in broker.forex.pairs")

        # Per-symbol parameters keyed by symbol so each pair can carry its own
        # MAs, ATR multiplier, and size.
        self._pair_params: dict[str, dict] = {p["symbol"]: dict(p) for p in pairs_cfg}
        self._symbols: list[str] = list(self._pair_params.keys())

        # Audit H8: per-pair tuning keys must be present. Legacy behaviour
        # silently fell back to PRE-2026-04-26 slow values (50/200, 4.0x,
        # 0.05) which is a different strategy. Fail-loud at construction
        # so config drift is caught immediately, not weeks into a live run.
        _required_pair_keys = (
            "fast_ma_window", "slow_ma_window", "atr_stop_mult", "position_size_pct",
        )
        for sym, params in self._pair_params.items():
            _missing = [k for k in _required_pair_keys if k not in params]
            if _missing:
                raise RuntimeError(
                    f"ForexTrendRunner: settings.yaml broker.forex pair {sym} "
                    f"is missing required keys {_missing}. Refusing to launch "
                    f"with implicit defaults — would silently trade a stale "
                    f"strategy. Restore the keys from the documented "
                    f"FX_DBL_BTC15 config and try again."
                )

        self._timeframe: str = fx_cfg.get("timeframe", "D1")
        self._monitor_interval: int = int(fx_cfg.get("monitoring_interval_min", 5))
        self._signal_hour: int = int(fx_cfg.get("signal_check_hour_utc", 0))
        self._signal_minute: int = int(fx_cfg.get("signal_check_minute_utc", 20))
        self._inner_kill_pct: float = float(fx_cfg.get("inner_kill_pct", 0.04))
        # FTMO forbidden-practices gate: no new entries within this many
        # minutes of the Friday 17:00 ET close. Default 0 (disabled in code);
        # production settings.yaml sets 120 to satisfy the 2-hour rule.
        self._pre_close_buffer_minutes: int = int(
            fx_cfg.get("pre_close_entry_buffer_minutes", 0)
        )

        # Scale-on-profit add-on (Wave 2A research, 2026-05-08). Same
        # mechanic as the BTC bot: add addon_fraction × per-pair size_pct
        # of equity once unrealized profit clears threshold_atr × ATR_at_entry,
        # with the add-on's stop placed at the original entry price (break-
        # even on the add). Settings are global to the forex section — same
        # threshold and addon_fraction apply to all pairs. Disabled by
        # default; opt in per environment via settings.yaml.
        sop_cfg = fx_cfg.get("scale_on_profit", {}) or {}
        self._sop_enabled: bool = bool(sop_cfg.get("enabled", False))
        self._sop_threshold_atr: float = float(sop_cfg.get("threshold_atr", 1.0))
        self._sop_addon_fraction: float = float(sop_cfg.get("addon_fraction", 0.5))

        self._positions: dict[str, dict | None] = {sym: None for sym in self._symbols}
        self._position_lock = threading.Lock()
        self._halted: bool = False
        # Manual-pause flag — set via dashboard "Pause" command. Blocks new
        # entries on all pairs but keeps stop-monitoring active. Persisted
        # to ``mt5_forex:paused``; restored by ``_restore_state``.
        self._paused: bool = False
        # Counts consecutive equity-fetch failures inside _enforce_ftmo.
        # See btc_runner._ftmo_consecutive_fetch_failures for the rationale.
        self._ftmo_consecutive_fetch_failures: int = 0
        # Persistent is_connected() raises defeat the MT5-health watchdog;
        # halt after N consecutive raises (audit finding H12).
        self._consecutive_conn_check_failures: int = 0
        # Consecutive observations of broker.is_connected() returning False.
        # A 60-second blip (terminal restart, momentary network) shouldn't
        # require manual halt-clear. Halt after N consecutive observations,
        # mirroring the conn-check-raise pattern above.
        self._consecutive_disconnect_observations: int = 0
        # Per-pair disabled set: pairs flagged here are skipped by signal
        # checks (no entries) but still flat. Used by startup reconcile when
        # a single pair has dirty state but the rest are healthy. Operator
        # clears via control-bus or restart after fixing the underlying issue.
        self._disabled_pairs: set[str] = set()
        self._scheduler = None

        self._restore_state()

    def disable_pair(self, symbol: str, reason: str = "") -> None:
        """Disable a pair until restart / explicit re-enable.

        Marks the pair so signal checks skip it (no entries). Existing
        position state is left untouched — if there's an open broker
        position it remains monitored by stop-checks but not by entry logic.
        """
        with self._position_lock:
            self._disabled_pairs.add(symbol)
        logger.warning("ForexTrendRunner: pair %s disabled (%s)", symbol, reason)

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def start(self) -> None:
        """Start APScheduler and block until interrupted."""
        from apscheduler.schedulers.blocking import BlockingScheduler
        from zoneinfo import ZoneInfo

        logger.info(
            "ForexTrendRunner starting: pairs=%s monitor=%dmin",
            ",".join(self._symbols), self._monitor_interval,
        )
        for sym, p in self._pair_params.items():
            logger.info(
                "  %s: fast=%d slow=%d size=%.0f%% atr_stop=%.1fx",
                sym, int(p.get("fast_ma_window", 50)),
                int(p.get("slow_ma_window", 200)),
                float(p.get("position_size_pct", 0.05)) * 100,
                float(p.get("atr_stop_mult", 4.0)),
            )

        scheduler = BlockingScheduler(timezone="UTC")
        self._scheduler = scheduler

        scheduler.add_job(
            self._check_stops_and_ftmo, "interval",
            minutes=self._monitor_interval, id="forex_monitor",
        )
        scheduler.add_job(
            self._check_all_signals, "interval",
            hours=1, id="forex_hourly_signal",
        )
        scheduler.add_job(
            self._daily_signal_check, "cron",
            hour=self._signal_hour, minute=self._signal_minute,
            id="forex_daily_signal",
            misfire_grace_time=3600,
        )
        # FTMO baseline sync at 00:02 Europe/Prague — 2 min after equity
        # bot's canonical reset (00:00 midnight CE(S)T). Reads the equity bot's
        # saved value rather than fetching independently to avoid read-skew.
        scheduler.add_job(
            self._ftmo_daily_baseline_reset, "cron",
            hour=0, minute=2, timezone=ZoneInfo("Europe/Prague"),
            id="forex_ftmo_daily_baseline_reset", misfire_grace_time=3600,
        )
        if self._control_bus is not None:
            # Reap stuck commands left over from a prior crash. Scoped to
            # 'forex' so we don't touch BTC or equity rows.
            try:
                reaped = self._control_bus.reap_stuck(target="forex")
                if reaped:
                    logger.warning(
                        "ForexTrendRunner: reaped %d stuck control "
                        "command(s) from prior crash", reaped,
                    )
            except Exception as exc:
                logger.error("ForexTrendRunner: reap_stuck failed: %s", exc)
            scheduler.add_job(
                self._poll_control, "interval",
                seconds=5, id="forex_control_poll",
            )
        scheduler.add_job(
            self._check_mt5_connection, "interval",
            seconds=60, id="forex_mt5_health",
        )

        # Scale-on-profit add-on: same cadence as the MTM monitor since the
        # check is a quick price comparison + combined-exposure gate per
        # symbol. Only scheduled when the feature is enabled — keeps the
        # scheduler job graph identical for legacy deployments.
        if self._sop_enabled:
            scheduler.add_job(
                self._check_scale_on_profit, "interval",
                minutes=self._monitor_interval, id="forex_scale_on_profit",
            )

        # Daily snapshot redundancy: also fires from forex bot at 22:10 UTC
        # (≈ 17:10 ET), 5 min offset from BTC bot to avoid simultaneous
        # MT5 history fetches. Snapshot writes are idempotent so all three
        # bots writing the same day is safe — first writer wins on closed
        # trades, last writer wins on the day's account-state row.
        scheduler.add_job(
            self._daily_snapshot, "cron",
            hour=22, minute=10, id="forex_daily_snapshot",
            misfire_grace_time=3600,
        )

        try:
            scheduler.start()
        except (KeyboardInterrupt, SystemExit):
            logger.info("ForexTrendRunner: shutdown requested")
        finally:
            scheduler.shutdown(wait=False)
            self._scheduler = None

    # ------------------------------------------------------------------
    # Scheduled jobs
    # ------------------------------------------------------------------

    def _check_all_signals(self, *, log_bars: bool = False) -> None:
        # Stamp last_signal_check before iterating so the dashboard can prove
        # the runner is actually polling. Without this the dashboard's
        # "Last signal check" caption is always None, leaving the operator
        # without observable confirmation that hourly/daily checks fire.
        try:
            self._state.set_state(
                "mt5_forex:last_signal_check",
                datetime.now(timezone.utc).isoformat(),
            )
        except Exception:
            pass
        for sym in self._symbols:
            self._check_signal(sym, log_bars=log_bars)
        # Publish forex's cross-bot direction ONCE per multi-pair scan, after
        # every pair has been processed. Per-pair publish (the prior pattern)
        # exposed BTC/equity to intermediate states between pair 1 and pair 3
        # and caused torn writes. Audit B finding (forex publish race).
        self._publish_forex_direction()

    def _publish_forex_direction(self) -> None:
        try:
            from src.risk.consensus_sizing import publish_direction
            with self._position_lock:
                long_pairs = sum(
                    1 for sym in self._pair_params
                    if self._positions.get(sym) is not None
                )
            n_pairs = len(self._pair_params)
            majority_threshold = max(1, n_pairs // 2 + (1 if n_pairs % 2 else 0))
            forex_dir = 1 if long_pairs >= majority_threshold else 0
            publish_direction(
                self._state._db, self._state._provider, forex_dir,
            )
        except Exception as exc:
            logger.warning(
                "ForexTrendRunner: consensus direction publish failed: %s", exc
            )

    def _daily_signal_check(self) -> None:
        if self._halted:
            logger.info("ForexTrendRunner: halted -- skipping daily signal check")
            for sym in self._symbols:
                self._persist_last_intent(
                    sym, bars=None, current_signal=0, position_snapshot=None,
                )
            return
        logger.info(
            "ForexTrendRunner: daily signal check at %s UTC",
            datetime.now(timezone.utc).strftime("%H:%M"),
        )
        self._check_all_signals(log_bars=True)

    def _daily_snapshot(self) -> None:
        """Snapshot account state + closed trades. Best-effort; never raises.

        Redundant with the equity bot's snapshot job — both write to the
        same idempotent tables. If equity is down, forex (and BTC) keep
        the ledger flowing so we don't silently lose days of MT5 history.
        """
        try:
            from scripts.daily_snapshot import run as run_snapshot
            import MetaTrader5 as mt5
        except ImportError as exc:
            logger.warning("Forex daily snapshot skipped — import failed: %s", exc)
            return
        try:
            result = run_snapshot(self._state._db, mt5)
            if result.get("snapshot_written"):
                logger.info(
                    "Forex daily snapshot persisted: %d new closed trades",
                    result.get("trades_inserted", 0),
                )
        except Exception:
            logger.exception("Forex daily snapshot failed")

    def _check_mt5_connection(self) -> None:
        if self._halted:
            return
        try:
            connected = self._broker.is_connected()
            self._consecutive_conn_check_failures = 0
        except Exception as exc:
            self._consecutive_conn_check_failures += 1
            logger.warning(
                "ForexTrendRunner: MT5 health check raised (%d consecutive): %s",
                self._consecutive_conn_check_failures, exc,
            )
            if self._consecutive_conn_check_failures >= 3:
                logger.error(
                    "ForexTrendRunner: %d consecutive MT5 health-check raises "
                    "— halting fail-closed.",
                    self._consecutive_conn_check_failures,
                )
                try:
                    self._notifier.send_error(
                        f"Forex bot: {self._consecutive_conn_check_failures} "
                        f"consecutive MT5 health-check raises (last: {exc}). "
                        "Halting fail-closed.",
                        context="forex_mt5_health_raise",
                    )
                except Exception:
                    logger.exception("notifier failed on conn-check-fail halt")
                self._set_halted(
                    reason=(
                        f"MT5 health check raised "
                        f"{self._consecutive_conn_check_failures} consecutive "
                        f"times (last: {exc})"
                    )
                )
            return
        if not connected:
            self._consecutive_disconnect_observations += 1
            logger.warning(
                "ForexTrendRunner: MT5 broker reports disconnected "
                "(%d consecutive)",
                self._consecutive_disconnect_observations,
            )
            if self._consecutive_disconnect_observations < 3:
                # Transient blip — don't halt yet. Counter will reset on next
                # successful is_connected().
                return
            logger.error(
                "ForexTrendRunner: %d consecutive MT5 disconnect observations "
                "— halting fail-closed.",
                self._consecutive_disconnect_observations,
            )
            self._notifier.send_error(
                f"Forex bot: MT5 connection lost ("
                f"{self._consecutive_disconnect_observations} consecutive "
                "checks). Bot halted. Operator must clear halt after MT5 "
                "reconnects.",
                context="forex_mt5_disconnect",
            )
            self._set_halted(
                reason=(
                    f"MT5 broker reports disconnected ("
                    f"{self._consecutive_disconnect_observations} consecutive "
                    "observations)"
                )
            )
            return
        # Successful connection check resets the disconnect counter so a
        # transient blip followed by recovery doesn't accumulate into a halt.
        self._consecutive_disconnect_observations = 0

    def _check_stops_and_ftmo(self) -> None:
        with self._position_lock:
            any_open = any(p is not None for p in self._positions.values())

        if not any_open and self._ftmo is None:
            return

        if not self._enforce_ftmo():
            return

        # Skip per-symbol ATR / inner-kill checks when forex is closed.
        # Friday close → Sunday open the broker reports stale "current_price"
        # (last Friday tick), so an ATR comparison would fire spurious
        # inner-kill events all weekend with no executed close (broker would
        # reject with MARKET_CLOSED, but the bot still spams the log/Discord).
        # Broker-side SL still protects positions across the weekend.
        if not _is_forex_market_open():
            return

        for sym in self._symbols:
            with self._position_lock:
                pos = dict(self._positions[sym]) if self._positions[sym] else None
            if pos is None:
                continue
            # Reconcile broker-side closures: if the broker is authoritatively
            # flat for this pair, our server-side SL (or a manual/external
            # close) fired. The adapter raises on a comms failure and returns
            # None only when genuinely flat, so a clean None means closed.
            # Clear the phantom instead of repeatedly trying to manage / close
            # a position that no longer exists (which spams failed-close alerts
            # every monitor tick until the next restart).
            try:
                broker_has_position = self._broker.get_position(sym) is not None
            except Exception as exc:
                logger.error(
                    "ForexTrendRunner: %s broker position check failed: %s "
                    "— skipping pair this tick", sym, exc,
                )
                continue  # can't confirm broker state; skip this pair this tick
            if not broker_has_position:
                self._reconcile_position_closed_externally(sym, pos)
                continue
            # A scale-on-profit add-on is a separate broker ticket with its own
            # break-even SL. On a retrace it can close on that SL while the main
            # (confirmed live above) stays open, so the broker-flat path won't
            # catch it. Detect the vanished add-on ticket and clear the stale
            # record -- otherwise it overstates combined exposure and blocks a
            # fresh add-on until the main closes. Mirrors the main-leg reconcile
            # (audit 2026-05-28; add-on leg added 2026-06-02). No ``continue``:
            # the main's own stops still need evaluating this tick.
            addon = pos.get("addon")
            if addon is not None:
                self._reconcile_addon_closed_externally(sym, addon)
            try:
                current_price = self._get_current_price(sym)
            except Exception as exc:
                logger.error("ForexTrendRunner: price fetch failed for %s: %s", sym, exc)
                continue
            if current_price is None:
                continue

            entry_price = pos.get("entry_price", 0.0)
            if entry_price > 0 and current_price < entry_price:
                unrealized_loss_pct = (entry_price - current_price) / entry_price
                if unrealized_loss_pct >= self._inner_kill_pct:
                    logger.error(
                        "ForexTrendRunner: inner kill switch fired %s — "
                        "loss %.2f%% >= %.2f%% (entry=%.5f current=%.5f)",
                        sym, unrealized_loss_pct * 100,
                        self._inner_kill_pct * 100, entry_price, current_price,
                    )
                    self._notifier.send_error(
                        f"Forex inner kill {sym}: unrealized loss "
                        f"{unrealized_loss_pct:.2%} >= {self._inner_kill_pct:.2%} "
                        f"(entry={entry_price:.5f} current={current_price:.5f}). "
                        "Closing position immediately.",
                        context=f"forex_inner_kill_{sym}",
                    )
                    self._close_position(sym, current_price, reason="inner_kill_switch")
                    continue

            self._check_atr_stop(sym, current_price)

    def _reconcile_position_closed_externally(
        self, symbol: str, position_snapshot: dict,
    ) -> None:
        """Clear in-memory state for a pair when the broker reports flat but
        we still hold it -- the server-side SL (or a manual/external close)
        fired.

        Mirrors ``reconcile_forex_startup``'s ``clear_db`` outcome for the
        running loop: the broker is authoritative, so we do not fabricate a
        fill price or P&L (the daily snapshot captures the actual closed trade
        from MT5). We notify so the operator sees the exit, then go flat for
        this pair -- the same end state as if the bot's own ATR stop had fired.
        """
        with self._position_lock:
            if self._positions.get(symbol) is None:
                return  # a concurrent close already cleared it
            self._positions[symbol] = None
            self._persist_position(symbol)
        entry_price = position_snapshot.get("entry_price", 0.0)
        lots = position_snapshot.get("lots", 0.0)
        logger.info(
            "ForexTrendRunner: %s broker reports flat while we held a position "
            "(entry=%.5f lots=%.4f) — server-side SL or external close fired; "
            "reconciling to flat.", symbol, entry_price, lots,
        )
        try:
            self._notifier.send_error(
                f"Forex {symbol} position closed externally (server-side SL or "
                f"manual close): entry={entry_price:.5f} lots={lots:.4f}. Bot "
                "reconciled to flat — not an error, no action needed.",
                context=f"forex_position_reconciled_flat_{symbol}",
            )
        except Exception:
            logger.exception("notifier failed on forex reconcile-flat notice")

    def _reconcile_addon_closed_externally(
        self, symbol: str, addon_snapshot: dict,
    ) -> None:
        """Clear a stale scale-on-profit add-on record when its broker ticket
        is gone while the MAIN position is still open.

        The add-on is a separate broker ticket with its own break-even SL at
        the main's entry. On a retrace it closes on that SL on its own;
        ``get_position`` still returns the live main, so the broker-flat
        reconcile in ``_check_stops_and_ftmo`` never fires for it. Left
        uncleared, the add-on record overstates combined exposure and blocks a
        fresh add-on until the main closes. We confirm the add-on ticket is
        absent from the broker's open refs, then clear only the add-on leg and
        notify. The broker is authoritative, so we fabricate no fill/PnL -- the
        daily snapshot captures the actual closed add-on trade from MT5.
        """
        addon_ref = addon_snapshot.get("broker_ref")
        if addon_ref is None:
            return
        try:
            open_refs = self._broker.get_open_refs(symbol)
        except Exception as exc:
            logger.error(
                "ForexTrendRunner: %s add-on liveness check failed: %s "
                "— leaving add-on state unchanged this tick", symbol, exc,
            )
            return
        if open_refs is None:
            return  # broker can't enumerate tickets -- take no action
        if str(addon_ref) in {str(r) for r in open_refs}:
            return  # add-on still open on the broker
        with self._position_lock:
            pos = self._positions.get(symbol)
            if not pos or pos.get("addon") is None:
                return  # a concurrent close already cleared it
            pos["addon"] = None
            self._persist_position(symbol)
        entry_price = addon_snapshot.get("entry_price", 0.0)
        lots = addon_snapshot.get("lots", 0.0)
        logger.info(
            "ForexTrendRunner: %s scale-on-profit add-on ticket %s no longer "
            "open on broker (break-even SL fired; entry=%.5f lots=%.4f) — "
            "clearing stale add-on record; main position unaffected.",
            symbol, addon_ref, entry_price, lots,
        )
        try:
            self._notifier.send_error(
                f"Forex {symbol} scale-on-profit add-on closed externally "
                f"(break-even SL): entry={entry_price:.5f} lots={lots:.4f}. "
                "Bot cleared the stale add-on record; main position still open. "
                "Not an error, no action needed.",
                context=f"forex_addon_reconciled_flat_{symbol}",
            )
        except Exception:
            logger.exception("notifier failed on forex add-on reconcile notice")

    # ------------------------------------------------------------------
    # Per-pair signal / entry / exit
    # ------------------------------------------------------------------

    def _check_signal(self, symbol: str, *, log_bars: bool = False) -> None:
        with self._position_lock:
            halted = self._halted
            disabled = symbol in self._disabled_pairs
            position_snapshot = (
                dict(self._positions[symbol]) if self._positions.get(symbol) else None
            )

        if disabled:
            # Pair was flagged at startup-reconcile or by an operator command.
            # Stop-checks still run for any existing position; only entries
            # are blocked.
            return

        if halted:
            self._persist_last_intent(
                symbol, bars=None, current_signal=0,
                position_snapshot=position_snapshot,
            )
            return

        # Skip entirely when forex markets are closed.  Avoids MARKET_CLOSED
        # error spam to Discord when the bot is launched any time outside
        # Sun 22:00 UTC - Fri 22:00 UTC.  Existing positions are still
        # protected by server-side ATR SLs (broker-side, fires regardless).
        if position_snapshot is None and not _is_forex_market_open():
            logger.debug(
                "ForexTrendRunner: %s market closed (UTC weekend) -- "
                "skipping signal check", symbol,
            )
            self._persist_last_intent(
                symbol, bars=None, current_signal=0, position_snapshot=None,
                degraded_reason=f"Forex {symbol} degraded: market closed (UTC weekend)",
            )
            return

        try:
            bars, from_yfinance = self._fetch_daily_bars_with_source(symbol)
        except Exception as exc:
            logger.error("ForexTrendRunner: bar fetch failed for %s: %s", symbol, exc)
            self._notifier.send_error(str(exc), context=f"forex_bar_fetch_{symbol}")
            self._persist_last_intent(
                symbol, bars=None, current_signal=0,
                position_snapshot=position_snapshot,
                degraded_reason=f"Forex {symbol} degraded: bar fetch failed",
            )
            return

        if bars is None or len(bars) < _MIN_BARS_FOR_SIGNAL:
            bar_count = len(bars) if bars is not None else 0
            logger.warning(
                "ForexTrendRunner: %s insufficient bars (%d < %d) -- skipping",
                symbol, bar_count, _MIN_BARS_FOR_SIGNAL,
            )
            self._persist_last_intent(
                symbol, bars=None, current_signal=0,
                position_snapshot=position_snapshot,
                degraded_reason=f"Forex {symbol} degraded: insufficient bar history",
            )
            return

        params = self._pair_params[symbol]
        slow_window = int(params.get("slow_ma_window", 200))
        fast_window = int(params.get("fast_ma_window", 50))
        atr_stop_mult = float(params.get("atr_stop_mult", 4.0))

        if from_yfinance and position_snapshot is None:
            logger.warning(
                "ForexTrendRunner: %s degraded -- yfinance fallback (got %d bars). "
                "Skipping entry until MT5 catches up.",
                symbol, len(bars),
            )
            self._persist_last_intent(
                symbol, bars=None, current_signal=0, position_snapshot=None,
                degraded_reason=f"Forex {symbol} degraded: yfinance fallback only",
            )
            return

        if log_bars:
            latest = bars.iloc[-1]
            logger.info(
                "ForexTrendRunner: %s latest close=%.5f high=%.5f low=%.5f (%s)",
                symbol, latest["close"], latest["high"], latest["low"],
                latest.get("timestamp", "?"),
            )

        signals = golden_cross_signals(bars, fast_window, slow_window)
        current_signal = int(signals.iloc[-1]) if not pd.isna(signals.iloc[-1]) else 0

        atr_series = _atr_pct(bars["close"], bars["high"], bars["low"], window=14)
        current_atr_pct = float(atr_series.iloc[-1]) if not pd.isna(atr_series.iloc[-1]) else 0.0
        current_price = float(bars["close"].iloc[-1])
        atr_price = current_atr_pct * current_price

        if position_snapshot is None:
            if current_signal == 1:
                self._enter_long(symbol, current_price, atr_price, atr_stop_mult)
        else:
            if current_signal == 0:
                logger.info(
                    "ForexTrendRunner: %s death cross -- closing "
                    "(entry=%.5f current=%.5f)",
                    symbol, position_snapshot["entry_price"], current_price,
                )
                self._close_position(symbol, current_price, reason="death_cross")

        # Persist the bot's current per-symbol intent for the dashboard.
        self._persist_last_intent(symbol, bars, current_signal, position_snapshot)
        # Note: cross-bot direction publish moved to _check_all_signals so it
        # fires exactly once per multi-pair scan instead of three times in a
        # row (was a torn-write source — audit "forex publish race").

    def _now_utc(self) -> datetime:
        """Wall-clock indirection so tests can pin time without patching the
        shared ``datetime`` class globally."""
        return datetime.now(timezone.utc)

    def _enter_long(
        self, symbol: str, price: float, atr_price: float, atr_stop_mult: float
    ) -> None:
        now = self._now_utc()

        # Manual-pause gate — operator paused the bot via the dashboard.
        # Existing per-pair stops keep firing; new entries are blocked
        # until a Resume command clears ``mt5_forex:paused``.
        if self._paused:
            logger.info("ForexTrendRunner: paused — %s entry skipped", symbol)
            return

        # News gate — blocks new entries near high-impact events.
        # JPY pairs are sensitive to BoJ; GBP pairs to BoE; both to FOMC.
        # Existing positions are unaffected — exits remain armed.
        if self._news_gate is not None:
            blocked, event = self._news_gate.should_block(now)
            if blocked:
                logger.info(
                    "ForexTrendRunner: news gate active (%s) — %s entry skipped",
                    event, symbol,
                )
                return

        # Pre-close gate SECOND — FTMO forbidden-practices rule. Forex closes
        # Friday 17:00 ET → Sunday 17:00 ET (~65h), so entries within the
        # buffer window before Friday close violate the 2-hour rule.
        if _within_pre_close_buffer(now, self._pre_close_buffer_minutes):
            logger.info(
                "ForexTrendRunner: pre-close gate active (buffer=%dm) — %s entry skipped",
                self._pre_close_buffer_minutes, symbol,
            )
            return

        try:
            account = self._broker.get_account()
            equity = float(account.equity)
        except Exception as exc:
            logger.error(
                "ForexTrendRunner: equity fetch failed for sizing %s: %s", symbol, exc
            )
            return

        params = self._pair_params[symbol]
        size_pct = float(params.get("position_size_pct", 0.05))

        # Combined exposure across all bots.
        combined_cap = float(
            self._config.get("risk", {}).get("combined_exposure_cap_pct", 0.50)
        )
        try:
            from src.risk.combined_exposure import check_combined_exposure
            allowed, combined_pct = check_combined_exposure(
                db=self._state._db,
                equity=equity,
                this_provider=self._state._provider,
                this_size_pct=size_pct,
                cap_pct=combined_cap,
            )
        except Exception as exc:
            # Fail-CLOSED. See BTCTrendRunner for rationale.
            logger.error(
                "ForexTrendRunner: %s combined exposure check raised: %s — "
                "refusing entry (fail-CLOSED)", symbol, exc,
            )
            self._notifier.send_error(
                f"{symbol}: combined exposure check failed: {exc}",
                context=f"forex_combined_exposure_{symbol}",
            )
            return

        if not allowed:
            logger.warning(
                "ForexTrendRunner: combined exposure %.2f%% would exceed cap %.2f%% "
                "— skipping %s entry",
                combined_pct * 100, combined_cap * 100, symbol,
            )
            return

        # Consensus sizing — modulate this entry's size by cross-bot direction
        # agreement. See src/risk/consensus_sizing.py. Disabled by default;
        # opt in via risk.consensus_sizing_enabled in settings.yaml.
        consensus_enabled = bool(
            self._config.get("risk", {}).get("consensus_sizing_enabled", False)
        )
        # Fail-CLOSED on exception via the safe wrapper. Consensus is a
        # defensive layer; a kv glitch should not silently disable it.
        from src.risk.consensus_sizing import compute_consensus_multiplier_safe
        mult = compute_consensus_multiplier_safe(
            db=self._state._db,
            this_provider=self._state._provider,
            this_direction=1,  # forex pair entering long
            enabled=consensus_enabled,
        )
        effective_size_pct = size_pct * mult
        if mult < 1.0:
            logger.info(
                "ForexTrendRunner: %s consensus multiplier %.2f → effective "
                "size %.2f%%", symbol, mult, effective_size_pct * 100,
            )

        lots = self._broker.quantize_size(
            size_frac=effective_size_pct, equity=equity, price=price, symbol=symbol,
        )
        if lots == 0.0:
            logger.warning(
                "ForexTrendRunner: %s size below min lot — skipping entry "
                "(equity=%.2f price=%.5f size_pct=%.2f%%)",
                symbol, equity, price, effective_size_pct * 100,
            )
            return

        sl_price = price - atr_stop_mult * atr_price
        if sl_price <= 0:
            # Degenerate ATR (extreme volatility, ATR > 50% of price). Without
            # a client-side SL the inner-kill is the only protection — and we
            # also can't pass the SL to the broker. Skip the entry rather than
            # opening an unprotected position that may lose more than the
            # 4% inner-kill cap before the next monitor tick.
            logger.error(
                "ForexTrendRunner: %s ATR-derived SL=%.5f <= 0 (extreme "
                "volatility) — refusing to enter unprotected position",
                symbol, sl_price,
            )
            self._notifier.send_error(
                f"{symbol}: ATR-derived SL <= 0; refused entry to avoid naked position",
                context=f"forex_atr_degenerate_{symbol}",
            )
            return

        logger.info(
            "ForexTrendRunner: %s golden cross — entering LONG lots=%.4f "
            "price=%.5f sl=%.5f atr_price=%.5f",
            symbol, lots, price, sl_price, atr_price,
        )

        # Re-check halt + per-symbol position state under lock immediately
        # before order submission. Kill_switch / shutdown commands flip
        # self._halted with no lock-coordination, so a command that arrived
        # during the slow equity / quantize_size path above must not turn
        # into an executed order.
        with self._position_lock:
            if self._halted:
                logger.warning(
                    "ForexTrendRunner: %s entry aborted — halt flag set "
                    "between signal check and order submission", symbol,
                )
                return
            if self._positions.get(symbol) is not None:
                logger.warning(
                    "ForexTrendRunner: %s entry aborted — position appeared "
                    "between signal check and order submission", symbol,
                )
                return

        # Record pending-entry intent BEFORE the broker round-trip so a
        # concurrent BTC/equity cap check sees this in-flight forex notional
        # (audit finding H1). Cleared after success or failure below.
        from src.risk.combined_exposure import (
            record_pending_entry, clear_pending_entry,
        )
        # Reserve the EFFECTIVE size (post-consensus), not the base. See BTC
        # equivalent for full rationale (audit B3).
        record_pending_entry(self._state._db,
                             provider=self._state._provider,
                             size_pct=effective_size_pct)

        try:
            order = self._broker.submit_order(
                side="buy", qty=lots, symbol=symbol,
                order_type="market", sl=sl_price, tp=None,
            )
        except Exception as exc:
            clear_pending_entry(self._state._db, provider=self._state._provider)
            # Import deferred so adapter import doesn't pull MetaTrader5 module
            # at runner-module import time.
            from src.broker.adapter import MarketClosedError
            if isinstance(exc, MarketClosedError):
                # Quiet path — expected during weekend / holiday startup. The
                # market-hours gate above usually catches this, but a broker-
                # side maintenance close can still slip through.
                logger.info(
                    "ForexTrendRunner: %s entry skipped — market closed", symbol,
                )
                return
            logger.error("ForexTrendRunner: %s entry order failed: %s", symbol, exc)
            self._notifier.send_error(str(exc), context=f"forex_entry_{symbol}")
            return

        fill_price = order.filled_avg_price if order.filled_avg_price else price
        # Use broker's actual filled qty when available — adapter now
        # returns status="partially_filled" with order.filled_qty set when
        # the magic-scan recovers a partial fill. Persisting requested
        # `lots` would have us track more than the broker actually holds,
        # over-reporting combined exposure and over-sizing the close.
        actual_lots = (
            float(order.filled_qty) if order.filled_qty else lots
        )
        if actual_lots != lots:
            logger.warning(
                "ForexTrendRunner: %s partial fill — requested=%.4f filled=%.4f",
                symbol, lots, actual_lots,
            )
        # Hold the lock across position-write AND persist so a concurrent
        # close_position can't race a torn write that leaves DB and broker
        # disagreeing.
        with self._position_lock:
            self._positions[symbol] = {
                "entry_price": fill_price,
                "entry_atr_price": atr_price,
                "atr_stop_mult": atr_stop_mult,
                "lots": actual_lots,
                # ``size_pct`` is the authoritative exposure fraction for the
                # cross-bot combined-exposure cap check.  Forex contract_size
                # (100,000) makes lots*entry_price unreliable as a proxy.
                # Persist the EFFECTIVE (post-consensus) size: the lots above
                # were computed from it, so the base size would overstate
                # this position's real exposure by 1/multiplier (audit
                # 2026-06-09).
                "size_pct": effective_size_pct,
                "broker_ref": order.id,
                "entry_time": datetime.now(timezone.utc),
                "sl_price": sl_price,
            }
            self._persist_position(symbol)
        # Real position now persisted; clear the pending intent.
        clear_pending_entry(self._state._db, provider=self._state._provider)

        self._notifier.send_trade({
            "bot": "FOREX",
            "symbol": symbol,
            "side": "long",
            "entry_price": fill_price,
            "size": lots,
            "reason": "golden_cross",
        })
        logger.info(
            "ForexTrendRunner: %s entered LONG at %.5f (lots=%.4f broker_ref=%s)",
            symbol, fill_price, lots, order.id,
        )

    def _close_position(self, symbol: str, price: float, reason: str) -> None:
        with self._position_lock:
            pos = self._positions.get(symbol)
            if pos is None:
                return
            lots = pos["lots"]
            entry_price = pos["entry_price"]
            broker_ref = pos.get("broker_ref")
            # Snapshot the add-on (if any) before clearing state. Closed
            # after the main position so the addon's broker ticket is the
            # only remaining position when its close is submitted.
            addon_snapshot = pos.get("addon")

        # Size actually traded at entry (post-consensus, stored on the
        # position). Legacy positions without it fall back to the pair's
        # configured base size.
        size_pct = float(
            pos.get("size_pct")
            or self._pair_params[symbol].get("position_size_pct", 0.05)
        )

        # Reconcile lots against the broker. After a partial fill, manual
        # MT5 GUI adjustment, or a previously-failed close (MarketClosedError
        # leaving _positions stale), the in-memory ``lots`` can disagree
        # with what the broker actually holds. Closing the wrong qty either
        # leaves a residual position or rejects with INVALID_VOLUME. Mirror
        # the BTC runner's reconcile pattern.
        try:
            broker_pos = self._broker.get_position(symbol)
            broker_query_ok = True
        except Exception as exc:
            logger.warning(
                "ForexTrendRunner: %s get_position failed during close: %s "
                "— using in-memory lots", symbol, exc,
            )
            broker_pos = None
            broker_query_ok = False
        # Broker authoritatively flat -> the position was closed externally
        # between the signal/stop check and this close. Reconcile instead of
        # submitting a doomed close-by-ticket (rejected on real MT5 hedging
        # accounts; left untracked it spams failed-close alerts every tick).
        # Only a CLEAN None (query succeeded) is authoritative; a comms failure
        # falls through to the best-effort in-memory-lots close. The per-tick
        # reconcile in _check_stops_and_ftmo covers the stop path; this covers
        # the signal-loop death-cross and FTMO-forced close paths. Parity with
        # the BTC runner.
        if broker_query_ok and broker_pos is None:
            self._reconcile_position_closed_externally(
                symbol, {"entry_price": entry_price, "lots": lots}
            )
            return
        if (
            broker_pos is not None
            and broker_pos.qty > 0
            and abs(broker_pos.qty - lots) > 1e-9
        ):
            # Ticket guard — see BTCTrendRunner._close_position: only adopt
            # the broker volume when get_position's read is for the leg we
            # are closing; with an add-on open, positions[0] can be the
            # add-on leg (audit 2026-06-09).
            broker_ref_read = getattr(broker_pos, "ref", None)
            if (
                broker_ref_read is not None
                and broker_ref is not None
                and str(broker_ref_read) != str(broker_ref)
            ):
                logger.warning(
                    "ForexTrendRunner: %s get_position returned a different "
                    "ticket (%s) than the leg being closed (%s) — keeping "
                    "memory lots=%.4f (broker read was likely the add-on leg)",
                    symbol, broker_ref_read, broker_ref, lots,
                )
            else:
                logger.warning(
                    "ForexTrendRunner: %s lot drift on close — memory=%.4f "
                    "broker=%.4f. Using broker qty as authoritative.",
                    symbol, lots, broker_pos.qty,
                )
                lots = float(broker_pos.qty)

        logger.info(
            "ForexTrendRunner: %s closing LONG reason=%s lots=%.4f entry=%.5f current=%.5f",
            symbol, reason, lots, entry_price, price,
        )

        try:
            # Pass broker_ref so MT5 hedging-mode closes route directly via
            # close-by-ticket. Without it, a transient empty positions_get
            # response can let the close go through as a fresh opposing
            # OPEN, leaving a phantom position on the broker.
            order = self._broker.submit_order(
                side="sell", qty=lots, symbol=symbol, order_type="market",
                position_ref=broker_ref,
            )
        except Exception as exc:
            from src.broker.adapter import MarketClosedError
            if isinstance(exc, MarketClosedError):
                # Position stays open — server-side ATR SL still protects it.
                # Bot will retry the close at the next monitor tick or when
                # market re-opens.  No Discord alert.
                logger.info(
                    "ForexTrendRunner: %s close (%s) skipped — market closed; "
                    "server-side SL still active",
                    symbol, reason,
                )
                return
            logger.error(
                "ForexTrendRunner: %s close order failed (reason=%s): %s",
                symbol, reason, exc,
            )
            self._notifier.send_error(
                str(exc), context=f"forex_close_{symbol}_{reason}",
            )
            return

        fill_price = order.filled_avg_price if order.filled_avg_price else price
        pnl = (fill_price - entry_price) / entry_price * size_pct

        self._notifier.send_trade({
            "bot": "FOREX",
            "symbol": symbol,
            "side": "long",
            "entry_price": entry_price,
            "exit_price": fill_price,
            "size": lots,
            "pnl": pnl,
            "exit_reason": reason,
        })
        logger.info(
            "ForexTrendRunner: %s closed LONG at %.5f (pnl=%.2f%% reason=%s)",
            symbol, fill_price, pnl * 100, reason,
        )

        # Hold the lock across mutation AND persist so a concurrent enter
        # can't race a torn write that leaves DB and broker disagreeing.
        with self._position_lock:
            self._positions[symbol] = None
            self._persist_position(symbol)

        # Close the scale-on-profit add-on, if one was attached. Done after
        # main close + state clear so the addon ticket is the only remaining
        # position when we submit its close.
        if addon_snapshot is not None:
            self._close_addon(symbol, addon_snapshot, price, reason)

    def _close_addon(
        self, symbol: str, addon: dict, price: float, reason: str,
    ) -> None:
        """Close a scale-on-profit add-on position on ``symbol``.

        The add-on is a separate broker ticket with its own SL at the
        original main position's entry price (break-even on the add).
        It may have already closed via that SL hit; broker rejects with
        INVALID_VOLUME / position-not-found. Logged as warning, not alert.
        """
        addon_lots = float(addon.get("lots", 0.0))
        addon_entry = float(addon.get("entry_price", 0.0))
        addon_ref = addon.get("broker_ref")
        if addon_lots <= 0:
            return
        logger.info(
            "ForexTrendRunner: %s closing add-on lots=%.4f entry=%.5f "
            "current=%.5f reason=%s",
            symbol, addon_lots, addon_entry, price, reason,
        )
        try:
            order = self._broker.submit_order(
                side="sell", qty=addon_lots, symbol=symbol,
                order_type="market", position_ref=addon_ref,
            )
        except Exception as exc:
            from src.broker.adapter import MarketClosedError
            if isinstance(exc, MarketClosedError):
                logger.info(
                    "ForexTrendRunner: %s addon close skipped — market closed; "
                    "server-side break-even SL still active", symbol,
                )
                return
            # Common case: addon already closed via its own SL hit. Log and
            # continue — do NOT alert: this is expected behavior under normal
            # conditions (price retraced to entry, broker fired the BE stop).
            logger.warning(
                "ForexTrendRunner: %s addon close failed (likely already "
                "closed by server-side BE stop): %s", symbol, exc,
            )
            return
        fill_price = order.filled_avg_price if order.filled_avg_price else price
        pnl = (fill_price - addon_entry) / addon_entry if addon_entry > 0 else 0.0
        logger.info(
            "ForexTrendRunner: %s closed add-on at %.5f (pnl=%.2f%% reason=%s)",
            symbol, fill_price, pnl * 100, reason,
        )
        self._notifier.send_trade({
            "bot": "FOREX",
            "symbol": symbol,
            "side": "long",
            "entry_price": addon_entry,
            "exit_price": fill_price,
            "size": addon_lots,
            "pnl": pnl,
            "exit_reason": f"{reason}_addon",
        })

    def _check_scale_on_profit(self) -> None:
        """Scheduled job: check every pair for a scale-on-profit add-on trigger.

        Iterates all configured pairs; per-pair logic in ``_check_scale_on_profit_for``.
        Quiet returns at the top so we don't log spam every monitor tick when
        the feature is disabled or the bot is halted.
        """
        if not self._sop_enabled:
            return
        with self._position_lock:
            halted = self._halted
        if halted:
            return
        for sym in self._symbols:
            try:
                self._check_scale_on_profit_for(sym)
            except Exception:
                # An exception in one pair must not break the loop for the
                # other pairs. Per-pair errors are logged inside the helper
                # at the appropriate severity.
                logger.exception(
                    "ForexTrendRunner: %s scale-on-profit check raised", sym,
                )

    def _check_scale_on_profit_for(self, symbol: str) -> None:
        """Per-pair add-on check.

        Same guard order as the BTC bot: feature on, position open, no
        addon yet, market open, news gate clear, price clears threshold,
        combined exposure cap clear, quantized lots > 0, halt re-checked
        under lock immediately before order submission.
        """
        with self._position_lock:
            position_snapshot = (
                dict(self._positions[symbol])
                if self._positions.get(symbol) else None
            )
            disabled = symbol in self._disabled_pairs

        if disabled or position_snapshot is None:
            return
        if position_snapshot.get("addon") is not None:
            return  # at most one addon per main position

        # Forex hours: forex_runner skips during weekends. Mirror here so
        # we don't try to fire an addon during the Sat/Sun gap.
        if not _is_forex_market_open():
            return

        # Pre-close gate: same as base entries. An add-on inside the buffer
        # window opens a fresh position that would breach the FTMO 2-hour
        # rule on the upcoming Friday close.
        now = self._now_utc()
        if _within_pre_close_buffer(now, self._pre_close_buffer_minutes):
            return

        # Price-trigger check runs BEFORE the news gate so the "addon skipped"
        # log only fires when an add-on was actually eligible. Order matches
        # BTC runner. Previously the news-gate check came first and the log
        # spammed every monitor tick for any open position with no addon yet,
        # regardless of whether the price had moved enough.
        try:
            current_price = self._get_current_price(symbol)
        except Exception as exc:
            logger.warning(
                "ForexTrendRunner: %s addon price fetch failed: %s", symbol, exc,
            )
            return
        if current_price is None or current_price <= 0:
            return

        entry_price = float(position_snapshot.get("entry_price", 0.0))
        entry_atr_price = float(position_snapshot.get("entry_atr_price", 0.0))

        from src.execution.scale_on_profit import (
            addon_break_even_stop,
            addon_size_pct,
            should_trigger_addon,
        )

        # Forex bot is long-only via golden_cross_signals (returns {0, 1}).
        side = "long"
        if not should_trigger_addon(
            side, entry_price, current_price, entry_atr_price,
            threshold_atr=self._sop_threshold_atr,
        ):
            return

        # News gate: same as base entries.
        if self._news_gate is not None:
            blocked, event = self._news_gate.should_block(now)
            if blocked:
                logger.info(
                    "ForexTrendRunner: %s news gate active (%s) — addon skipped",
                    symbol, event,
                )
                return

        params = self._pair_params[symbol]
        base_size_pct = float(params.get("position_size_pct", 0.05))
        proposed_size_pct = addon_size_pct(
            base_size_pct, addon_fraction=self._sop_addon_fraction,
        )
        if proposed_size_pct <= 0:
            return

        try:
            account = self._broker.get_account()
            equity = float(account.equity)
        except Exception as exc:
            logger.error(
                "ForexTrendRunner: %s addon equity fetch failed: %s",
                symbol, exc,
            )
            return
        if equity <= 0:
            return

        # Combined exposure: pass sentinel provider so the gate counts the
        # existing main position on this pair (and all others) PLUS the
        # proposed addon size. See BTCTrendRunner for the rationale: the
        # default gate excludes ``this_provider``'s existing read assuming
        # the proposed entry replaces it; for an addon we STACK, so we
        # don't want that exclusion.
        combined_cap = float(
            self._config.get("risk", {}).get("combined_exposure_cap_pct", 0.40)
        )
        try:
            from src.risk.combined_exposure import check_combined_exposure
            allowed, combined_pct = check_combined_exposure(
                db=self._state._db,
                equity=equity,
                this_provider="mt5_forex_addon",
                this_size_pct=proposed_size_pct,
                cap_pct=combined_cap,
            )
        except Exception as exc:
            logger.error(
                "ForexTrendRunner: %s addon combined exposure check raised: "
                "%s — refusing add-on (fail-CLOSED)", symbol, exc,
            )
            return
        if not allowed:
            logger.info(
                "ForexTrendRunner: %s combined %.2f%% would breach cap %.2f%% "
                "with %.2f%% add-on — skipping",
                symbol, combined_pct * 100, combined_cap * 100,
                proposed_size_pct * 100,
            )
            return

        addon_lots = self._broker.quantize_size(
            size_frac=proposed_size_pct, equity=equity,
            price=current_price, symbol=symbol,
        )
        if addon_lots == 0.0:
            logger.warning(
                "ForexTrendRunner: %s addon lots quantized to 0 — skipping",
                symbol,
            )
            return

        addon_sl = addon_break_even_stop(side, entry_price)
        if addon_sl <= 0 or addon_sl >= current_price:
            logger.error(
                "ForexTrendRunner: %s addon SL=%.5f not below current=%.5f "
                "— refusing addon", symbol, addon_sl, current_price,
            )
            return

        logger.info(
            "ForexTrendRunner: %s scale-on-profit triggered — entry=%.5f "
            "current=%.5f atr=%.5f profit=%.5f addon_lots=%.4f addon_sl=%.5f",
            symbol, entry_price, current_price, entry_atr_price,
            current_price - entry_price, addon_lots, addon_sl,
        )

        with self._position_lock:
            if self._halted:
                logger.warning(
                    "ForexTrendRunner: %s addon aborted — halt set during check",
                    symbol,
                )
                return
            if self._positions.get(symbol) is None:
                logger.warning(
                    "ForexTrendRunner: %s addon aborted — main position closed during check",
                    symbol,
                )
                return
            if self._positions[symbol].get("addon") is not None:
                logger.warning(
                    "ForexTrendRunner: %s addon aborted — addon appeared during check",
                    symbol,
                )
                return

        try:
            order = self._broker.submit_order(
                side="buy", qty=addon_lots, symbol=symbol,
                order_type="market", sl=addon_sl, tp=None,
            )
        except Exception as exc:
            from src.broker.adapter import MarketClosedError
            if isinstance(exc, MarketClosedError):
                logger.info(
                    "ForexTrendRunner: %s addon skipped — market closed", symbol,
                )
                return
            logger.error(
                "ForexTrendRunner: %s addon order failed: %s", symbol, exc,
            )
            self._notifier.send_error(
                str(exc), context=f"forex_addon_{symbol}",
            )
            return

        fill_price = order.filled_avg_price if order.filled_avg_price else current_price
        actual_lots = float(order.filled_qty) if order.filled_qty else addon_lots

        addon_record = {
            "entry_price": fill_price,
            "lots": actual_lots,
            "broker_ref": order.id,
            "entry_time": datetime.now(timezone.utc),
            "sl_price": addon_sl,
            "size_pct": proposed_size_pct,
        }

        with self._position_lock:
            if self._positions.get(symbol) is None:
                logger.warning(
                    "ForexTrendRunner: %s addon filled but main is now flat "
                    "— submitting orphan close on ticket=%s",
                    symbol, order.id,
                )
                try:
                    self._broker.submit_order(
                        side="sell", qty=actual_lots, symbol=symbol,
                        order_type="market", position_ref=order.id,
                    )
                except Exception:
                    logger.exception(
                        "ForexTrendRunner: %s addon orphan close failed", symbol,
                    )
                return
            self._positions[symbol]["addon"] = addon_record
            self._persist_position(symbol)

        self._notifier.send_trade({
            "bot": "FOREX",
            "symbol": symbol,
            "side": "long",
            "entry_price": fill_price,
            "size": actual_lots,
            "reason": "scale_on_profit_addon",
        })
        logger.info(
            "ForexTrendRunner: %s addon attached at %.5f (lots=%.4f broker_ref=%s)",
            symbol, fill_price, actual_lots, order.id,
        )

    # ------------------------------------------------------------------
    # Intent persistence (per-symbol dashboard signal)
    # ------------------------------------------------------------------

    def _persist_last_intent(
        self,
        symbol: str,
        bars,
        current_signal: int,
        position_snapshot: dict | None,
        *,
        degraded_reason: str | None = None,
    ) -> None:
        """Persist a per-symbol last_intent JSON for the dashboard.

        State key: ``mt5_forex:last_intent:{symbol}``. Failures inside
        ``write_intent`` are swallowed by that helper, so intent persistence
        cannot abort a signal check.

        When ``degraded_reason`` is supplied, writes a ``flat`` intent with that
        reason verbatim regardless of position/halt state. Used by the early
        returns in ``_check_signal`` so the dashboard does not show a stale
        intent during outages (bar-fetch failure, insufficient history,
        yfinance fallback while flat, market closed).
        """
        from src.broker.intent import build_intent, write_intent

        # Snapshot halted under the position lock. Without this the method
        # could write a "long"/"flat" intent that contradicts a halt that
        # arrived between this thread's checks — the dashboard would then
        # display direction inconsistent with the actual halted state.
        with self._position_lock:
            halted = self._halted

        params = self._pair_params.get(symbol, {})
        fast_window = int(params.get("fast_ma_window", 50))
        slow_window = int(params.get("slow_ma_window", 200))
        next_check = f"{self._signal_hour:02d}:{self._signal_minute:02d}"
        state_key = f"mt5_forex:last_intent:{symbol}"

        if degraded_reason is not None:
            intent = build_intent(
                direction="flat",
                reason=degraded_reason,
                next_check_utc=next_check,
            )
            write_intent(self._state, state_key, intent)
            return

        # Default MA values when bars are missing (halted path) or rolling
        # computation fails.  build_intent is still called so the dashboard
        # always has a fresh snapshot.
        fast_ma_now = 0.0
        slow_ma_now = 0.0
        if bars is not None:
            try:
                fast_ma_now = float(
                    bars["close"].rolling(fast_window).mean().iloc[-1]
                )
                slow_ma_now = float(
                    bars["close"].rolling(slow_window).mean().iloc[-1]
                )
            except Exception:
                fast_ma_now = 0.0
                slow_ma_now = 0.0

        if halted:
            # Prefer the persisted halt_reason+halt_time diagnostic over
            # the legacy generic copy. The halt is bot-wide so all symbols
            # render the same diagnostic message.
            halt_reason_persisted = (
                self._state.get_state("mt5_forex:halt_reason") or ""
            )
            halt_time_persisted = (
                self._state.get_state("mt5_forex:halt_time") or ""
            )
            if halt_reason_persisted:
                reason_msg = f"Halted: {halt_reason_persisted}"
                if halt_time_persisted:
                    reason_msg = f"{reason_msg} (at {halt_time_persisted})"
            else:
                reason_msg = "Forex bot halted (kill switch or MT5 disconnect)"
            intent = build_intent(
                direction="halted",
                reason=reason_msg,
                next_check_utc=next_check,
            )
        elif position_snapshot is not None:
            entry = position_snapshot.get("entry_price", 0.0)
            intent = build_intent(
                direction="held_long",
                reason=(
                    f"Holding long {symbol} from {entry:.5f}; "
                    f"fast MA {fast_ma_now:.5f} vs slow MA {slow_ma_now:.5f}"
                ),
                key_metric={"name": "fast_ma", "value": fast_ma_now, "fmt": "price"},
                threshold={"name": "slow_ma", "value": slow_ma_now, "fmt": "price"},
                next_check_utc=next_check,
            )
        else:
            if current_signal == 1:
                direction = "long"
                reason = (
                    f"Golden cross {symbol} -- fast MA {fast_ma_now:.5f} above "
                    f"slow MA {slow_ma_now:.5f}"
                )
            else:
                direction = "flat"
                reason = (
                    f"{symbol}: fast MA {fast_ma_now:.5f} vs slow MA "
                    f"{slow_ma_now:.5f} -- no crossover"
                )
            intent = build_intent(
                direction=direction,
                reason=reason,
                key_metric={"name": "fast_ma", "value": fast_ma_now, "fmt": "price"},
                threshold={"name": "slow_ma", "value": slow_ma_now, "fmt": "price"},
                next_check_utc=next_check,
            )
        write_intent(self._state, state_key, intent)

    def _check_atr_stop(self, symbol: str, current_price: float) -> None:
        # Snapshot under the position lock so a concurrent _close_position
        # (death-cross / kill-switch) can't nil the dict between the
        # existence check and the .get("sl_price") access.
        with self._position_lock:
            raw = self._positions.get(symbol)
            pos = dict(raw) if raw else None
        if pos is None:
            return

        sl_price = pos.get("sl_price")
        if sl_price is None:
            atr_price = pos["entry_atr_price"]
            atr_mult = pos.get(
                "atr_stop_mult",
                float(self._pair_params[symbol].get("atr_stop_mult", 4.0)),
            )
            sl_price = pos["entry_price"] - atr_mult * atr_price

        if current_price <= sl_price:
            logger.info(
                "ForexTrendRunner: %s ATR stop fired — current=%.5f stop=%.5f",
                symbol, current_price, sl_price,
            )
            self._close_position(symbol, current_price, reason="atr_stop")

    # ------------------------------------------------------------------
    # FTMO compliance
    # ------------------------------------------------------------------

    def _enforce_ftmo(self) -> bool:
        if self._ftmo is None:
            return True

        try:
            equity = float(self._broker.get_account().equity)
            self._ftmo_consecutive_fetch_failures = 0
        except Exception as exc:
            self._ftmo_consecutive_fetch_failures += 1
            logger.error(
                "ForexTrendRunner: equity fetch failed in FTMO check (%d consecutive): %s",
                self._ftmo_consecutive_fetch_failures, exc,
            )
            # After 3 consecutive failures we cannot confirm the FTMO floor;
            # fail-closed by halting. Operator clears halt after broker recovers.
            if self._ftmo_consecutive_fetch_failures >= 3:
                self._notifier.send_error(
                    f"Forex FTMO gate: {self._ftmo_consecutive_fetch_failures} "
                    f"consecutive equity-fetch failures (last: {exc}). "
                    "Halting to fail-closed — operator must clear halt to resume.",
                    context="forex_ftmo_fetch_fail",
                )
                self._set_halted()
                return False
            return True

        if not self._ftmo.check_overall_limit(equity):
            logger.error(
                "ForexTrendRunner: FTMO overall loss limit hit (equity=%.2f)", equity
            )
            self._notifier.send_error(
                f"FTMO overall loss limit hit (forex bot) — equity={equity:.2f}. "
                "Bot halted. Operator must clear halt to resume.",
                context="forex_ftmo_overall",
            )
            self._close_all_open("ftmo_overall_limit")
            self._set_halted()
            return False

        if not self._ftmo.check_daily_limit(equity):
            logger.error(
                "ForexTrendRunner: FTMO daily loss limit hit (equity=%.2f)", equity
            )
            self._notifier.send_error(
                f"FTMO daily loss limit hit (forex bot) — equity={equity:.2f}. "
                "Bot halted. Operator must clear halt to resume.",
                context="forex_ftmo_daily",
            )
            self._close_all_open("ftmo_daily_limit")
            self._set_halted()
            return False

        return True

    def _close_all_open(self, reason: str) -> None:
        """Close every open pair (used on FTMO trip and kill_switch)."""
        for sym in self._symbols:
            with self._position_lock:
                pos = self._positions.get(sym)
            if pos is None:
                continue
            price = self._get_current_price(sym) or pos.get("entry_price", 0.0)
            self._close_position(sym, price, reason=reason)

    def _set_halted(self, reason: str | None = None) -> None:
        """Persist halt flag (and optional diagnostic) to KV store.

        ``reason`` is persisted to ``mt5_forex:halt_reason`` with an ISO
        timestamp at ``mt5_forex:halt_time``. Dashboard reads both for the
        operator-facing diagnostic instead of the legacy generic message.
        """
        # Persist-first ordering (audit M6) — see btc_runner._set_halted.
        from datetime import datetime, timezone
        try:
            self._state.set_state(_HALTED_KEY, "1")
            if reason:
                self._state.set_state("mt5_forex:halt_reason", reason)
                self._state.set_state(
                    "mt5_forex:halt_time",
                    datetime.now(timezone.utc).isoformat(),
                )
        except Exception as exc:
            logger.error("ForexTrendRunner: could not persist halt flag: %s", exc)
        self._halted = True

    def _ftmo_daily_baseline_reset(self) -> None:
        """Sync FTMO daily baseline. Same single-source pattern as BTC bot:
        read the equity-bot's canonical baseline rather than calling
        get_account independently — three concurrent reads can diverge
        and leave each bot's daily-loss gate on a different reference.
        """
        if self._ftmo is None or self._ftmo_store is None:
            return
        # Freshness guard (audit H4) — see btc_runner._ftmo_daily_baseline_reset
        # for the rationale.
        import time as _time
        equity: float | None = None
        try:
            from src.risk.ftmo_compliance import FTMOStateStore as _Store
            equity_store = _Store(self._state._db, provider="mt5")
            for _attempt in range(5):
                equity, age = equity_store.load_prev_day_close_with_age()
                if equity is not None and (age is None or age < 600.0):
                    break
                logger.warning(
                    "ForexTrendRunner: equity-bot baseline stale (age=%s) — "
                    "retrying in 1s (attempt %d/5)",
                    f"{age:.0f}s" if age is not None else "unknown",
                    _attempt + 1,
                )
                _time.sleep(1.0)
                equity = None
        except Exception as exc:
            logger.warning(
                "ForexTrendRunner: could not read equity-bot baseline: %s — "
                "falling back to direct get_account()", exc,
            )
        if equity is None:
            try:
                _acct = self._broker.get_account()
                # FTMO references BALANCE at midnight; equity fallback if unset.
                equity = float(
                    _acct.balance if _acct.balance and _acct.balance > 0 else _acct.equity
                )
            except Exception as exc:
                logger.error(
                    "ForexTrendRunner: FTMO baseline reset: get_account failed: %s",
                    exc,
                )
                return
            # Direct fallback means the equity bot did not write the canonical
            # baseline. BTC and forex now use a private equity reading taken
            # ~1-2 minutes after the equity bot would have written its value;
            # the three bots' floors can diverge. Alert loudly.
            logger.error(
                "ForexTrendRunner: FTMO baseline reset using DIRECT FALLBACK "
                "(equity=%.2f) — equity bot did not write canonical baseline. "
                "BTC and forex bots may diverge from equity bot's floor.",
                equity,
            )
            try:
                self._notifier.send_error(
                    f"Forex FTMO baseline fell back to direct get_account "
                    f"(equity={equity:.2f}). Equity bot's 00:00 reset was "
                    "not persisted — bots may now have diverging FTMO "
                    "floors. Investigate equity bot status.",
                    context="forex_ftmo_baseline_fallback",
                )
            except Exception:
                logger.exception("notifier failed on baseline fallback")
        else:
            logger.info(
                "ForexTrendRunner: FTMO baseline reset (synced from equity bot): "
                "equity=%.2f", equity,
            )
        self._ftmo_store.save_prev_day_close(equity)
        self._ftmo.update_daily_baseline(equity)

    # ------------------------------------------------------------------
    # Bar / price fetching (per symbol)
    # ------------------------------------------------------------------

    def _fetch_daily_bars_with_source(
        self, symbol: str
    ) -> tuple[pd.DataFrame | None, bool]:
        lookback_days = 400
        start = datetime.now(timezone.utc) - timedelta(days=lookback_days)

        bars: pd.DataFrame | None = None
        mt5_fetch_error: str | None = None
        try:
            bars = self._broker.get_bars(
                symbol=symbol, timeframe=self._timeframe, start=start,
            )
        except Exception as exc:
            mt5_fetch_error = str(exc)
            logger.warning(
                "ForexTrendRunner: %s MT5 fetch raised: %s — trying yfinance",
                symbol, exc,
            )

        # MT5 includes the current FORMING daily bar; the fast MAs (5/20,
        # 10/30) flip intraday on the partial close, producing whipsaw
        # entries/exits the completed-close backtests never make (audit
        # 2026-06-09, same mechanism quantified on BTC at 2.6x round-trips).
        # Signals use settled bars only. On weekends the last bar is
        # Friday's COMPLETED bar (dated before "today"), so it is kept.
        if bars is not None and len(bars) > 0:
            bars = drop_forming_daily_bar(bars, self._server_today())

        if bars is not None and len(bars) >= _MIN_BARS_FOR_SIGNAL:
            return bars, False

        if mt5_fetch_error is None:
            logger.info(
                "ForexTrendRunner: %s MT5 returned %d bars (need %d) — falling back to yfinance",
                symbol, len(bars) if bars is not None else 0, _MIN_BARS_FOR_SIGNAL,
            )

        try:
            import yfinance as yf
            yf_sym = _to_yfinance_symbol(symbol)
            yf_bars = yf.Ticker(yf_sym).history(
                period="2y", interval="1d", auto_adjust=False,
            )
            if yf_bars is None or len(yf_bars) == 0:
                logger.error(
                    "ForexTrendRunner: %s yfinance returned empty (%s)", symbol, yf_sym
                )
                return bars, False
            yf_bars = yf_bars.reset_index()
            yf_bars.columns = [str(c).lower() for c in yf_bars.columns]
            if "date" in yf_bars.columns:
                yf_bars = yf_bars.rename(columns={"date": "timestamp"})
            elif "datetime" in yf_bars.columns:
                yf_bars = yf_bars.rename(columns={"datetime": "timestamp"})
            for col in ("open", "high", "low", "close"):
                if col not in yf_bars.columns:
                    logger.error(
                        "ForexTrendRunner: %s yfinance missing column %s", symbol, col
                    )
                    return bars, False
            # Drop yfinance's partial current-day row — settled bars only,
            # same as the MT5 path. yfinance daily rows are UTC-dated.
            yf_bars = drop_forming_daily_bar(
                yf_bars, datetime.now(timezone.utc).date(),
            )
            logger.info(
                "ForexTrendRunner: %s yfinance returned %d settled bars (%s)",
                symbol, len(yf_bars), yf_sym,
            )
            return yf_bars, True
        except Exception as exc:
            logger.error("ForexTrendRunner: %s yfinance fallback failed: %s", symbol, exc)
            return bars, False

    def _server_today(self):
        """Current calendar date on the broker server's clock.

        MT5 bar timestamps are server wall-clock values (labeled UTC by
        the SDK), so the forming-bar check must compare against the
        server's date. Falls back to Europe/Prague (FTMO) on a missing or
        bad config value. Mirrors BTCTrendRunner._server_today.
        """
        from zoneinfo import ZoneInfo
        tz_name = (
            (self._config.get("broker", {}).get("mt5", {}) or {})
            .get("server_tz", "Europe/Prague")
        )
        try:
            tz = ZoneInfo(tz_name)
        except Exception:
            tz = ZoneInfo("Europe/Prague")
        return datetime.now(tz).date()

    def _get_current_price(self, symbol: str) -> float | None:
        try:
            pos = self._broker.get_position(symbol)
            if pos is not None and pos.current_price:
                return float(pos.current_price)
        except Exception:
            pass

        try:
            start = datetime.now(timezone.utc) - timedelta(hours=2)
            bars = self._broker.get_bars(symbol=symbol, timeframe="H1", start=start)
            if bars is not None and len(bars) > 0:
                return float(bars["close"].iloc[-1])
        except Exception as exc:
            logger.warning(
                "ForexTrendRunner: %s could not fetch current price: %s", symbol, exc
            )
        return None

    # ------------------------------------------------------------------
    # State persistence
    # ------------------------------------------------------------------

    def _persist_position(self, symbol: str) -> None:
        """Persist a per-symbol position dict, including any nested addon.

        Serializes the addon's entry_time alongside the main one so JSON
        round-trip works after an addon is attached.
        """
        key = f"{_POSITION_KEY_PREFIX}{symbol}"
        pos = self._positions.get(symbol)
        if pos is None:
            self._state.set_state(key, "")
            return
        data = dict(pos)
        entry_time = data.get("entry_time")
        if isinstance(entry_time, datetime):
            data["entry_time"] = entry_time.isoformat()
        addon = data.get("addon")
        if isinstance(addon, dict):
            addon_copy = dict(addon)
            addon_et = addon_copy.get("entry_time")
            if isinstance(addon_et, datetime):
                addon_copy["entry_time"] = addon_et.isoformat()
            data["addon"] = addon_copy
        self._state.set_state(key, json.dumps(data))

    def _restore_state(self) -> None:
        if self._state.get_state(_HALTED_KEY) == "1":
            self._halted = True
            logger.warning(
                "ForexTrendRunner: FTMO halt flag detected — bot is halted. "
                "Operator must clear '%s' to resume.", _HALTED_KEY,
            )

        # Rehydrate manual-pause flag — survives restart so an operator-
        # paused bot stays paused if the supervisor restarts.
        if self._state.get_state(_PAUSED_KEY) == "1":
            self._paused = True
            logger.warning(
                "ForexTrendRunner: manual-pause flag detected — new entries "
                "blocked. Dashboard Resume button clears '%s'.", _PAUSED_KEY,
            )

        for sym in self._symbols:
            raw = self._state.get_state(f"{_POSITION_KEY_PREFIX}{sym}")
            if not raw:
                continue
            try:
                data = json.loads(raw)
                if "entry_time" in data and data["entry_time"]:
                    data["entry_time"] = datetime.fromisoformat(data["entry_time"])
                # Rehydrate addon entry_time too (best-effort: bad ISO falls
                # back to a string, which doesn't break the runner).
                addon = data.get("addon")
                if isinstance(addon, dict) and addon.get("entry_time"):
                    try:
                        addon["entry_time"] = datetime.fromisoformat(addon["entry_time"])
                    except (TypeError, ValueError):
                        pass
                self._positions[sym] = data
                addon_msg = ""
                if isinstance(data.get("addon"), dict):
                    addon_msg = " (with active scale-on-profit add-on)"
                logger.info(
                    "ForexTrendRunner: restored %s position entry=%.5f lots=%.4f%s",
                    sym, data.get("entry_price", 0.0), data.get("lots", 0.0),
                    addon_msg,
                )
            except Exception as exc:
                logger.warning(
                    "ForexTrendRunner: could not restore %s position: %s", sym, exc
                )
                self._positions[sym] = None

    # ------------------------------------------------------------------
    # Control bus polling
    # ------------------------------------------------------------------

    def _poll_control(self) -> None:
        if self._control_bus is None:
            return
        try:
            pending = self._control_bus.claim_pending(target="forex")
        except Exception:
            logger.exception("ForexTrendRunner: control_bus.claim_pending failed")
            return
        for cmd in pending:
            self._handle_control_command(cmd)

    def _handle_control_command(self, cmd) -> None:
        handlers = {
            "kill_switch": self._cmd_kill_switch,
            "close_position": self._cmd_close_position,
            "pause": self._cmd_pause,
            "resume": self._cmd_resume,
            "shutdown": self._cmd_shutdown,
        }
        handler = handlers.get(cmd.command)
        if handler is None:
            self._control_bus.mark_failed(cmd.id, f"unknown command: {cmd.command}")
            return
        try:
            result = handler(cmd)
            self._control_bus.mark_completed(cmd.id, result)
            logger.info(
                "ForexTrendRunner: control command %s (#%d): %s",
                cmd.command, cmd.id, result,
            )
        except Exception as exc:
            logger.exception("ForexTrendRunner: control command %s failed", cmd.command)
            self._control_bus.mark_failed(cmd.id, str(exc))

    def _cmd_kill_switch(self, cmd) -> str:
        self._set_halted()
        open_count = sum(1 for p in self._positions.values() if p is not None)
        if open_count > 0:
            self._close_all_open("kill_switch")
            return f"halted and {open_count} position(s) closed"
        return "halted (no open positions)"

    def _cmd_close_position(self, cmd) -> str:
        open_count = sum(1 for p in self._positions.values() if p is not None)
        if open_count == 0:
            return "no open positions"
        self._close_all_open("control_close")
        return f"{open_count} position(s) closed"

    def _cmd_pause(self, cmd) -> str:
        """Block new forex entries until a Resume command. Per-pair stop
        monitoring (ATR stop, B6 add-on, FTMO compliance) continues."""
        try:
            self._state.set_state(_PAUSED_KEY, "1")
        except Exception as exc:
            logger.error("ForexTrendRunner: could not persist paused flag: %s", exc)
        self._paused = True
        return "paused"

    def _cmd_resume(self, cmd) -> str:
        """Clear the manual-pause flag. Refuses if the bot is in a hard
        halt (FTMO trip / kill switch) — operator must clear that
        separately."""
        if self._halted:
            raise RuntimeError(
                "bot is halted (FTMO or kill switch); clear mt5_forex:halted "
                "before resume"
            )
        try:
            self._state.set_state(_PAUSED_KEY, "")
        except Exception as exc:
            logger.error("ForexTrendRunner: could not clear paused flag: %s", exc)
        self._paused = False
        return "resumed"

    def _cmd_shutdown(self, cmd) -> str:
        logger.info("ForexTrendRunner: shutdown command received — stopping scheduler")
        if self._scheduler is not None:
            self._scheduler.shutdown(wait=False)
        return "shutdown initiated"


# ---------------------------------------------------------------------------
# Startup reconciliation — module-level for testability
# ---------------------------------------------------------------------------

def reconcile_forex_startup(
    runner: ForexTrendRunner,
    *,
    price_tolerance_bps: float = 25.0,
    qty_tolerance: float = 0.01,
) -> dict[str, tuple[str, str]]:
    """Compare each pair's restored DB position against the live broker position.

    Returns a dict ``{symbol: (status, message)}`` with one entry per configured
    symbol. Status values mirror reconcile_btc_startup: "ok" / "clear_db" / "halt".
    The caller (forex_main) iterates and reacts: log+continue for ok, clear DB
    for clear_db, alert+sys.exit for halt.
    """
    results: dict[str, tuple[str, str]] = {}
    for sym in runner._symbols:
        try:
            broker_pos = runner._broker.get_position(sym)
        except Exception as exc:
            results[sym] = (
                "halt",
                f"reconcile_forex_startup({sym}): broker.get_position failed: {exc}",
            )
            continue

        saved_pos = runner._positions.get(sym)

        if saved_pos is None and broker_pos is None:
            results[sym] = ("ok", "")
            continue

        if saved_pos is None and broker_pos is not None:
            results[sym] = (
                "halt",
                (
                    f"Broker holds {broker_pos.side} {broker_pos.qty} lots {sym} @ "
                    f"{broker_pos.avg_entry_price} but DB has no position. "
                    "Halting startup. Close in MT5 GUI or update DB manually, then restart."
                ),
            )
            continue

        if saved_pos is not None and broker_pos is None:
            results[sym] = (
                "clear_db",
                f"DB has {sym} position but broker reports flat — clearing DB position",
            )
            continue

        saved_price = float(saved_pos.get("entry_price", 0.0))
        broker_price = float(broker_pos.avg_entry_price or 0.0)
        if broker_price > 0 and saved_price > 0:
            bps = abs(broker_price - saved_price) / saved_price * 10_000
            if bps > price_tolerance_bps:
                results[sym] = (
                    "halt",
                    (
                        f"{sym} entry price mismatch: broker={broker_price:.5f} "
                        f"DB={saved_price:.5f} ({bps:.1f} bps > {price_tolerance_bps} bps). "
                        "Halting startup — reconcile manually."
                    ),
                )
                continue

        saved_lots = float(saved_pos.get("lots", 0.0))
        broker_lots = float(broker_pos.qty or 0.0)
        if abs(broker_lots - saved_lots) > qty_tolerance:
            results[sym] = (
                "halt",
                (
                    f"{sym} lots mismatch: broker={broker_lots:.4f} "
                    f"DB={saved_lots:.4f} (delta {abs(broker_lots - saved_lots):.4f} "
                    f"> {qty_tolerance}). Halting startup — reconcile manually."
                ),
            )
            continue

        results[sym] = ("ok", "")

    return results
