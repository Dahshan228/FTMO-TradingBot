from __future__ import annotations

"""Live runner for the BTC golden-cross trend strategy.

Rule-based, no LightGBM. BTC trades 24/7 so there are no NYSE market-hours
gates or news blackout windows. The runner polls daily bars from MT5 (with a
yfinance fallback when MT5 returns too few bars), computes the 50d/200d MA
crossover signal, and manages one long position at a time.

Scheduling:
  - Every ``monitoring_interval_min`` minutes: MTM check, ATR stop, FTMO gate.
  - Hourly: re-fetch daily bars, recompute signal, issue entry/exit if needed.
  - Daily at ``signal_check_hour_utc``:``signal_check_minute_utc`` UTC: same
    as hourly check but also logs the fresh daily bar summary.

State isolation:
  - StateManager is constructed with provider="mt5_btc" so positions and risk
    PnL are kept separate from the equity bot (which uses provider="mt5").
  - FTMOCompliance reads current account equity from MT5 each check; both bots
    share the same MT5 account so the combined P&L is naturally visible.

Position sizing:
  - Lots = broker.quantize_size(size_frac=position_size_pct, equity, price).
  - If quantize_size returns 0.0, the position would be below MT5's minimum lot;
    skip entry and log a warning.

Stop logic:
  - ATR stop: compute 14-bar daily ATR at entry; close if price drops more than
    atr_stop_mult * ATR_value_in_price_terms below entry.
  - Death cross: close when 50d MA crosses below 200d MA.
  - No take-profit price target -- we exit on the death cross or ATR stop.

Halt semantics:
  - When an FTMO limit (daily or overall) trips, ``self._halted`` is set to True
    and persisted to the KV store (key ``mt5_btc:halted``).  No new entries are
    allowed until the flag is manually cleared by the operator.  The bot does
    NOT auto-clear the halt -- operator must restart the process or run a SQL
    UPDATE / control-bus command to resume.
"""

import logging
import threading
from datetime import datetime, timedelta, timezone
from typing import TYPE_CHECKING

# H5: position-dict thread-safety (see _position_lock usage throughout)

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

_MIN_BARS_FOR_SIGNAL = 200  # need at least slow_ma_window bars

# Key used to persist FTMO halt across process restarts.
_HALTED_KEY = "mt5_btc:halted"
# Key used to persist manual pause across process restarts. Distinct from
# halt: pause blocks NEW entries but lets existing-position monitoring
# (ATR stop, FTMO compliance) continue. Operator-cleared via the dashboard
# Resume button.
_PAUSED_KEY = "mt5_btc:paused"


class BTCTrendRunner:
    """APScheduler-based live runner for the BTC golden-cross strategy."""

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
        # News gate — blocks entries near high-impact macro events (FOMC,
        # CPI, NFP, BoJ, BoE, ECB rate decisions). Audit found that prior
        # to this wiring the BTC bot traded BoJ/Fed days unaware. Existing
        # entries are not affected; only fresh entries are gated.
        self._news_gate = news_gate

        btc_cfg = config["broker"]["btc"]
        self._symbol: str = btc_cfg["symbol"]
        self._timeframe: str = btc_cfg.get("timeframe", "D1")
        # Audit H8: required strategy keys must be present. The legacy
        # behaviour silently defaulted missing keys to the PRE-2026-05-03 SLOW
        # config (0.10/3.0/50/200), trading a totally different strategy
        # than the operator intended. Fail-loud: refuse to start when a key
        # is missing so config drift surfaces immediately instead of as
        # quiet performance divergence weeks later.
        _required_btc_keys = (
            "position_size_pct", "atr_stop_mult", "fast_ma_window", "slow_ma_window",
        )
        _missing = [k for k in _required_btc_keys if k not in btc_cfg]
        if _missing:
            raise RuntimeError(
                f"BTCTrendRunner: settings.yaml broker.btc is missing required "
                f"keys {_missing}. Refusing to launch with implicit defaults — "
                f"would silently trade a stale strategy. Restore the keys from "
                f"the documented Wave 2B config and try again."
            )
        self._position_size_pct: float = float(btc_cfg["position_size_pct"])
        self._atr_stop_mult: float = float(btc_cfg["atr_stop_mult"])
        self._fast_window: int = int(btc_cfg["fast_ma_window"])
        self._slow_window: int = int(btc_cfg["slow_ma_window"])
        self._signal_hour: int = int(btc_cfg.get("signal_check_hour_utc", 0))
        self._signal_minute: int = int(btc_cfg.get("signal_check_minute_utc", 15))
        self._monitor_interval: int = int(btc_cfg.get("monitoring_interval_min", 5))
        # H2: inner-ring per-position kill switch (4% unrealized loss on position).
        self._inner_kill_pct: float = float(btc_cfg.get("inner_kill_pct", 0.04))

        # Scale-on-profit add-on (Wave 2A research, 2026-05-08). When the
        # main long position's unrealized profit clears threshold_atr ATR
        # units, the bot adds addon_fraction × original_size_pct to the
        # position with the add-on's stop set at the original entry price
        # (break-even on the add). Disabled by default; opt in per
        # environment via settings.yaml broker.btc.scale_on_profit.
        sop_cfg = btc_cfg.get("scale_on_profit", {}) or {}
        self._sop_enabled: bool = bool(sop_cfg.get("enabled", False))
        self._sop_threshold_atr: float = float(sop_cfg.get("threshold_atr", 1.0))
        self._sop_addon_fraction: float = float(sop_cfg.get("addon_fraction", 0.5))
        # Lock the MAIN position's stop to entry price (break-even) when the
        # same +threshold_atr trigger fires. Companion to the addon — both
        # protections activate on a single signal. Backtest (2026-05-11)
        # shows +$310/yr live at $100K composed with B6, 0pp DD impact.
        # Independent of B6 addon cap-gate outcome — even if combined-exposure
        # denies the addon, the main SL still moves. Default OFF so legacy
        # configs are unchanged; opt in per-environment via settings.yaml.
        self._lock_main_at_be: bool = bool(sop_cfg.get("lock_main_at_be", False))

        # In-memory state: None when flat, dict when long.
        # Keys: entry_price (float), entry_atr_price (float), lots (float),
        #       broker_ref (str | None), entry_time (datetime).
        self._position: dict | None = None
        self._running = False
        self._stop_event = threading.Event()

        # H5: position-dict lock — protects read-then-write sequences across
        # concurrent APScheduler threads.  Broker calls (submit_order, get_bars)
        # are made OUTSIDE the lock to avoid holding it for seconds at a time.
        self._position_lock = threading.Lock()

        # BLOCKING-1: persistent halt flag — set when FTMO limit trips, never
        # auto-cleared.  Operator must restart the process or manually clear the
        # ``mt5_btc:halted`` KV row to resume.
        self._halted: bool = False

        # Manual-pause flag — set via dashboard "Pause" command. Blocks new
        # entries but keeps stop-monitoring active. Persisted to
        # ``mt5_btc:paused`` so it survives a process restart; restored by
        # ``_restore_state``.
        self._paused: bool = False

        # Counts consecutive equity-fetch failures inside _enforce_ftmo. A
        # one-shot transient blip (e.g. websocket reconnect) is acceptable to
        # ride through fail-open, but a sustained outage means we cannot
        # confirm the FTMO floor is intact — at that point we must fail-closed
        # rather than keep accepting entries blind. Threshold defaults to 3
        # consecutive failures (~3 monitor intervals) to give the broker time
        # to recover from a brief disconnect without halting on every blip.
        self._ftmo_consecutive_fetch_failures: int = 0
        # Consecutive failures of _get_current_price() in stop-checking.
        # If price keeps failing, ATR stop and inner-ring kill cannot fire —
        # the bot would silently ride a real drawdown. Halt after N failures.
        self._consecutive_price_fetch_failures: int = 0
        # Consecutive raises in _check_mt5_connection's is_connected() call.
        # A persistent exception here defeats the entire MT5-health watchdog
        # (it just warns-and-returns). Halt after N consecutive raises.
        self._consecutive_conn_check_failures: int = 0
        # Consecutive observations of broker.is_connected() returning False.
        # A 60-second blip (terminal restart, momentary network) shouldn't
        # require manual halt-clear. Halt after N consecutive observations,
        # mirroring the conn-check-raise pattern above.
        self._consecutive_disconnect_observations: int = 0

        # Scheduler reference stored so _cmd_shutdown can stop it.
        self._scheduler = None

        # Restore any persisted state across restarts.
        self._restore_state()

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def start(self) -> None:
        """Start the APScheduler loop and block until interrupted."""
        from apscheduler.schedulers.blocking import BlockingScheduler
        from zoneinfo import ZoneInfo

        logger.info(
            "BTCTrendRunner starting: symbol=%s fast=%d slow=%d "
            "size_pct=%.0f%% atr_stop=%.1fx monitor=%dmin",
            self._symbol, self._fast_window, self._slow_window,
            self._position_size_pct * 100, self._atr_stop_mult,
            self._monitor_interval,
        )

        scheduler = BlockingScheduler(timezone="UTC")
        self._scheduler = scheduler

        # MTM / stop / FTMO check every N minutes.
        scheduler.add_job(
            self._check_stops_and_ftmo,
            "interval",
            minutes=self._monitor_interval,
            id="btc_monitor",
        )

        # Signal check every hour (re-fetch bars, recompute MA, enter/exit).
        scheduler.add_job(
            self._check_signal,
            "interval",
            hours=1,
            id="btc_hourly_signal",
        )

        # Fresh daily-bar signal at configured UTC time. Grace = 1h: a brief
        # supervisor restart around the signal moment must not silently skip
        # that day's audit log of the fresh daily bar.
        scheduler.add_job(
            self._daily_signal_check,
            "cron",
            hour=self._signal_hour,
            minute=self._signal_minute,
            id="btc_daily_signal",
            misfire_grace_time=3600,
        )

        # FTMO daily baseline sync at 00:01 Europe/Prague — 1 minute after
        # the equity bot's canonical reset (00:00 midnight CE(S)T) so the saved
        # value is available when BTC reads it. With this offset BTC reads the
        # equity bot's value via FTMOStateStore.load_prev_day_close()
        # instead of calling get_account independently. Falls back to
        # direct get_account if the equity bot baseline isn't present.
        scheduler.add_job(
            self._ftmo_daily_baseline_reset,
            "cron",
            hour=0,
            minute=1,
            timezone=ZoneInfo("Europe/Prague"),
            id="btc_ftmo_daily_baseline_reset",
            misfire_grace_time=3600,
        )

        # BLOCKING-5: control-bus polling every 5 seconds.
        if self._control_bus is not None:
            # Reap any commands stuck in 'executing' from a prior crash so
            # the dashboard audit log doesn't show them frozen forever and
            # the operator's last command isn't lost.
            try:
                reaped = self._control_bus.reap_stuck(target="btc")
                if reaped:
                    logger.warning(
                        "BTCTrendRunner: reaped %d stuck control command(s) "
                        "left in 'executing' from a prior crash", reaped,
                    )
            except Exception as exc:
                logger.error("BTCTrendRunner: reap_stuck failed: %s", exc)
            scheduler.add_job(
                self._poll_control,
                "interval",
                seconds=5,
                id="btc_control_poll",
            )

        # H3: MT5 connection health check every 60 seconds.  Sets _halted and
        # alerts on disconnect; the process keeps running so the supervisor can
        # decide whether to restart based on the exit code.
        scheduler.add_job(
            self._check_mt5_connection,
            "interval",
            seconds=60,
            id="btc_mt5_health",
        )

        # Scale-on-profit add-on: same cadence as the MTM monitor since the
        # check is purely a price comparison and a quick combined-exposure
        # gate. Only scheduled when the feature is enabled in config — keeps
        # the scheduler job graph identical for legacy deployments.
        if self._sop_enabled:
            scheduler.add_job(
                self._check_scale_on_profit,
                "interval",
                minutes=self._monitor_interval,
                id="btc_scale_on_profit",
            )

        # Daily snapshot redundancy: also fires from BTC bot at 22:05 UTC
        # (≈ 17:05 ET), 5 min offset from equity bot to avoid simultaneous
        # MT5 history fetches. Snapshot writes are idempotent (PK on
        # snapshot_date+provider, position_id) so duplicate runs from
        # multiple bots same day are safe — first writer wins on closed
        # trades, last writer wins on the day's account-state row. Without
        # this, an equity bot crash would silently stop the ledger even
        # while BTC + forex keep trading.
        scheduler.add_job(
            self._daily_snapshot,
            "cron",
            hour=22,
            minute=5,
            id="btc_daily_snapshot",
            misfire_grace_time=3600,
        )

        self._running = True
        try:
            scheduler.start()
        except (KeyboardInterrupt, SystemExit):
            logger.info("BTCTrendRunner: shutdown requested")
        finally:
            self._running = False
            scheduler.shutdown(wait=False)
            self._scheduler = None

    # ------------------------------------------------------------------
    # Scheduled jobs
    # ------------------------------------------------------------------

    def _daily_signal_check(self) -> None:
        """Run once per day at the configured UTC time for a fresh daily-bar check."""
        # BLOCKING-1: skip if halted.
        if self._halted:
            logger.info("BTCTrendRunner: halted — skipping daily signal check")
            return
        logger.info("BTCTrendRunner: daily signal check at %s UTC", datetime.now(timezone.utc).strftime("%H:%M"))
        self._check_signal(log_bars=True)

    def _daily_snapshot(self) -> None:
        """Snapshot account state + closed trades. Best-effort; never raises.

        Redundant with the equity bot's own snapshot job — both bots write
        to the same idempotent tables. If equity is down (which has happened
        multiple times during paper testing) BTC + forex keep the ledger
        flowing on their own.
        """
        try:
            from scripts.daily_snapshot import run as run_snapshot
            import MetaTrader5 as mt5
        except ImportError as exc:
            logger.warning("BTC daily snapshot skipped — import failed: %s", exc)
            return
        try:
            result = run_snapshot(self._state._db, mt5)
            if result.get("snapshot_written"):
                logger.info(
                    "BTC daily snapshot persisted: %d new closed trades",
                    result.get("trades_inserted", 0),
                )
        except Exception:
            logger.exception("BTC daily snapshot failed")

    def _check_mt5_connection(self) -> None:
        """H3: Periodic MT5 connection health check (every 60 s).

        If the broker reports disconnected, set _halted, persist, alert, and
        log.  The process stays alive so the supervisor doesn't restart us
        mid-check — when MT5 reconnects the operator clears the halt manually
        via the dashboard or SQL.
        """
        if self._halted:
            return  # Already halted for another reason; nothing more to do.
        try:
            connected = self._broker.is_connected()
            self._consecutive_conn_check_failures = 0
        except Exception as exc:
            self._consecutive_conn_check_failures += 1
            logger.warning(
                "BTCTrendRunner: MT5 health check raised (%d consecutive): %s",
                self._consecutive_conn_check_failures, exc,
            )
            if self._consecutive_conn_check_failures >= 3:
                # Persistent is_connected() raise means the watchdog itself
                # is broken — we can't trust subsequent ticks. Fail-closed.
                logger.error(
                    "BTCTrendRunner: %d consecutive MT5 health-check raises "
                    "— halting fail-closed.",
                    self._consecutive_conn_check_failures,
                )
                try:
                    self._notifier.send_error(
                        f"BTC bot: {self._consecutive_conn_check_failures} "
                        f"consecutive MT5 health-check raises (last: {exc}). "
                        "Halting fail-closed.",
                        context="btc_mt5_health_raise",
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
                "BTCTrendRunner: MT5 broker reports disconnected "
                "(%d consecutive)",
                self._consecutive_disconnect_observations,
            )
            if self._consecutive_disconnect_observations < 3:
                # Transient blip — don't halt yet. Counter will reset on next
                # successful is_connected().
                return
            logger.error(
                "BTCTrendRunner: %d consecutive MT5 disconnect observations "
                "— halting fail-closed.",
                self._consecutive_disconnect_observations,
            )
            self._notifier.send_error(
                f"BTC bot: MT5 connection lost ("
                f"{self._consecutive_disconnect_observations} consecutive "
                "checks). Bot halted. Operator must clear halt after MT5 "
                "reconnects.",
                context="btc_mt5_disconnect",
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

    def _check_signal(self, *, log_bars: bool = False, _from_yfinance: bool = False) -> None:
        """Fetch daily bars, compute crossover, and enter or exit as needed."""
        # Stamp last_signal_check immediately so the dashboard can prove
        # the runner is actually polling. Dashboard reads this key; the
        # runner historically never wrote it, leaving the operator with
        # no observable confirmation that hourly/daily checks were firing.
        try:
            self._state.set_state(
                "mt5_btc:last_signal_check",
                datetime.now(timezone.utc).isoformat(),
            )
        except Exception:
            pass
        # H5: read snapshot under lock; do all broker I/O outside lock.
        with self._position_lock:
            halted = self._halted
            position_snapshot = dict(self._position) if self._position else None

        # BLOCKING-1: skip if halted.
        if halted:
            logger.info("BTCTrendRunner: halted — skipping signal check")
            # Persist halted intent even though the actual signal check is skipped
            # so the dashboard reflects the halt state.
            self._persist_last_intent(
                bars=None, current_signal=0, position_snapshot=position_snapshot
            )
            return

        try:
            bars, from_yfinance = self._fetch_daily_bars_with_source()
        except Exception as exc:
            logger.error("BTCTrendRunner: bar fetch failed: %s", exc)
            self._notifier.send_error(str(exc), context="btc_bar_fetch")
            self._persist_last_intent(
                bars=None,
                current_signal=0,
                position_snapshot=position_snapshot,
                degraded_reason="BTC bot degraded: bar fetch failed",
            )
            return

        if bars is None or len(bars) < _MIN_BARS_FOR_SIGNAL:
            bar_count = len(bars) if bars is not None else 0
            logger.warning(
                "BTCTrendRunner: insufficient bars (%d < %d) — skipping signal",
                bar_count, _MIN_BARS_FOR_SIGNAL,
            )
            self._persist_last_intent(
                bars=None,
                current_signal=0,
                position_snapshot=position_snapshot,
                degraded_reason="BTC bot degraded: insufficient bar history",
            )
            return

        # BLOCKING-4: if we fell back to yfinance AND do not yet have enough
        # MT5 bars, skip entry decisions.  Stop monitoring for an open position
        # is still useful (ATR check), but we must not ENTER using yfinance
        # prices because yfinance BTC-USD differs from FTMO BTCUSD.sim by
        # 0.5-2%, making the SL wrong basis at the broker.
        if from_yfinance and position_snapshot is None:
            logger.warning(
                "BTCTrendRunner: BTC signal degraded — insufficient MT5 history "
                "(got %d bars via yfinance fallback, need %d from broker). "
                "Skipping entry decisions until MT5 catches up.",
                len(bars), self._slow_window,
            )
            self._persist_last_intent(
                bars=None,
                current_signal=0,
                position_snapshot=position_snapshot,
                degraded_reason=(
                    "BTC bot degraded: MT5 history insufficient, "
                    "yfinance fallback only"
                ),
            )
            return

        if log_bars:
            latest = bars.iloc[-1]
            logger.info(
                "BTCTrendRunner: latest daily bar close=%.2f high=%.2f low=%.2f (%s)",
                latest["close"], latest["high"], latest["low"],
                latest.get("timestamp", "?"),
            )

        signals = golden_cross_signals(bars, self._fast_window, self._slow_window)
        current_signal = int(signals.iloc[-1]) if not pd.isna(signals.iloc[-1]) else 0

        # Compute ATR for stop sizing at entry.
        atr_series = _atr_pct(bars["close"], bars["high"], bars["low"], window=14)
        current_atr_pct = float(atr_series.iloc[-1]) if not pd.isna(atr_series.iloc[-1]) else 0.0
        current_price = float(bars["close"].iloc[-1])
        # ATR in price terms (used for stop).
        atr_price = current_atr_pct * current_price

        if position_snapshot is None:
            if current_signal == 1:
                self._enter_long(current_price, atr_price)
        else:
            if current_signal == 0:
                logger.info(
                    "BTCTrendRunner: death cross detected — closing position "
                    "(entry=%.2f current=%.2f)", position_snapshot["entry_price"], current_price
                )
                self._close_position(current_price, reason="death_cross")

        # Persist the bot's current intent for the dashboard.
        self._persist_last_intent(bars, current_signal, position_snapshot)

        # Publish direction to cross-bot consensus store. The BTC bot is
        # long-only, so direction = current signal (0 or 1). Best-effort:
        # publication failures don't block the bot.
        try:
            from src.risk.consensus_sizing import publish_direction
            publish_direction(self._state._db, self._state._provider,
                              1 if current_signal == 1 else 0)
        except Exception as exc:
            logger.warning("BTCTrendRunner: consensus direction publish failed: %s", exc)

    def _check_stops_and_ftmo(self) -> None:
        """Check ATR stop, inner-ring kill switch, and FTMO gates."""
        with self._position_lock:
            position_snapshot = dict(self._position) if self._position else None

        if position_snapshot is None and self._ftmo is None:
            return  # Nothing to do when flat and no compliance check.

        # Always check FTMO compliance when a position is open.
        if not self._enforce_ftmo():
            return  # Already handled inside _enforce_ftmo (closes if needed).

        with self._position_lock:
            position_snapshot = dict(self._position) if self._position else None
        if position_snapshot is None:
            return

        # Reconcile broker-side closures regardless of feed health. If the
        # broker is authoritatively flat while we still hold a position, the
        # server-side SL (or a manual/external close) fired. Clear the phantom
        # instead of managing a position that no longer exists -- otherwise it
        # blocks BTC re-entry and inflates the cross-bot combined-exposure read
        # (blocking the equity/forex bots) until the next restart. Mirrors
        # ForexTrendRunner._check_stops_and_ftmo. The adapter RAISES on a comms
        # failure and returns None only when genuinely flat, so only a clean
        # None triggers the reconcile; an exception means "can't confirm" and
        # we manage normally (the price-fetch branch below handles a real
        # outage). This also covers the healthy-feed case the in-branch
        # reconcile below could not reach.
        try:
            broker_flat = self._broker.get_position(self._symbol) is None
        except Exception:
            broker_flat = False  # can't confirm; treat as a genuine outage
        if broker_flat:
            self._reconcile_position_closed_externally(position_snapshot)
            return

        # Fetch current price outside the lock.
        try:
            current_price = self._get_current_price()
        except Exception as exc:
            logger.error("BTCTrendRunner: price fetch failed: %s", exc)
            current_price = None

        if current_price is None:
            # Distinguish "can't price an open position" (a real outage worth
            # halting on) from "the position is already gone" (benign). The
            # adapter RAISES on a comms failure and returns None only when the
            # broker is authoritatively flat, so a clean None here means our
            # server-side SL (or a manual/external close) fired -- there is
            # nothing left to protect. Reconcile to flat instead of halting.
            try:
                broker_flat = self._broker.get_position(self._symbol) is None
            except Exception:
                broker_flat = False  # can't confirm; treat as a genuine outage
            if broker_flat:
                self._reconcile_position_closed_externally(position_snapshot)
                return
            self._consecutive_price_fetch_failures += 1
            if self._consecutive_price_fetch_failures >= 3:
                # Stops cannot fire without a current price; we'd silently
                # ride a real drawdown. Fail-closed by halting.
                logger.error(
                    "BTCTrendRunner: %d consecutive price fetch failures — "
                    "halting fail-closed (stops cannot evaluate).",
                    self._consecutive_price_fetch_failures,
                )
                try:
                    self._notifier.send_error(
                        f"BTC bot: {self._consecutive_price_fetch_failures} "
                        "consecutive price-fetch failures. Stops cannot fire. "
                        "Halting fail-closed. Operator must clear halt after "
                        "broker recovers.",
                        context="btc_price_fetch_fail",
                    )
                except Exception:
                    logger.exception("notifier failed on price-fetch-fail halt")
                self._set_halted(
                    reason=(
                        f"{self._consecutive_price_fetch_failures} consecutive "
                        "price-fetch failures (stops cannot evaluate)"
                    )
                )
            return
        # Successful fetch resets the counter.
        self._consecutive_price_fetch_failures = 0

        # H2: inner-ring kill switch — fire before ATR stop in extreme moves.
        # Computes unrealized loss as fraction of position notional; closes
        # immediately if it exceeds inner_kill_pct (default 4%).
        entry_price = position_snapshot.get("entry_price", 0.0)
        if entry_price > 0 and current_price < entry_price:
            unrealized_loss_pct = (entry_price - current_price) / entry_price
            if unrealized_loss_pct >= self._inner_kill_pct:
                logger.error(
                    "BTCTrendRunner: inner-ring kill switch fired — "
                    "unrealized loss %.2f%% >= threshold %.2f%% "
                    "(entry=%.2f current=%.2f)",
                    unrealized_loss_pct * 100,
                    self._inner_kill_pct * 100,
                    entry_price,
                    current_price,
                )
                self._notifier.send_error(
                    f"BTC inner-ring kill switch: unrealized loss "
                    f"{unrealized_loss_pct:.2%} >= {self._inner_kill_pct:.2%} "
                    f"(entry={entry_price:.2f} current={current_price:.2f}). "
                    "Closing position immediately.",
                    context="btc_inner_kill",
                )
                self._close_position(current_price, reason="inner_kill_switch")
                return

        self._check_atr_stop(current_price)

    def _reconcile_position_closed_externally(self, position_snapshot: dict) -> None:
        """Clear in-memory state when the broker reports flat but we still
        hold a position -- the server-side SL (or a manual/external close)
        fired while the price feed was unavailable.

        Mirrors ``reconcile_btc_startup``'s ``clear_db`` outcome for the
        running loop: the broker is authoritative, so we do not fabricate a
        fill price or P&L (the daily snapshot captures the actual closed trade
        from MT5). We notify so the operator sees the exit in real time, reset
        the price-fetch failure counter, and go flat -- the same end state as
        if the bot's own ATR stop had fired.
        """
        with self._position_lock:
            if self._position is None:
                return  # a concurrent close already cleared it
            self._position = None
            self._persist_position()
        self._consecutive_price_fetch_failures = 0
        entry_price = position_snapshot.get("entry_price", 0.0)
        lots = position_snapshot.get("lots", 0.0)
        logger.info(
            "BTCTrendRunner: broker reports flat while we held a position "
            "(entry=%.2f lots=%.4f) — server-side SL or external close fired; "
            "reconciling to flat.", entry_price, lots,
        )
        try:
            self._notifier.send_error(
                f"BTC position closed externally (server-side SL or manual "
                f"close): entry={entry_price:.2f} lots={lots:.4f}. Bot "
                "reconciled to flat — not an error, no action needed.",
                context="btc_position_reconciled_flat",
            )
        except Exception:
            logger.exception("notifier failed on reconcile-flat notice")

    # ------------------------------------------------------------------
    # Entry / exit
    # ------------------------------------------------------------------

    def _enter_long(self, price: float, atr_price: float) -> None:
        """Submit a buy order and persist the new position.

        H4: checks combined account-level exposure before entering.
        H5: broker I/O (get_account, submit_order) happens outside the lock.
        Lock is acquired only to write the new _position after the fill.
        News gate: blocks entries within ±block_minutes of high-impact
        events. Existing positions are not affected — exits stay armed.
        Manual pause: blocks new entries until the dashboard Resume button
        clears ``mt5_btc:paused``.
        """
        # Manual-pause gate — operator paused the bot via the dashboard.
        # Existing positions keep monitoring stops; new entries are blocked
        # until a Resume command clears the flag.
        if self._paused:
            logger.info("BTCTrendRunner: paused — entry skipped")
            return

        # News gate — cheaper than fetching equity, and an entry blocked by
        # the gate doesn't need any further work. Fail-closed behavior is
        # inside should_block (returns blocked=True with
        # event_name="calendar_unavailable" on missing/corrupt calendar).
        if self._news_gate is not None:
            now = datetime.now(timezone.utc)
            blocked, event = self._news_gate.should_block(now)
            if blocked:
                logger.info(
                    "BTCTrendRunner: news gate active (%s) — entry skipped",
                    event,
                )
                return

        try:
            account = self._broker.get_account()
            equity = float(account.equity)
        except Exception as exc:
            logger.error("BTCTrendRunner: could not fetch equity for sizing: %s", exc)
            return

        # H4: combined exposure cap.
        combined_cap = float(
            self._config.get("risk", {}).get("combined_exposure_cap_pct", 0.40)
        )
        try:
            from src.risk.combined_exposure import check_combined_exposure
            allowed, combined_pct = check_combined_exposure(
                db=self._state._db,
                equity=equity,
                this_provider=self._state._provider,
                this_size_pct=self._position_size_pct,
                cap_pct=combined_cap,
            )
        except Exception as exc:
            # Fail-CLOSED: an exposure check failure leaves the cap silently
            # disabled if we allow entry. Refusing entry on a transient DB
            # blip costs at most a missed signal; allowing it can stack
            # uncapped exposure across all bots and breach FTMO.
            logger.error(
                "BTCTrendRunner: combined exposure check raised: %s — "
                "refusing entry (fail-CLOSED)", exc,
            )
            self._notifier.send_error(
                f"BTC: combined exposure check failed: {exc}",
                context="btc_combined_exposure",
            )
            return

        if not allowed:
            logger.warning(
                "BTCTrendRunner: combined exposure %.2f%% would exceed cap %.2f%% "
                "— skipping BTC entry",
                combined_pct * 100, combined_cap * 100,
            )
            return

        # Consensus sizing — modulate this entry's size by cross-bot direction
        # agreement. Reads other bots' current direction states; the entering
        # bot's intent overrides its own stored direction. Enabled flag lives
        # under risk.consensus_sizing_enabled in settings.yaml.
        consensus_enabled = bool(
            self._config.get("risk", {}).get("consensus_sizing_enabled", False)
        )
        # Fail-CLOSED on exception: consensus is a defensive layer (designed
        # for -16.4% MaxDD reduction). A kv glitch should not silently disable
        # it. The _safe wrapper returns the most-defensive 0.50x multiplier
        # rather than risking full-size during the glitch.
        from src.risk.consensus_sizing import compute_consensus_multiplier_safe
        mult = compute_consensus_multiplier_safe(
            db=self._state._db,
            this_provider=self._state._provider,
            this_direction=1,  # BTC entering long
            enabled=consensus_enabled,
        )
        effective_size_pct = self._position_size_pct * mult
        if mult < 1.0:
            logger.info(
                "BTCTrendRunner: consensus sizing applies multiplier %.2f → "
                "effective size %.2f%%", mult, effective_size_pct * 100,
            )

        lots = self._broker.quantize_size(
            size_frac=effective_size_pct,
            equity=equity,
            price=price,
        )
        if lots == 0.0:
            logger.warning(
                "BTCTrendRunner: size below min lot — skipping entry "
                "(equity=%.2f price=%.2f size_pct=%.2f%%)",
                equity, price, effective_size_pct * 100,
            )
            return

        # SL attached at entry: entry_price - atr_stop_mult * ATR_price.
        sl_price = price - self._atr_stop_mult * atr_price
        if sl_price <= 0:
            # Degenerate ATR (extreme volatility, ATR > 50% of price). Without
            # a valid client-side SL we'd have only the inner-kill (4%) as
            # protection, and we'd also be unable to pass the SL to the
            # broker. Refuse the entry rather than open an unprotected
            # position that may gap past inner-kill before the next tick.
            logger.error(
                "BTCTrendRunner: ATR-derived SL=%.2f <= 0 (extreme "
                "volatility) — refusing to enter unprotected position",
                sl_price,
            )
            self._notifier.send_error(
                "BTC: ATR-derived SL <= 0; refused entry to avoid naked position",
                context="btc_atr_degenerate",
            )
            return

        logger.info(
            "BTCTrendRunner: golden cross — entering LONG symbol=%s lots=%.4f "
            "price=%.2f sl=%.2f atr_price=%.4f",
            self._symbol, lots, price, sl_price or 0.0, atr_price,
        )

        # Re-check halt + position state under lock immediately before order
        # submission. Kill_switch / shutdown commands flip self._halted with
        # no lock-coordination, so a command that arrived during the slow
        # equity / quantize_size path above must not turn into an executed
        # order. Window remaining after this gate: only the broker round-trip
        # itself; any kill_switch firing during submit_order will catch the
        # resulting position via _close_all_open afterward.
        with self._position_lock:
            if self._halted:
                logger.warning(
                    "BTCTrendRunner: entry aborted — halt flag set "
                    "between signal check and order submission"
                )
                return
            if self._position is not None:
                logger.warning(
                    "BTCTrendRunner: entry aborted — position appeared "
                    "between signal check and order submission"
                )
                return

        # Record pending-entry intent BEFORE the broker round-trip so a
        # concurrent forex/equity cap check sees BTC's in-flight notional
        # (audit finding H1). Cleared after success or failure below.
        from src.risk.combined_exposure import (
            record_pending_entry, clear_pending_entry,
        )
        # Reserve the EFFECTIVE size (post-consensus), not the base. Reserving
        # base would project BTC at 15% during the broker round-trip when the
        # actual order is sized at 7.5% under consensus shrink — falsely
        # blocking legitimate parallel forex/equity entries.
        record_pending_entry(self._state._db,
                             provider=self._state._provider,
                             size_pct=effective_size_pct)

        try:
            order = self._broker.submit_order(
                side="buy",
                qty=lots,
                symbol=self._symbol,
                order_type="market",
                sl=sl_price,
                tp=None,
            )
        except Exception as exc:
            clear_pending_entry(self._state._db, provider=self._state._provider)
            from src.broker.adapter import MarketClosedError
            if isinstance(exc, MarketClosedError):
                # FTMO crypto can close briefly for daily maintenance / holidays.
                # Quiet skip — bot retries at the next signal tick.
                logger.info("BTCTrendRunner: entry skipped — market closed")
                return
            logger.error("BTCTrendRunner: entry order failed: %s", exc)
            self._notifier.send_error(str(exc), context="btc_entry")
            return

        fill_price = order.filled_avg_price if order.filled_avg_price else price
        # Use broker's actual filled qty when available — adapter now
        # returns status="partially_filled" with order.filled_qty when the
        # magic-scan recovers a partial fill. Persisting requested `lots`
        # would have us track more than the broker actually holds, over-
        # reporting combined exposure and over-sizing the close.
        actual_lots = (
            float(order.filled_qty) if order.filled_qty else lots
        )
        if actual_lots != lots:
            logger.warning(
                "BTCTrendRunner: partial fill — requested=%.4f filled=%.4f",
                lots, actual_lots,
            )
        # Hold the lock across position-write AND persist so a concurrent
        # close_position can't race a torn write. Persistence is fast (one
        # SQLite UPSERT) so the lock window is short.
        with self._position_lock:
            self._position = {
                "entry_price": fill_price,
                "entry_atr_price": atr_price,
                "lots": actual_lots,
                # Size actually traded (post-consensus). Exit P&L reporting
                # uses this, not the base position_size_pct — under a 0.5x
                # consensus multiplier the base would overstate P&L 2x.
                "size_pct": effective_size_pct,
                "broker_ref": order.id,
                "entry_time": datetime.now(timezone.utc),
                "sl_price": sl_price,
            }
            self._persist_position()
        # Real position now persisted; clear the pending intent so the next
        # cap read sees only the persisted row (not double-counted).
        clear_pending_entry(self._state._db, provider=self._state._provider)

        self._notifier.send_trade({
            "bot": "BTC",
            "side": "long",
            "entry_price": fill_price,
            "size": lots,
            "reason": "golden_cross",
        })
        logger.info(
            "BTCTrendRunner: entered LONG at %.2f (lots=%.4f broker_ref=%s)",
            fill_price, lots, order.id,
        )

    def _close_position(self, price: float, reason: str) -> None:
        """Submit a sell (close) order and clear persisted position.

        H5: reads a snapshot under lock, submits order outside lock, then
        clears _position under lock.

        Lot reconciliation: prefer the broker's reported volume over the
        in-memory dict. After a partial fill or a previously-failed close
        (e.g., MarketClosedError), the dict's ``lots`` can drift from
        what the broker actually holds. Using the broker's qty as
        authoritative prevents over- or under-closing.
        """
        with self._position_lock:
            if self._position is None:
                return
            lots = self._position["lots"]
            entry_price = self._position["entry_price"]
            broker_ref = self._position.get("broker_ref")
            # Size actually traded at entry (post-consensus). Legacy
            # positions persisted before size_pct existed fall back to the
            # configured base size.
            size_pct = float(
                self._position.get("size_pct") or self._position_size_pct
            )
            # Snapshot the add-on (if any) before clearing state so we can
            # close it after the main position is flat. Server-side break-even
            # SL on the addon may have already fired; _close_addon handles
            # the "already closed" case gracefully.
            addon_snapshot = self._position.get("addon")

        # Reconcile lots against the broker. If the broker reports a
        # different volume (partial fill, manual adjustment), trust the
        # broker — closing the wrong qty either leaves a residual position
        # or rejects with INVALID_VOLUME.
        try:
            broker_pos = self._broker.get_position(self._symbol)
            broker_query_ok = True
        except Exception as exc:
            logger.warning(
                "BTCTrendRunner: get_position failed during close: %s "
                "— using in-memory lots", exc,
            )
            broker_pos = None
            broker_query_ok = False
        # Broker authoritatively flat -> the position was closed externally
        # between the signal/stop check and this close. Reconcile instead of
        # submitting a doomed close-by-ticket (rejected on real MT5 hedging
        # accounts; left untracked it spams failed-close alerts every tick and
        # leaves the phantom in memory). Only a CLEAN None (query succeeded) is
        # authoritative; a comms failure falls through to the best-effort
        # in-memory-lots close. Covers the death-cross and FTMO-forced close
        # paths that the per-tick reconcile in _check_stops_and_ftmo cannot
        # always pre-empt.
        if broker_query_ok and broker_pos is None:
            self._reconcile_position_closed_externally(
                {"entry_price": entry_price, "lots": lots}
            )
            return
        if broker_pos is not None and broker_pos.qty > 0 and abs(broker_pos.qty - lots) > 1e-9:
            # Only adopt the broker's volume when the read is for OUR
            # ticket. On hedging accounts get_position returns positions[0],
            # which with a scale-on-profit add-on open can be the ADD-ON
            # leg — adopting its smaller volume would shrink the main
            # close-by-ticket and leave a residual unmanaged main leg
            # (audit 2026-06-09). ref=None (adapter without tickets) keeps
            # the legacy adopt behavior.
            broker_ref_read = getattr(broker_pos, "ref", None)
            if (
                broker_ref_read is not None
                and broker_ref is not None
                and str(broker_ref_read) != str(broker_ref)
            ):
                logger.warning(
                    "BTCTrendRunner: get_position returned a different ticket "
                    "(%s) than the leg being closed (%s) — keeping memory "
                    "lots=%.4f (broker read was likely the add-on leg)",
                    broker_ref_read, broker_ref, lots,
                )
            else:
                logger.warning(
                    "BTCTrendRunner: lot drift on close — memory=%.4f broker=%.4f. "
                    "Using broker qty as authoritative.",
                    lots, broker_pos.qty,
                )
                lots = float(broker_pos.qty)

        logger.info(
            "BTCTrendRunner: closing LONG reason=%s lots=%.4f entry=%.2f current=%.2f",
            reason, lots, entry_price, price,
        )

        try:
            # Pass broker_ref so MT5 hedging-mode closes route directly via
            # close-by-ticket — see note in forex_runner._close_position.
            order = self._broker.submit_order(
                side="sell",
                qty=lots,
                symbol=self._symbol,
                order_type="market",
                position_ref=broker_ref,
            )
        except Exception as exc:
            from src.broker.adapter import MarketClosedError
            if isinstance(exc, MarketClosedError):
                # Position stays open; server-side ATR SL still active.
                logger.info(
                    "BTCTrendRunner: close (%s) skipped — market closed; "
                    "server-side SL still active", reason,
                )
                return
            logger.error("BTCTrendRunner: close order failed (reason=%s): %s", reason, exc)
            self._notifier.send_error(str(exc), context=f"btc_close_{reason}")
            return

        fill_price = order.filled_avg_price if order.filled_avg_price else price
        pnl = (fill_price - entry_price) / entry_price * size_pct

        self._notifier.send_trade({
            "bot": "BTC",
            "side": "long",
            "entry_price": entry_price,
            "exit_price": fill_price,
            "size": lots,
            "pnl": pnl,
            "exit_reason": reason,
        })
        logger.info(
            "BTCTrendRunner: closed LONG at %.2f (pnl=%.2f%% reason=%s)",
            fill_price, pnl * 100, reason,
        )

        # Hold the lock across mutation AND persist so a concurrent enter
        # can't race a torn write that leaves DB and broker disagreeing.
        with self._position_lock:
            self._position = None
            self._persist_position()

        # Close the scale-on-profit add-on, if one was attached. Done after
        # main close + state clear so the addon is the only remaining position
        # by the time we submit its close — simplifies broker reconciliation
        # if either close fails.
        if addon_snapshot is not None:
            self._close_addon(addon_snapshot, price, reason)

    def _close_addon(self, addon: dict, price: float, reason: str) -> None:
        """Close a scale-on-profit add-on position.

        The add-on is a separate broker ticket with its own SL at the
        original position's entry price (break-even). It may have already
        closed via that SL hit; in that case the broker rejects the close
        and we log + clear state without escalating.

        Called from ``_close_position`` after the main position is flat.
        Errors here do not roll back the main close — the main position
        is already closed when this runs, and a stale addon row is benign
        (combined-exposure reads will report the addon notional until the
        next ``_persist_position`` writes a clean state, which happens on
        the next entry).
        """
        addon_lots = float(addon.get("lots", 0.0))
        addon_entry = float(addon.get("entry_price", 0.0))
        addon_ref = addon.get("broker_ref")
        if addon_lots <= 0:
            return
        logger.info(
            "BTCTrendRunner: closing add-on lots=%.4f entry=%.2f current=%.2f reason=%s",
            addon_lots, addon_entry, price, reason,
        )
        try:
            order = self._broker.submit_order(
                side="sell",
                qty=addon_lots,
                symbol=self._symbol,
                order_type="market",
                position_ref=addon_ref,
            )
        except Exception as exc:
            from src.broker.adapter import MarketClosedError
            if isinstance(exc, MarketClosedError):
                logger.info(
                    "BTCTrendRunner: addon close (%s) skipped — market closed; "
                    "server-side break-even SL still active", reason,
                )
                return
            # Common case: addon already closed via its own SL hit. The broker
            # returns INVALID_VOLUME / position-not-found. Log and continue —
            # do NOT alert: this is expected behavior under normal conditions
            # (price retraced to entry, broker fired the addon's BE stop).
            logger.warning(
                "BTCTrendRunner: addon close failed (likely already closed by "
                "server-side BE stop): %s", exc,
            )
            return
        fill_price = order.filled_avg_price if order.filled_avg_price else price
        pnl = (fill_price - addon_entry) / addon_entry if addon_entry > 0 else 0.0
        logger.info(
            "BTCTrendRunner: closed add-on at %.2f (pnl=%.2f%% reason=%s)",
            fill_price, pnl * 100, reason,
        )
        self._notifier.send_trade({
            "bot": "BTC",
            "side": "long",
            "entry_price": addon_entry,
            "exit_price": fill_price,
            "size": addon_lots,
            "pnl": pnl,
            "exit_reason": f"{reason}_addon",
        })

    def _check_scale_on_profit(self) -> None:
        """Scheduled job: fire a scale-on-profit add-on when the trigger hits.

        Runs at the same cadence as the MTM monitor (default 5 minutes).
        Fires at most one add-on per main position. Order of guards:

          1. Feature flag enabled
          2. Bot not halted
          3. Main position open and no add-on already attached
          4. Current price retrievable
          5. ``should_trigger_addon`` returns True (price ≥ entry + N ATR)
          6. News gate not blocking entries (same posture as a base entry)
          7. Combined exposure cap permits the additional add-on size
          8. Quantized addon lots > 0 (otherwise below MT5 min lot)

        Any guard failing → quiet return (no log spam every 5 min). The
        single Discord notification on success goes through send_trade with
        reason="scale_on_profit_addon" so the dashboard can distinguish
        addons from base entries.
        """
        if not self._sop_enabled:
            return

        with self._position_lock:
            halted = self._halted
            position_snapshot = dict(self._position) if self._position else None

        if halted or position_snapshot is None:
            return

        # Quick exit if all possible actions on this position have already
        # been taken. When lock_main_at_be is off, "main_be_done" is True by
        # convention (no action to take).
        addon_done = position_snapshot.get("addon") is not None
        main_be_done = (
            position_snapshot.get("main_be_fired", False)
            if self._lock_main_at_be
            else True
        )
        if addon_done and main_be_done:
            return

        try:
            current_price = self._get_current_price()
        except Exception as exc:
            logger.warning("BTCTrendRunner: addon price fetch failed: %s", exc)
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

        # BTC bot is long-only; if that ever changes, derive side from the
        # position dict.
        side = "long"

        if not should_trigger_addon(
            side, entry_price, current_price, entry_atr_price,
            threshold_atr=self._sop_threshold_atr,
        ):
            return

        # Wave 2B (2026-05-11): main-position BE move.
        # Fires INDEPENDENTLY of the addon path — if combined-exposure denies
        # the addon, the main SL still moves. Fail-soft: if modify_stops
        # raises, the flag is NOT set, so the next monitor cycle retries.
        if self._lock_main_at_be and not main_be_done:
            self._move_main_to_break_even(position_snapshot, entry_price)

        # Addon flow short-circuit: if the addon already fired (possibly on a
        # prior tick where main BE was the only action left), don't re-run
        # the addon submission path.
        if addon_done:
            return

        # News gate: same as a base entry. An add-on is essentially a fresh
        # market order, so it's appropriate to gate it on macro events.
        if self._news_gate is not None:
            now = datetime.now(timezone.utc)
            blocked, event = self._news_gate.should_block(now)
            if blocked:
                logger.info(
                    "BTCTrendRunner: news gate active (%s) — addon skipped",
                    event,
                )
                return

        proposed_size_pct = addon_size_pct(
            self._position_size_pct, addon_fraction=self._sop_addon_fraction,
        )
        if proposed_size_pct <= 0:
            return

        try:
            account = self._broker.get_account()
            equity = float(account.equity)
        except Exception as exc:
            logger.error("BTCTrendRunner: addon equity fetch failed: %s", exc)
            return
        if equity <= 0:
            return

        # Combined exposure cap.
        #
        # check_combined_exposure normally excludes the caller's own existing
        # position from the read (it assumes ``this_size_pct`` REPLACES the
        # existing position — that's right for a fresh entry). For an add-on,
        # the new size STACKS on top of the existing main position, so the
        # main position MUST be counted. We pass a sentinel provider string
        # ("mt5_btc_addon") so the gate counts BTC's existing main read AND
        # the proposed addon size, giving the correct stacked total.
        combined_cap = float(
            self._config.get("risk", {}).get("combined_exposure_cap_pct", 0.40)
        )
        try:
            from src.risk.combined_exposure import check_combined_exposure
            allowed, combined_pct = check_combined_exposure(
                db=self._state._db,
                equity=equity,
                this_provider="mt5_btc_addon",
                this_size_pct=proposed_size_pct,
                cap_pct=combined_cap,
            )
        except Exception as exc:
            logger.error(
                "BTCTrendRunner: addon combined exposure check raised: %s — "
                "refusing add-on (fail-CLOSED)", exc,
            )
            return
        if not allowed:
            logger.info(
                "BTCTrendRunner: combined exposure %.2f%% would breach cap "
                "%.2f%% with %.2f%% add-on — skipping (main retained)",
                combined_pct * 100, combined_cap * 100, proposed_size_pct * 100,
            )
            return

        addon_lots = self._broker.quantize_size(
            size_frac=proposed_size_pct,
            equity=equity,
            price=current_price,
        )
        if addon_lots == 0.0:
            logger.warning(
                "BTCTrendRunner: addon lots quantized to 0 — skipping "
                "(equity=%.2f price=%.2f size=%.4f)",
                equity, current_price, proposed_size_pct,
            )
            return

        addon_sl = addon_break_even_stop(side, entry_price)
        if addon_sl <= 0 or addon_sl >= current_price:
            # Defensive: a break-even SL must be below the current price for
            # a long. If not, something is wrong (corrupt state, bug). Skip.
            logger.error(
                "BTCTrendRunner: addon SL=%.2f not below current=%.2f — "
                "refusing addon", addon_sl, current_price,
            )
            return

        logger.info(
            "BTCTrendRunner: scale-on-profit triggered — entry=%.2f "
            "current=%.2f atr=%.2f profit=%.2f addon_lots=%.4f addon_sl=%.2f",
            entry_price, current_price, entry_atr_price,
            current_price - entry_price, addon_lots, addon_sl,
        )

        # Re-check halt + addon-not-already-set under lock immediately
        # before order submission, mirroring the entry path's guard.
        with self._position_lock:
            if self._halted:
                logger.warning("BTCTrendRunner: addon aborted — halt set during check")
                return
            if self._position is None:
                logger.warning("BTCTrendRunner: addon aborted — main position closed during check")
                return
            if self._position.get("addon") is not None:
                logger.warning("BTCTrendRunner: addon aborted — addon appeared during check")
                return

        try:
            order = self._broker.submit_order(
                side="buy",
                qty=addon_lots,
                symbol=self._symbol,
                order_type="market",
                sl=addon_sl,
                tp=None,
            )
        except Exception as exc:
            from src.broker.adapter import MarketClosedError
            if isinstance(exc, MarketClosedError):
                logger.info("BTCTrendRunner: addon skipped — market closed")
                return
            logger.error("BTCTrendRunner: addon order failed: %s", exc)
            self._notifier.send_error(str(exc), context="btc_addon")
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

        # Acquire the lock to attach the addon and persist. If the main
        # position closed in the meantime (rare), submit a close on the
        # orphan addon ticket immediately.
        with self._position_lock:
            if self._position is None:
                logger.warning(
                    "BTCTrendRunner: addon filled but main is now flat — "
                    "submitting orphan close on ticket=%s", order.id,
                )
                try:
                    self._broker.submit_order(
                        side="sell",
                        qty=actual_lots,
                        symbol=self._symbol,
                        order_type="market",
                        position_ref=order.id,
                    )
                except Exception:
                    logger.exception("BTCTrendRunner: addon orphan close failed")
                return
            self._position["addon"] = addon_record
            self._persist_position()

        self._notifier.send_trade({
            "bot": "BTC",
            "side": "long",
            "entry_price": fill_price,
            "size": actual_lots,
            "reason": "scale_on_profit_addon",
        })
        logger.info(
            "BTCTrendRunner: addon attached at %.2f (lots=%.4f broker_ref=%s)",
            fill_price, actual_lots, order.id,
        )

    # ------------------------------------------------------------------
    # Intent persistence (dashboard signal)
    # ------------------------------------------------------------------

    def _persist_last_intent(
        self,
        bars,
        current_signal: int,
        position_snapshot: dict | None,
        *,
        degraded_reason: str | None = None,
    ) -> None:
        """Persist a last_intent JSON snapshot for the dashboard.

        Reflects the BTC bot's current direction (flat/held_long/halted) and
        the fast/slow MA values it's watching for the next crossover.
        Failures inside ``write_intent`` are swallowed by that helper, so
        intent persistence cannot abort a signal check.

        When ``degraded_reason`` is supplied, writes a ``flat`` intent with that
        reason verbatim regardless of position/halt state. Used by the early
        returns in ``_check_signal`` so the dashboard does not show a stale
        intent during outages (bar-fetch failure, insufficient history,
        yfinance fallback while flat).
        """
        from src.broker.intent import build_intent, write_intent

        # Snapshot halted under the position lock — dashboard direction
        # would otherwise contradict an in-flight halt that flipped the
        # flag between this thread's checks.
        with self._position_lock:
            halted = self._halted

        next_check = f"{self._signal_hour:02d}:{self._signal_minute:02d}"

        if degraded_reason is not None:
            intent = build_intent(
                direction="flat",
                reason=degraded_reason,
                next_check_utc=next_check,
            )
            write_intent(self._state, "mt5_btc:last_intent", intent)
            return

        # Default MA values used when bars are missing (halted path) or the
        # rolling computation fails.  build_intent still gets called so the
        # dashboard always has a fresh snapshot.
        fast_ma_now = 0.0
        slow_ma_now = 0.0
        if bars is not None:
            try:
                fast_ma_now = float(
                    bars["close"].rolling(self._fast_window).mean().iloc[-1]
                )
                slow_ma_now = float(
                    bars["close"].rolling(self._slow_window).mean().iloc[-1]
                )
            except Exception:
                fast_ma_now = 0.0
                slow_ma_now = 0.0

        if halted:
            # Prefer the persisted halt_reason+halt_time diagnostic so the
            # dashboard surfaces the actual cause instead of generic copy.
            # Falls back to the legacy generic message for halts that
            # predate the diagnostic capture (or where _set_halted was
            # called without a reason).
            halt_reason_persisted = (
                self._state.get_state("mt5_btc:halt_reason") or ""
            )
            halt_time_persisted = (
                self._state.get_state("mt5_btc:halt_time") or ""
            )
            if halt_reason_persisted:
                reason_msg = f"Halted: {halt_reason_persisted}"
                if halt_time_persisted:
                    reason_msg = f"{reason_msg} (at {halt_time_persisted})"
            else:
                reason_msg = "BTC bot halted (kill switch or MT5 disconnect)"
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
                    f"Holding long from ${entry:,.2f}; "
                    f"fast MA ${fast_ma_now:,.2f} vs slow MA ${slow_ma_now:,.2f}"
                ),
                key_metric={"name": "fast_ma", "value": fast_ma_now, "fmt": "price"},
                threshold={"name": "slow_ma", "value": slow_ma_now, "fmt": "price"},
                next_check_utc=next_check,
            )
        else:
            if current_signal == 1:
                direction = "long"
                reason = (
                    f"Golden cross active -- fast MA ${fast_ma_now:,.2f} above "
                    f"slow MA ${slow_ma_now:,.2f}"
                )
            else:
                direction = "flat"
                reason = (
                    f"Fast MA ${fast_ma_now:,.2f} below slow MA "
                    f"${slow_ma_now:,.2f} - waiting for golden cross"
                )
            intent = build_intent(
                direction=direction,
                reason=reason,
                key_metric={"name": "fast_ma", "value": fast_ma_now, "fmt": "price"},
                threshold={"name": "slow_ma", "value": slow_ma_now, "fmt": "price"},
                next_check_utc=next_check,
            )
        write_intent(self._state, "mt5_btc:last_intent", intent)

    # ------------------------------------------------------------------
    # Stop checks
    # ------------------------------------------------------------------

    def _check_atr_stop(self, current_price: float) -> None:
        """Fire ATR stop if price has dropped below the threshold.

        Snapshots ``self._position`` under ``_position_lock`` so a concurrent
        ``_close_position`` (e.g. kill-switch command, death-cross from the
        signal pass) can't nil the dict between the existence check and the
        ``.get("sl_price")`` access — which previously could read an entry-
        price from a dict that was being torn down.
        """
        with self._position_lock:
            pos = dict(self._position) if self._position else None
        if pos is None:
            return

        sl_price = pos.get("sl_price")
        if sl_price is None:
            # Compute from ATR if not already stored.
            atr_price = pos["entry_atr_price"]
            sl_price = pos["entry_price"] - self._atr_stop_mult * atr_price

        if current_price <= sl_price:
            logger.info(
                "BTCTrendRunner: ATR stop fired — current=%.2f stop=%.2f",
                current_price, sl_price,
            )
            self._close_position(current_price, reason="atr_stop")

    # ------------------------------------------------------------------
    # FTMO compliance
    # ------------------------------------------------------------------

    def _enforce_ftmo(self) -> bool:
        """Check FTMO daily and overall loss limits.

        Returns True if trading may continue, False if a limit was hit.
        When a limit is hit and a position is open, the position is closed
        immediately and ``self._halted`` is set to True (BLOCKING-1).
        The halt persists across process restarts -- operator must clear it.
        """
        if self._ftmo is None:
            return True

        try:
            equity = float(self._broker.get_account().equity)
            self._ftmo_consecutive_fetch_failures = 0
        except Exception as exc:
            self._ftmo_consecutive_fetch_failures += 1
            logger.error(
                "BTCTrendRunner: equity fetch failed in FTMO check (%d consecutive): %s",
                self._ftmo_consecutive_fetch_failures, exc,
            )
            # After 3 consecutive failures we cannot confirm the FTMO floor;
            # fail-closed by halting. Operator clears halt after broker recovers.
            if self._ftmo_consecutive_fetch_failures >= 3:
                self._notifier.send_error(
                    f"BTC FTMO gate: {self._ftmo_consecutive_fetch_failures} "
                    f"consecutive equity-fetch failures (last: {exc}). "
                    "Halting to fail-closed — operator must clear halt to resume.",
                    context="btc_ftmo_fetch_fail",
                )
                self._set_halted()
                return False
            return True  # Tolerate brief blip; do not force-close.

        if not self._ftmo.check_overall_limit(equity):
            logger.error(
                "BTCTrendRunner: FTMO overall loss limit hit (equity=%.2f)", equity
            )
            self._notifier.send_error(
                f"FTMO overall loss limit hit — equity={equity:.2f}. "
                "Bot halted. Operator must clear halt to resume.",
                context="btc_ftmo_overall",
            )
            # Snapshot position under the lock so a concurrent
            # close_position / kill_switch can't nil self._position
            # between the `is not None` check and the entry_price read.
            # Matches the H5 lock-discipline pattern used elsewhere.
            with self._position_lock:
                pos_snapshot = dict(self._position) if self._position else None
            if pos_snapshot is not None:
                price = self._get_current_price() or pos_snapshot["entry_price"]
                self._close_position(price, reason="ftmo_overall_limit")
            self._set_halted()
            return False

        if not self._ftmo.check_daily_limit(equity):
            logger.error(
                "BTCTrendRunner: FTMO daily loss limit hit (equity=%.2f)", equity
            )
            self._notifier.send_error(
                f"FTMO daily loss limit hit — equity={equity:.2f}. "
                "Bot halted. Operator must clear halt to resume.",
                context="btc_ftmo_daily",
            )
            with self._position_lock:
                pos_snapshot = dict(self._position) if self._position else None
            if pos_snapshot is not None:
                price = self._get_current_price() or pos_snapshot["entry_price"]
                self._close_position(price, reason="ftmo_daily_limit")
            self._set_halted()
            return False

        return True

    def _set_halted(self, reason: str | None = None) -> None:
        """Persist the halt flag to the KV store, then set the in-memory flag.

        Persist-first ordering (audit M6): a crash between in-memory-set and
        DB-write would lose the halt — restart rehydrates as un-halted and
        resumes trading. Writing the DB first ensures the halt survives any
        crash before it's reflected in-memory; the brief window where the
        DB says halted but memory doesn't is safe (only WORSE direction
        for trading would be unsafe).

        ``reason`` is persisted to ``mt5_btc:halt_reason`` along with an
        ISO timestamp at ``mt5_btc:halt_time``. Dashboard reads both to
        render a real diagnostic instead of the legacy generic
        "kill switch or MT5 disconnect" copy. Pass None for halt sources
        that don't have a useful diagnostic — readers fall back to the
        generic message.
        """
        from datetime import datetime, timezone
        try:
            self._state.set_state(_HALTED_KEY, "1")
            if reason:
                self._state.set_state("mt5_btc:halt_reason", reason)
                self._state.set_state(
                    "mt5_btc:halt_time",
                    datetime.now(timezone.utc).isoformat(),
                )
        except Exception as exc:
            logger.error("BTCTrendRunner: could not persist halt flag: %s", exc)
        # Set after persist so an exception path doesn't leave the bot
        # in an in-memory-halted-but-not-saved state.
        self._halted = True

    # ------------------------------------------------------------------
    # Bar / price fetching
    # ------------------------------------------------------------------

    def _server_today(self):
        """Current calendar date on the broker server's clock.

        MT5 bar timestamps are server wall-clock values (labeled UTC by
        the SDK), so the forming-bar check must compare against the
        server's date, not the local or UTC date. Falls back to
        Europe/Prague (FTMO's server tz) on a missing/bad config value.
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

    def _fetch_daily_bars(self) -> pd.DataFrame | None:
        """Fetch 400+ daily bars from MT5; fall back to yfinance if too few.

        Returns a DataFrame or None. Use _fetch_daily_bars_with_source() when
        you need to know whether the result came from yfinance.
        """
        bars, _ = self._fetch_daily_bars_with_source()
        return bars

    def _fetch_daily_bars_with_source(self) -> tuple[pd.DataFrame | None, bool]:
        """Fetch daily bars and indicate whether they came from yfinance fallback.

        Returns:
            (bars, from_yfinance) where from_yfinance=True means MT5 had too
            few bars and we fell back to yfinance BTC-USD data.
        """
        lookback_days = 400  # ~400 calendar days covers 200+ trading days
        start = datetime.now(timezone.utc) - timedelta(days=lookback_days)

        bars: pd.DataFrame | None = None
        mt5_fetch_error: str | None = None
        try:
            bars = self._broker.get_bars(
                symbol=self._symbol,
                timeframe=self._timeframe,
                start=start,
            )
        except Exception as exc:
            # L3: distinguish a raised exception from a zero-bar result.
            mt5_fetch_error = str(exc)
            logger.warning("BTCTrendRunner: MT5 fetch raised: %s — trying yfinance", exc)

        # MT5 includes the current FORMING daily bar; signals must use
        # settled closes only or the 3/50 cross flips intraday (audit
        # 2026-06-09: 2.6x round-trips, ~-$2,191/yr live at $200K). MT5
        # bar timestamps are server wall-clock, so "today" is the server
        # date.
        if bars is not None and len(bars) > 0:
            bars = drop_forming_daily_bar(bars, self._server_today())

        if bars is not None and len(bars) >= _MIN_BARS_FOR_SIGNAL:
            return bars, False

        # Fall back to yfinance for BTC-USD.
        if mt5_fetch_error is not None:
            # Already logged "MT5 fetch raised" above.
            pass
        else:
            # L3: this branch means MT5 returned 0 (or too few) bars, not an error.
            logger.info(
                "BTCTrendRunner: MT5 returned %d bars (need %d) — falling back to yfinance",
                len(bars) if bars is not None else 0, _MIN_BARS_FOR_SIGNAL,
            )
        try:
            import yfinance as yf
            ticker = yf.Ticker("BTC-USD")
            yf_bars = ticker.history(period="2y", interval="1d", auto_adjust=False)
            if yf_bars is None or len(yf_bars) == 0:
                logger.error("BTCTrendRunner: yfinance returned empty DataFrame")
                return bars, False  # return whatever MT5 gave us (may be None)
            yf_bars = yf_bars.rename(columns=str.lower).reset_index()
            yf_bars = yf_bars.rename(columns={"date": "timestamp", "index": "timestamp"})
            if "timestamp" not in yf_bars.columns and "Date" in yf_bars.columns:
                yf_bars = yf_bars.rename(columns={"Date": "timestamp"})
            # Ensure required columns present.
            for col in ("open", "high", "low", "close"):
                if col not in yf_bars.columns:
                    logger.error("BTCTrendRunner: yfinance missing column %s", col)
                    return bars, False
            # yfinance serves a PARTIAL current-day row for 24/7 assets —
            # drop it for the same settled-bars-only reason as the MT5
            # path. yfinance daily rows are UTC-dated.
            yf_bars = drop_forming_daily_bar(
                yf_bars, datetime.now(timezone.utc).date(),
            )
            logger.info(
                "BTCTrendRunner: yfinance returned %d settled bars for BTC-USD",
                len(yf_bars),
            )
            return yf_bars, True
        except Exception as exc:
            logger.error("BTCTrendRunner: yfinance fallback failed: %s", exc)
            return bars, False

    def _get_current_price(self) -> float | None:
        """Return the current BTC price from the broker position or last bar.

        Bar fallback rejects bars older than 2 hours (audit M14): during a
        weekend/maintenance window the last H1 bar could be many hours
        stale, and using its close for stop-checks would let the bot stay
        open through a real drawdown without firing the inner-kill or
        ATR stop. None signals 'don't make stop decisions this tick'.
        """
        try:
            pos = self._broker.get_position(self._symbol)
            if pos is not None and pos.current_price:
                return float(pos.current_price)
        except Exception:
            pass

        # Fall back to latest bar close, but only if it's fresh.
        try:
            start = datetime.now(timezone.utc) - timedelta(hours=2)
            bars = self._broker.get_bars(
                symbol=self._symbol,
                timeframe="H1",
                start=start,
            )
            if bars is not None and len(bars) > 0:
                # Validate freshness. MT5Adapter.get_bars returns an int-indexed
                # frame with the bar close time in a 'timestamp' COLUMN, so read
                # that — NOT bars.index[-1], which is an integer RangeIndex
                # position. The old code did int.replace(tzinfo=...) and raised
                # "'int' object has no attribute 'replace'", collapsing the whole
                # fallback to None and tripping a spurious fail-closed halt on
                # 2026-05-27. The index is only datetime-like for DatetimeIndex
                # frames (some mocks / the yfinance path), handled as a fallback.
                if "timestamp" in getattr(bars, "columns", ()):
                    last_dt = bars["timestamp"].iloc[-1]
                else:
                    last_dt = bars.index[-1]
                if hasattr(last_dt, "to_pydatetime"):
                    last_dt = last_dt.to_pydatetime()
                if isinstance(last_dt, datetime):
                    if last_dt.tzinfo is None:
                        last_dt = last_dt.replace(tzinfo=timezone.utc)
                    age_s = (datetime.now(timezone.utc) - last_dt).total_seconds()
                    if age_s > 2 * 3600:
                        logger.warning(
                            "BTCTrendRunner: latest H1 bar is %.0fs stale "
                            "(>2h) — refusing to use for stop checks", age_s,
                        )
                        return None
                else:
                    # No usable bar timestamp — can't prove freshness, so refuse
                    # to price stop checks rather than risk a stale close (M14).
                    logger.warning(
                        "BTCTrendRunner: bar fallback has no usable timestamp "
                        "(got %r) — refusing to use for stop checks", last_dt,
                    )
                    return None
                return float(bars["close"].iloc[-1])
        except Exception as exc:
            logger.warning("BTCTrendRunner: could not fetch current price: %s", exc)

        return None

    # ------------------------------------------------------------------
    # State persistence
    # ------------------------------------------------------------------

    def _move_main_to_break_even(
        self, position_snapshot: dict, entry_price: float,
    ) -> None:
        """Move the main position's broker-side SL to entry price.

        Called from ``_check_scale_on_profit`` when the +threshold_atr trigger
        fires AND the ``lock_main_at_be`` flag is enabled AND the move has not
        already fired on this position.

        Fail-soft: if ``modify_stops`` raises, the ``main_be_fired`` flag is
        NOT set and the next monitor cycle retries the move. This avoids a
        silent-drop in the case of a transient broker error.

        NO_CHANGES retcodes from the MT5 layer are handled silently inside the
        adapter — they appear as a successful call here. That's correct: if
        the broker says the stop is already where we want it, the position
        state should mark the move as done.
        """
        broker_ref = position_snapshot.get("broker_ref")
        if not broker_ref:
            logger.warning(
                "BTCTrendRunner: main BE move skipped — position has no "
                "broker_ref (cannot identify broker-side ticket)"
            )
            return

        # Re-check under the lock immediately before calling modify_stops.
        # Without this, _close_position (death cross / inner-kill / FTMO) could
        # have closed and even reused the ticket between the snapshot read and
        # the broker call — modifying SL on a stale/recycled ticket. Audit
        # B7. The lock is held only across the snapshot check, NOT across the
        # broker round-trip (would serialize the bot's hot path).
        with self._position_lock:
            if self._position is None:
                return
            current_ref = self._position.get("broker_ref")
            if current_ref != broker_ref:
                logger.warning(
                    "BTCTrendRunner: main BE move skipped — broker_ref "
                    "changed (snapshot=%s current=%s); position cycled "
                    "during the SOP check window", broker_ref, current_ref,
                )
                return

        try:
            self._broker.modify_stops(position_ref=broker_ref, sl=entry_price)
        except Exception as exc:
            logger.error(
                "BTCTrendRunner: main BE modify_stops failed: %s — main SL "
                "unchanged, will retry next cycle", exc,
            )
            return

        # Persist the flag under the lock. Re-check that the position still
        # exists AND still has the same broker_ref; the broker round-trip
        # could have allowed a concurrent _close_position to slip through.
        with self._position_lock:
            if self._position is None:
                # Position closed concurrently — nothing to update.
                return
            if self._position.get("broker_ref") != broker_ref:
                # Different broker_ref means a new position was opened during
                # our modify_stops call. The new position's SL is whatever it
                # was opened with; we must NOT stamp main_be_fired on it.
                logger.warning(
                    "BTCTrendRunner: BE persist skipped — broker_ref drift "
                    "during modify_stops window"
                )
                return
            self._position["main_be_fired"] = True
            self._position["sl_price"] = entry_price
            self._persist_position()

        logger.info(
            "BTCTrendRunner: main SL moved to break-even %.2f (entry=%.2f, "
            "trigger=+%.1f ATR)", entry_price, entry_price,
            self._sop_threshold_atr,
        )

    def _persist_position(self) -> None:
        """Persist the current position dict to the state KV store.

        Serializes datetime fields on both the main position and any nested
        scale-on-profit add-on. JSON cannot encode datetime natively, so a
        round-trip would otherwise raise on the next persist after an addon
        is attached.
        """
        import json
        if self._position is None:
            self._state.set_state(f"{self._state._provider}:btc_position", "")
            return
        data = dict(self._position)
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
        self._state.set_state(
            f"{self._state._provider}:btc_position",
            json.dumps(data),
        )

    def _restore_state(self) -> None:
        """Restore in-memory position, halt, and pause flags from the KV store on startup."""
        import json

        # BLOCKING-1: rehydrate halt flag.
        halted_raw = self._state.get_state(_HALTED_KEY)
        if halted_raw == "1":
            self._halted = True
            logger.warning(
                "BTCTrendRunner: FTMO halt flag detected in KV store — "
                "bot is halted. Operator must clear '%s' to resume.",
                _HALTED_KEY,
            )

        # Rehydrate manual-pause flag. Survives restart so a paused bot
        # stays paused if the supervisor restarts mid-pause; operator's
        # Resume command is the only way out.
        paused_raw = self._state.get_state(_PAUSED_KEY)
        if paused_raw == "1":
            self._paused = True
            logger.warning(
                "BTCTrendRunner: manual-pause flag detected in KV store — "
                "new entries blocked. Dashboard Resume button clears '%s'.",
                _PAUSED_KEY,
            )

        raw = self._state.get_state(f"{self._state._provider}:btc_position")
        if not raw:
            return
        try:
            data = json.loads(raw)
            # Rehydrate entry_time on main position.
            if "entry_time" in data and data["entry_time"]:
                data["entry_time"] = datetime.fromisoformat(data["entry_time"])
            # Rehydrate entry_time on addon (if present).
            addon = data.get("addon")
            if isinstance(addon, dict) and addon.get("entry_time"):
                try:
                    addon["entry_time"] = datetime.fromisoformat(addon["entry_time"])
                except (TypeError, ValueError):
                    pass
            self._position = data
            addon_msg = ""
            if isinstance(data.get("addon"), dict):
                addon_msg = " (with active scale-on-profit add-on)"
            logger.info(
                "BTCTrendRunner: restored position entry=%.2f lots=%.4f%s",
                data.get("entry_price", 0.0), data.get("lots", 0.0), addon_msg,
            )
        except Exception as exc:
            logger.warning("BTCTrendRunner: could not restore position state: %s", exc)
            self._position = None

    # ------------------------------------------------------------------
    # Control-bus polling (BLOCKING-5)
    # ------------------------------------------------------------------

    def _poll_control(self) -> None:
        """Claim and dispatch pending control commands targeted at the BTC bot."""
        if self._control_bus is None:
            return
        try:
            pending = self._control_bus.claim_pending(target="btc")
        except Exception:
            logger.exception("BTCTrendRunner: control_bus.claim_pending failed")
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
                "BTCTrendRunner: control command %s (#%d): %s",
                cmd.command, cmd.id, result,
            )
        except Exception as exc:
            logger.exception("BTCTrendRunner: control command %s failed", cmd.command)
            self._control_bus.mark_failed(cmd.id, str(exc))

    def _cmd_kill_switch(self, cmd) -> str:
        self._set_halted()
        if self._position is not None:
            price = self._get_current_price() or self._position["entry_price"]
            self._close_position(price, reason="kill_switch")
            return "halted and position closed"
        return "halted (no open position)"

    def _cmd_close_position(self, cmd) -> str:
        if self._position is None:
            return "no open position"
        price = self._get_current_price() or self._position["entry_price"]
        self._close_position(price, reason="control_close")
        return "position closed"

    def _cmd_pause(self, cmd) -> str:
        """Block new BTC entries until a Resume command. Existing position
        monitoring (ATR stop, B6 add-on, FTMO compliance) continues."""
        try:
            self._state.set_state(_PAUSED_KEY, "1")
        except Exception as exc:
            logger.error("BTCTrendRunner: could not persist paused flag: %s", exc)
        self._paused = True
        return "paused"

    def _cmd_resume(self, cmd) -> str:
        """Clear the manual-pause flag. Refuses if the bot is in a hard halt
        (FTMO trip / kill switch) — operator must clear that separately."""
        if self._halted:
            raise RuntimeError(
                "bot is halted (FTMO or kill switch); clear mt5_btc:halted "
                "before resume"
            )
        try:
            self._state.set_state(_PAUSED_KEY, "")
        except Exception as exc:
            logger.error("BTCTrendRunner: could not clear paused flag: %s", exc)
        self._paused = False
        return "resumed"

    def _cmd_shutdown(self, cmd) -> str:
        logger.info("BTCTrendRunner: shutdown command received — stopping scheduler")
        if self._scheduler is not None:
            self._scheduler.shutdown(wait=False)
        return "shutdown initiated"

    # ------------------------------------------------------------------
    # FTMO daily baseline reset (HIGH-bonus-1)
    # ------------------------------------------------------------------

    def _ftmo_daily_baseline_reset(self) -> None:
        """Sync FTMO daily baseline at 00:00 Europe/Prague (midnight CE(S)T).

        Reads the equity bot's canonical baseline (provider="mt5") rather
        than calling get_account() independently. Three independent
        get_account reads at the same instant can return slightly
        different values due to intervening fills — and persisting three
        diverging baselines means each bot's daily-loss gate is on a
        different reference, which can let one bot keep trading while
        another has already tripped. Single source of truth fixes that.

        Falls back to a direct get_account() read if the equity-bot
        baseline isn't available yet (cold-start, equity bot offline).
        """
        if self._ftmo is None or self._ftmo_store is None:
            return
        # Try the canonical equity-bot baseline first. Build a transient
        # FTMOStateStore scoped to provider="mt5" (the equity bot's
        # provider) to read its persisted value.
        #
        # Freshness guard (audit H4): the equity bot writes its baseline at
        # 00:00 Prague; we run at 00:01. If the equity bot is delayed
        # (Streamlit holding a read lock, GC pause, scheduler misfire), a
        # plain read would return YESTERDAY's value and silently install
        # a wrong floor. Retry up to a few seconds while the value is stale.
        import time as _time
        equity: float | None = None
        try:
            from src.risk.ftmo_compliance import FTMOStateStore as _Store
            equity_store = _Store(self._state._db, provider="mt5")
            # Accept the read if the update was within the last 600 seconds
            # (10 minutes — comfortably covers an on-time 00:00 write plus
            # any reasonable scheduler jitter).
            for _attempt in range(5):
                equity, age = equity_store.load_prev_day_close_with_age()
                if equity is not None and (age is None or age < 600.0):
                    break
                logger.warning(
                    "BTCTrendRunner: equity-bot baseline stale (age=%s) — "
                    "retrying in 1s (attempt %d/5)",
                    f"{age:.0f}s" if age is not None else "unknown",
                    _attempt + 1,
                )
                _time.sleep(1.0)
                equity = None  # force fallback if loop exhausts without fresh value
        except Exception as exc:
            logger.warning(
                "BTCTrendRunner: could not read equity-bot baseline: %s — "
                "falling back to direct get_account()", exc,
            )
        if equity is None:
            # Equity bot hasn't run its reset yet (or is offline). Falling
            # back to a private get_account() means BTC and forex bots may
            # write a baseline that disagrees with the equity bot's, so the
            # three bots end up gating against different floors. Surface this
            # loudly so the operator can investigate why the equity bot
            # missed its 00:00 reset.
            try:
                _acct = self._broker.get_account()
                # FTMO references BALANCE at midnight; equity fallback if unset.
                equity = float(
                    _acct.balance if _acct.balance and _acct.balance > 0 else _acct.equity
                )
            except Exception as exc:
                logger.error(
                    "BTCTrendRunner: FTMO baseline reset: get_account failed: %s",
                    exc,
                )
                return
            logger.error(
                "BTCTrendRunner: FTMO baseline reset using DIRECT FALLBACK "
                "(equity=%.2f) — equity bot did not write canonical baseline. "
                "BTC and forex bots may diverge from equity bot's floor.",
                equity,
            )
            try:
                self._notifier.send_error(
                    f"BTC FTMO baseline fell back to direct get_account "
                    f"(equity={equity:.2f}). Equity bot's 00:00 reset was "
                    "not persisted — bots may now have diverging FTMO "
                    "floors. Investigate equity bot status.",
                    context="btc_ftmo_baseline_fallback",
                )
            except Exception:
                logger.exception("notifier failed on baseline fallback")
        else:
            logger.info(
                "BTCTrendRunner: FTMO baseline reset (synced from equity bot): "
                "equity=%.2f", equity,
            )
        self._ftmo_store.save_prev_day_close(equity)
        self._ftmo.update_daily_baseline(equity)


# ---------------------------------------------------------------------------
# BLOCKING-2: startup reconciliation helper (module-level for testability)
# ---------------------------------------------------------------------------

def reconcile_btc_startup(
    runner: BTCTrendRunner,
    *,
    price_tolerance_bps: float = 25.0,
    qty_tolerance: float = 0.01,
) -> tuple[str, str]:
    """Compare runner's restored DB position against the live broker position.

    Called in btc_main.py after BTCTrendRunner is constructed but before
    runner.start() so that a crash-recovery inconsistency is caught before
    the first bar check.

    Returns a (status, message) tuple:
        "ok"        -> continue; caller calls runner.start()
        "clear_db"  -> broker is flat; caller should clear runner._position
                       and persist, then continue
        "halt"      -> mismatch detected; caller should log error, send alert,
                       and sys.exit(1)
    """
    try:
        broker_pos = runner._broker.get_position(runner._symbol)
    except Exception as exc:
        return (
            "halt",
            f"reconcile_btc_startup: broker.get_position failed: {exc}",
        )

    saved_pos = runner._position

    # Both flat: clean state.
    if saved_pos is None and broker_pos is None:
        return "ok", ""

    # Broker has a position that DB does not know about (crash before persist).
    if saved_pos is None and broker_pos is not None:
        return (
            "halt",
            (
                f"Broker holds {broker_pos.side} {broker_pos.qty} lots @ "
                f"{broker_pos.avg_entry_price} but DB has no BTC position. "
                "Halting startup. Close the position in MT5 GUI or update DB "
                "manually, then restart."
            ),
        )

    # DB has a position but broker is flat (e.g. position closed externally).
    if saved_pos is not None and broker_pos is None:
        return (
            "clear_db",
            "DB has BTC position but broker reports flat — clearing DB position",
        )

    # Both have a position — compare entry price within tolerance.
    saved_price = float(saved_pos.get("entry_price", 0.0))
    broker_price = float(broker_pos.avg_entry_price or 0.0)
    if broker_price > 0 and saved_price > 0:
        bps = abs(broker_price - saved_price) / saved_price * 10_000
        if bps > price_tolerance_bps:
            return (
                "halt",
                (
                    f"BTC entry price mismatch: broker={broker_price:.2f} "
                    f"DB={saved_price:.2f} ({bps:.1f} bps > {price_tolerance_bps} bps tolerance). "
                    "Halting startup — reconcile manually."
                ),
            )

    # Compare lots within tolerance.
    saved_lots = float(saved_pos.get("lots", 0.0))
    broker_lots = float(broker_pos.qty or 0.0)
    if abs(broker_lots - saved_lots) > qty_tolerance:
        return (
            "halt",
            (
                f"BTC lots mismatch: broker={broker_lots:.4f} "
                f"DB={saved_lots:.4f} (delta {abs(broker_lots - saved_lots):.4f} "
                f"> {qty_tolerance} tolerance). Halting startup — reconcile manually."
            ),
        )

    return "ok", ""
