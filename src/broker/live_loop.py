from __future__ import annotations

"""Live trading loop — APScheduler-based bar-by-bar execution during market hours."""

import logging
import math
import signal
import threading
import time
from datetime import date, datetime, timedelta, timezone
from zoneinfo import ZoneInfo

from pathlib import Path

import pandas as pd

from src.broker.adapter import BrokerAdapter, BrokerAPIError, MarketClosedError, Order
from src.broker.calendar_updater import (
    CalendarUpdater, calendar_runway_days, missed_scheduled_refresh,
)
from src.broker.control_bus import Command, ControlBus
from src.broker.discord import DiscordNotifier
from src.broker.live_data import MultiTickerFetcher
from src.broker.market_calendar import (
    effective_close,
    is_trading_day,
    trading_days_between,
)
from src.broker.metrics import TradeMetrics
from src.broker.news_gate import NewsGate
from src.broker.order_stream import OrderEvent, OrderEventStore, OrderStream
from src.broker.state import StateManager
from src.broker.stream import BarStream, StreamBar
from src.execution.engine import ExecutionEngine, TradeAction, TradeProposal

logger = logging.getLogger(__name__)


def is_market_open(dt: datetime, market_open: str, market_close: str) -> bool:
    """Check if ``dt`` falls within a real NYSE session.

    Rejects weekends, full-day holidays, and applies the 13:00 ET early-close
    bell on half-days. A pure weekday-plus-HH:MM check would keep the loop
    running past the bell on half-days (carrying risk overnight) and run
    scheduled jobs on holidays (acting on stale data).
    """
    if not is_trading_day(dt.date()):
        return False

    close_str = effective_close(dt.date(), market_close)

    open_h, open_m = map(int, market_open.split(":"))
    close_h, close_m = map(int, close_str.split(":"))

    open_minutes = open_h * 60 + open_m
    close_minutes = close_h * 60 + close_m
    current_minutes = dt.hour * 60 + dt.minute

    return open_minutes <= current_minutes < close_minutes


class LiveTradingLoop:
    """Drives the ExecutionEngine on a 15-minute schedule during market hours."""

    # Number of consecutive get_account() failures the FTMO gate tolerates
    # before pausing fail-closed. Mirrors BTC/forex bot thresholds so the
    # three bots have symmetric defence on the same kind of broker blip.
    _FTMO_FETCH_FAIL_LIMIT: int = 3

    def __init__(
        self,
        config: dict,
        broker: BrokerAdapter,
        engine: ExecutionEngine,
        news_gate: NewsGate,
        state_manager: StateManager,
        notifier: DiscordNotifier,
        model_path: str | None = None,
        multi_ticker_fetcher: MultiTickerFetcher | None = None,
        metrics: TradeMetrics | None = None,
        calendar_updater: CalendarUpdater | None = None,
        bar_stream: BarStream | None = None,
        control_bus: ControlBus | None = None,
        order_stream: OrderStream | None = None,
        order_event_store: OrderEventStore | None = None,
        initial_bar_count: int = 0,
        initial_paused: bool = False,
        initial_killed: bool = False,
        initial_fetch_circuit_tripped: bool = False,
        initial_manual_pause: bool = False,
        ftmo_compliance: "FTMOCompliance | None" = None,
    ) -> None:
        self._config = config
        self._broker = broker
        self._engine = engine
        self._news_gate = news_gate
        self._state = state_manager
        self._notifier = notifier
        self._metrics = metrics
        self._calendar_updater = calendar_updater
        self._bar_stream = bar_stream
        self._control_bus = control_bus
        self._order_stream = order_stream
        self._order_event_store = order_event_store
        self._running = False
        self._bar_count = initial_bar_count
        self._last_signal_score: float = 0.0
        self._paused = initial_paused
        self._killed = initial_killed
        self._manual_pause = initial_manual_pause
        self._stop_requested = False

        live_cfg = config["live"]
        self._market_open = live_cfg["market_open"]
        self._market_close = live_cfg["market_close"]
        self._force_close_eod = live_cfg.get("force_close_eod", True)
        provider = config["broker"].get("provider", "alpaca")
        _broker_sub = config["broker"].get(provider, config["broker"])
        self._symbol = _broker_sub.get("symbol", config["broker"].get("symbol", "SPY"))

        self._tz = ZoneInfo(live_cfg.get("timezone", "US/Eastern"))
        self._fill_timeout_s = float(live_cfg.get("order_fill_timeout_s", 5.0))
        self._fill_poll_s = float(live_cfg.get("order_poll_interval_s", 0.5))
        self._cancel_grace_s = float(live_cfg.get("order_cancel_grace_s", 2.0))
        self._max_notional_pct = float(live_cfg.get("max_notional_pct", 0.10))
        # Daily ATR from >1 trading day ago gets discarded rather than reused.
        # Market regimes shift; a week-old ATR would leave stops and sizing
        # anchored to stale volatility. 0 = disable staleness check.
        self._atr_max_staleness_days = int(live_cfg.get("atr_max_staleness_days", 1))
        # Flatten the open position when MTM trips a kill / daily-loss halt.
        # Without this, the underwater position keeps running until a stop
        # catches — a gap down can push drawdown well past the configured cap.
        self._flatten_on_halt = bool(config.get("risk", {}).get("flatten_on_halt", True))

        self._model_path = model_path
        self._model = None
        if multi_ticker_fetcher is not None:
            self._fetcher = multi_ticker_fetcher
        else:
            tickers = list(config.get("data", {}).get("tickers", []))
            lookback = live_cfg.get("feature_lookback_days", 365)
            # When using MT5, replace the primary (first) ticker with the MT5
            # symbol so the feature engine fetches signal data from MT5 instead
            # of yfinance. Secondary/macro tickers (VIX, TLT, etc.) always use
            # yfinance regardless of primary_source.
            primary_source = "yfinance"
            if provider == "mt5":
                primary_source = "mt5"
                mt5_symbol = config["broker"].get("mt5", {}).get("symbol", self._symbol)
                if tickers and tickers[0] != mt5_symbol:
                    tickers[0] = mt5_symbol
            # DEFAULT_CACHE_DIR enables disk persistence so a cold restart
            # picks up the last good snapshot. Tests construct the fetcher
            # directly and leave cache_dir at its in-memory-only default.
            # Floor at 365 calendar days (~252 trading days) so _compute_regime's
            # SMA-200 always has enough settled bars to compute. Below this the
            # regime classifier returns None and `regime_blocks: [crisis]`
            # silently never fires.
            from src.broker.live_data import DEFAULT_CACHE_DIR as _CACHE_DIR
            self._fetcher = MultiTickerFetcher(
                tickers=tickers,
                lookback_days=max(lookback, 365),
                cache_dir=_CACHE_DIR,
                primary_source=primary_source,
            ) if tickers else None

        self._feature_cols = config.get("model", {}).get("features", [])
        self._signal_cache_score: float | None = None
        self._signal_cache_date: date | None = None
        self._atr_cache_value: float | None = None
        self._atr_cache_date: date | None = None
        # Persists across trading days so a transient data outage falls back
        # to the last known good daily ATR rather than tightening stops.
        # The date is the session the ATR was computed *for* (today when the
        # fetch succeeded), so a fallback on day T can reuse a value cached on
        # day T-1 but not one from a week ago.
        self._last_valid_daily_atr: float | None = None
        self._last_valid_daily_atr_date: date | None = None
        # Degraded-mode flags surfaced to the dashboard via heartbeat writes.
        # Set when the relevant compute falls back, cleared on next successful
        # result — the dashboard reads these to show amber badges so operators
        # see a degraded session without tailing the log.
        self._signal_fallback_active: bool = False
        self._atr_fallback_active: bool = False
        # Per-context alert throttle. Prevents a sustained upstream data outage
        # from paging Discord on every tick — a single failure mode would
        # otherwise produce 26+ identical alerts per session. Keyed by context
        # string, stores the monotonic second-count of the last send.
        self._alert_throttle: dict[str, float] = {}
        # Repeated-failure escalation. broad-except branches in scheduled jobs
        # (calendar refresh, daily summary, heartbeat) used to silently retry —
        # one alert at the start was easy to miss when something kept failing.
        # _track_repeated_failure increments per context; an escalation alert
        # fires every N occurrences so a sustained outage is loud, not invisible.
        self._failure_counts: dict[str, int] = {}
        self._failure_escalate_at = int(live_cfg.get("failure_escalate_at", 5))
        self._alert_throttle_window_s = float(
            live_cfg.get("alert_throttle_window_s", 900.0)  # 15 min default
        )
        # Bar-handler exception circuit breaker. Three consecutive exceptions
        # in _evaluate_signal_and_decide auto-pause the loop and send a Discord
        # alert so real bugs don't silently degrade execution. Reset to 0 on
        # any successful bar handler invocation.
        self._consecutive_bar_exceptions: int = 0

        # Data-outage circuit breaker: pause the loop after N consecutive
        # fetch failures so we do not operate half-degraded indefinitely.
        self._fetch_failure_count: int = 0
        self._fetch_circuit_threshold: int = int(live_cfg.get("fetch_circuit_threshold", 3))
        self._fetch_circuit_tripped: bool = initial_fetch_circuit_tripped
        # Explicit reason for the most recent pause. _ftmo_daily_baseline_reset
        # auto-clears _paused only when reason == "ftmo_daily" — prevents the
        # baseline-reset from silently un-pausing drift / bar-circuit / MTM
        # daily-loss pauses, which share _paused but are NOT FTMO-trip events.
        self._pause_reason: str | None = None
        # Dedup at tick granularity, not day. Two callers (signal + ATR) on the
        # same tick share _bar_count and must increment once. A previous
        # date-based key meant intraday outages never accumulated past 1.
        self._fetch_last_failure_tick: int | None = None
        self._fetch_last_error: str | None = None
        # FTMO equity-fetch failure counter. After _FTMO_FETCH_FAIL_LIMIT
        # consecutive failures we can't confirm the FTMO floor; fail-closed
        # by pausing. Mirrors the pattern BTC/forex bots use. Previously
        # the equity bot warn-and-returned which was fail-OPEN (silent
        # admit-all entries on broker outage); the deep audit flagged
        # this asymmetry as a CRITICAL-severity defect.
        self._ftmo_consecutive_fetch_failures: int = 0

        # Rolling intraday bar buffer — avoids re-fetching full lookback each tick.
        # Populated on first tick, then topped up with a short trailing window or
        # extended in-place from stream bars.
        self._bars_buffer: pd.DataFrame | None = None
        self._bars_buffer_max_rows = int(live_cfg.get("bar_buffer_size", 128))

        # Last successful fill — used by _adjust_proposal_to_fill to reconcile
        # pos.size to the executed notional fraction. Without this, buying-power
        # / max_notional_pct caps shrink the broker fill but engine state would
        # keep the original Kelly fraction, inflating risk manager P&L math.
        self._last_fill_qty: int | None = None
        self._last_fill_equity: float | None = None

        # Set by _handle_close_partial_fill when a close order partially filled
        # and the broker still holds residual shares. _adjust_proposal_to_fill
        # reads this to demote a full_close proposal to a partial_close so
        # engine.commit doesn't nil out a position the broker still holds.
        self._pending_close_fill_fraction: float | None = None

        # Broker-side ticket of the most recent entry order. Stashed during
        # _execute_action's entry path and stamped onto engine.position
        # right after engine.commit, so the close path can pass position_ref
        # for hedging-mode close-by-ticket routing. Without this, the
        # equity bot's engine.position.broker_ref stays None and
        # MT5Adapter.submit_order falls back to the legacy positions_get
        # scan — the same code path that previously created phantom shorts.
        self._last_entry_broker_ref: str | None = None

        # Actual share count that cleared on the last close order. Feeds
        # TradeProposal.close_qty so engine.Position.qty decrements exactly
        # match the broker — keeps startup reconciliation stable across
        # restarts mid-trade (partial-profit already fired, etc.).
        self._last_close_qty: float | None = None

        # Cache last known VIX close so exit events can be tagged with the
        # vol regime for the dashboard's VIX-bucketed KPI panel. Populated
        # off the daily multi-ticker fetch — good enough for regime
        # attribution without adding a separate live quote.
        self._last_vix_close: float | None = None

        # Per-day entry throttle. Signal is cached per trading day; cooldown
        # is only ~2 hours on 15-min bars so after a stop-out a single
        # cached daily score could keep triggering fresh Kelly entries with
        # no new information. Cap entries per day and require the cached
        # score to have moved before we re-enter on the same day.
        self._entries_today: int = 0
        self._entries_today_date: date | None = None
        self._last_entry_signal_score: float | None = None
        self._max_entries_per_day: int = int(
            live_cfg.get("max_entries_per_day", 1)
        )
        # Minimum absolute change in signal score required for a same-day
        # re-entry (in signal-score units, where ±1.0 is full conviction).
        # 0.0 means re-entries are purely gated by max_entries_per_day.
        self._reentry_signal_delta: float = float(
            live_cfg.get("reentry_signal_delta", 0.0)
        )

        # Rolling Kelly recalibration. Training-time win_rate/avg_win/avg_loss
        # can diverge from live edge as costs, regime, or execution quality
        # drift. After every ``_kelly_recalibrate_every`` closed exits, pull
        # the last ``_kelly_window_trades`` realized returns from metrics and
        # push fresh stats into the engine. 0 disables.
        self._kelly_recalibrate_every: int = int(
            live_cfg.get("kelly_recalibrate_every", 0)
        )
        self._kelly_window_trades: int = int(
            live_cfg.get("kelly_window_trades", 60)
        )
        self._exits_since_kelly_update: int = 0

        # Signal-distribution drift auto-pause. The backtest_divergence check
        # already fires when live mean drifts > 3σ from baseline — currently
        # alert-only. Stacking three consecutive breaches (config-driven) into
        # an auto-pause lets the bot protect itself overnight without an
        # operator watching Discord. Thresholds live in settings.yaml so the
        # noise floor can be tuned per baseline size.
        self._drift_z_threshold: float = float(
            live_cfg.get("drift_auto_pause_z", 3.0)
        )
        self._drift_min_samples: int = int(
            live_cfg.get("drift_auto_pause_min_samples", 20)
        )
        self._drift_strikes_required: int = int(
            live_cfg.get("drift_auto_pause_strikes", 3)
        )
        self._drift_consecutive_strikes: int = 0
        # Cached scalars for the dashboard — surfaced through heartbeat so
        # operators see drift/regime/threshold state without running queries
        # against the metrics DB. Live values stay in the drift/regime
        # compute paths; these shadows are updated each tick for display.
        self._last_drift_z: float = 0.0
        self._last_drift_live_n: int = 0
        self._current_regime: str = ""

        # Serializes bar-decision and halt-command paths. The websocket and
        # the BackgroundScheduler poll thread both read/mutate _paused/_killed
        # and call submit_order; without this lock a kill_switch firing
        # mid-decision can produce simultaneous opposing orders. RLock so
        # _cmd_kill_switch can call self._force_close() (which also takes the
        # lock via _on_stream_bar's path if invoked re-entrantly).
        self._decision_lock = threading.RLock()

        # Stream stall watchdog. Updated whenever the websocket delivers a
        # bar; a scheduled job alerts if the gap exceeds 2x bar interval
        # while the market is open. Without this, a silent websocket disconnect
        # leaves the heartbeat fresh and the dashboard shows "live" while
        # zero decisions are being made.
        self._last_bar_received_ts: datetime | None = None
        self._stream_stall_alerted: bool = False
        # Wall-clock at start() so the watchdog can distinguish "the loop has
        # been alive long enough to expect a bar" from "the loop just booted
        # mid-session and hasn't seen the next bar boundary yet". Without
        # this, a mid-session restart pages "no bars in N min since market
        # open" immediately even though the loop has been alive for seconds.
        self._loop_started_ts: datetime | None = None

        # Adaptive threshold calibrator. Pairs with RollingKelly — when live
        # rolling Sharpe drops well below baseline, widen the gate until edge
        # recovers. None / disabled in config leaves behaviour at the static
        # signal_threshold from model config.
        adapt_cfg = live_cfg.get("adaptive_threshold", {}) or {}
        if adapt_cfg.get("enabled", False):
            from src.execution.sizing import AdaptiveThreshold
            self._adaptive_threshold: AdaptiveThreshold | None = AdaptiveThreshold(
                base_threshold=float(config["model"]["signal_threshold"]),
                baseline_sharpe=float(adapt_cfg.get("baseline_sharpe", 1.0)),
                degradation_trigger=float(adapt_cfg.get("degradation_trigger", 0.5)),
                widen_multiplier=float(adapt_cfg.get("widen_multiplier", 1.5)),
                max_multiplier=float(adapt_cfg.get("max_multiplier", 2.0)),
                min_trades=int(adapt_cfg.get("min_trades", 30)),
            )
        else:
            self._adaptive_threshold = None

        # FTMO compliance overlay. Optional — None means Alpaca / non-FTMO path.
        # When present, the daily baseline reset job fires at 00:00 Europe/Prague
        # (midnight CE(S)T) to capture the broker balance as the day-start reference.
        self._ftmo_compliance = ftmo_compliance
        self._ftmo_store: "FTMOStateStore | None" = None  # type: ignore[name-defined]
        if ftmo_compliance is not None and config.get("broker", {}).get("provider") == "mt5":
            from src.risk.ftmo_compliance import FTMOStateStore
            self._ftmo_store = FTMOStateStore(state_manager._db, provider="mt5")

        # modify_stops throttle. After each successful broker-side SL push we
        # record the level; the next push fires only when the level has moved by
        # at least sl_modify_min_delta_bps basis points. This prevents sending
        # a modify_stops RPC on every bar when trailing is ticking up in tiny
        # increments — on MT5 that would saturate the order channel.
        self._last_pushed_sl: float | None = None
        self._sl_modify_min_delta_bps: float = float(
            config.get("broker", {}).get("mt5", {}).get("sl_modify_min_delta_bps", 5)
        )

    # ------------------------------------------------------------------
    # Public property
    # ------------------------------------------------------------------

    @property
    def broker(self) -> BrokerAdapter:
        """Active broker adapter.

        Returning ``_broker`` through a property ensures callers (FTMO gate,
        SL sync helpers) always see the current adapter even if ``_broker`` is
        swapped during a reconnection — a stale direct reference to the old
        ``self.broker`` field would silently diverge.
        """
        return self._broker

    def start(self) -> None:
        """Start the scheduler. Blocks until stop() is called or signal received.

        If a `bar_stream` was provided, bar ticks are driven by the websocket and
        a BackgroundScheduler handles only the time-based jobs (daily reset,
        summary, calendar refresh). Otherwise the BlockingScheduler polls at the
        scheduled intervals for bar ticks.
        """
        from apscheduler.schedulers.background import BackgroundScheduler
        from apscheduler.schedulers.blocking import BlockingScheduler
        from apscheduler.triggers.cron import CronTrigger
        from apscheduler.triggers.interval import IntervalTrigger

        self._running = True
        streaming = self._bar_stream is not None

        # APScheduler defaults to the host TZ; on a non-ET host that means the
        # daily_reset fires mid-session and the weekly calendar job drifts.
        # Every CronTrigger here is anchored to the configured trading TZ.
        if streaming:
            scheduler = BackgroundScheduler(timezone=self._tz)
        else:
            scheduler = BlockingScheduler(timezone=self._tz)
            scheduler.add_job(
                self.on_bar_tick,
                CronTrigger(minute="0,15,30,45", day_of_week="mon-fri", timezone=self._tz),
                id="bar_tick",
            )

        open_h, open_m = self._market_open.split(":")
        scheduler.add_job(
            self._daily_reset,
            CronTrigger(
                hour=int(open_h), minute=int(open_m), day_of_week="mon-fri", timezone=self._tz
            ),
            id="daily_reset",
        )
        # Weekly summary fires Friday 16:15 ET — end of trading week, after
        # cash session close. Daily summaries clogged the Discord channel
        # with single-trade-day reports during slow weeks; weekly cadence
        # gives the operator one consolidated read-out of trading activity
        # while still surfacing slippage trends and P&L trajectory.
        scheduler.add_job(
            self._send_weekly_summary,
            CronTrigger(hour=16, minute=15, day_of_week="fri", timezone=self._tz),
            id="weekly_summary",
        )
        # Daily account + closed-trade snapshot. Fires 1h after close so MT5
        # has flushed any stragglers. misfire_grace lets it catch up if the
        # bot was down at the trigger time. Mon-Sun because forex/BTC trade
        # weekends — equity-only days still record the account state.
        scheduler.add_job(
            self._daily_snapshot,
            CronTrigger(hour=17, minute=0, timezone=self._tz),
            id="daily_snapshot",
            misfire_grace_time=3600,
        )
        # Daily state-DB backup. Fires 30 min after the snapshot so today's
        # snapshot row is captured in the backup. trading.db holds every
        # operational decision (positions, FTMO baseline, control commands,
        # closed_trades, daily_snapshots) — corruption or accidental delete
        # wipes the ledger. Backup retains 14 days, idempotent same-day.
        scheduler.add_job(
            self._daily_db_backup,
            CronTrigger(hour=17, minute=30, timezone=self._tz),
            id="daily_db_backup",
            misfire_grace_time=3600,
        )
        # Daily live-vs-backtest divergence alerter. Fires at 18:30 ET, after
        # the BTC and forex bots have also written today's snapshot (~18:10
        # ET), so the evaluation reads every bot's fresh equity/closed-trade
        # rows. This is the automated home for a check that previously only
        # ran when the operator manually invoked the daily_snapshot CLI.
        scheduler.add_job(
            self._daily_divergence,
            CronTrigger(hour=18, minute=30, timezone=self._tz),
            id="daily_divergence",
            misfire_grace_time=3600,
        )
        if self._calendar_updater is not None:
            scheduler.add_job(
                self._refresh_calendar,
                CronTrigger(day_of_week="sun", hour=18, minute=0, timezone=self._tz),
                id="weekly_calendar_refresh",
            )
        # Daily pre-market staleness check. Fires even when no updater is
        # configured so the operator still gets an alert — the weekly job
        # might be disabled but the gate still runs on the loaded file.
        scheduler.add_job(
            self._calendar_watchdog,
            CronTrigger(
                hour=7, minute=0, day_of_week="mon-fri", timezone=self._tz
            ),
            id="calendar_watchdog",
        )
        # Daily FTMO inactivity check. Fires shortly after the daily
        # snapshot so closed_trades is fresh. FTMO terminates accounts
        # at 30 days idle; this alerts at 20 / 25 / 29 days.
        scheduler.add_job(
            self._inactivity_check,
            CronTrigger(hour=17, minute=15, timezone=self._tz),
            id="ftmo_inactivity_check",
            misfire_grace_time=3600,
        )
        # Heartbeat publishes loop liveness regardless of whether a control bus
        # is configured. Dashboard reads heartbeat_iso freshness to decide
        # is_alive — if heartbeat were gated on control_bus, a deployment
        # without one would appear permanently offline while trading happily.
        scheduler.add_job(
            self._heartbeat,
            IntervalTrigger(seconds=10),
            id="heartbeat",
        )

        if self._control_bus is not None:
            # Reap commands stuck in 'executing' from a prior crash so the
            # dashboard audit log doesn't show them frozen forever and the
            # operator's last command isn't lost.
            try:
                reaped = self._control_bus.reap_stuck(target="equity")
                if reaped:
                    logger.warning(
                        "LiveTradingLoop: reaped %d stuck control command(s) "
                        "from prior crash", reaped,
                    )
            except Exception as exc:
                logger.error("LiveTradingLoop: reap_stuck failed: %s", exc)
            scheduler.add_job(
                self._poll_control,
                IntervalTrigger(seconds=5),
                id="control_poll",
            )

            def _check_shutdown():
                if self._stop_requested:
                    logger.info("Shutdown requested via control bus")
                    self.stop()
                    scheduler.shutdown(wait=False)
                    if streaming and self._bar_stream is not None:
                        self._bar_stream.stop()

            scheduler.add_job(
                _check_shutdown,
                IntervalTrigger(seconds=5),
                id="shutdown_check",
            )

        # Periodic drift check between engine and broker. Runs every 30 min so
        # partial-fill or manual-adjustment drift surfaces as an alert long
        # before the next Kelly entry can stack on top of a mis-sized state.
        scheduler.add_job(
            self._auto_reconcile,
            IntervalTrigger(minutes=30),
            id="auto_reconcile",
        )
        # Stream stall watchdog. Only meaningful in streaming mode — a stalled
        # websocket leaves heartbeat fresh and the dashboard "live" while zero
        # bars arrive. Polling mode has no async producer so this isn't needed.
        # Runs every 60s during market hours; alerts when no bar has been
        # received for > 2x bar interval.
        if streaming:
            scheduler.add_job(
                self._stream_stall_watchdog,
                IntervalTrigger(seconds=60),
                id="stream_stall_watchdog",
            )
            # Aggregator flush watchdog. The BarAggregator only emits a window
            # when the *next* window's first bar arrives — on a quiet EOD
            # (no further minute bars), the last in-progress window is silently
            # dropped and EOD-close logic never sees the final bar. This job
            # force-emits the window past wall-clock end. 30s cadence is short
            # enough that even the first late minute is caught before the next
            # bar event would have arrived anyway.
            def _flush_stale_aggregator():
                try:
                    if self._bar_stream is not None:
                        self._bar_stream.flush_stale_window(self._now())
                except Exception:
                    logger.exception("flush_stale_window raised")

            scheduler.add_job(
                _flush_stale_aggregator,
                IntervalTrigger(seconds=30),
                id="aggregator_flush",
            )
        # Signal-distribution drift auto-pause. One check per hour is enough
        # to catch a feature-pipeline regression before a full session of
        # bad signals; more frequent would burn DB reads without extra edge.
        scheduler.add_job(
            self._drift_check,
            IntervalTrigger(minutes=60),
            id="drift_check",
        )

        # FTMO daily baseline reset. Fires at 00:00 Europe/Prague (midnight
        # CE(S)T — FTMO's documented daily reset) to capture the broker BALANCE
        # as the day-start reference for the daily-loss limit. Every day incl.
        # weekends (Swing holds over weekends). Only when ftmo_compliance is set.
        if self._ftmo_compliance is not None:
            server_tz_str = (
                self._config.get("broker", {}).get("mt5", {}).get("server_tz", "Europe/Prague")
            )
            server_tz = ZoneInfo(server_tz_str)
            scheduler.add_job(
                self._ftmo_daily_baseline_reset,
                CronTrigger(hour=0, minute=0, timezone=server_tz),
                id="ftmo_daily_baseline_reset",
                misfire_grace_time=3600,
            )

        def _signal_handler(sig, frame):
            logger.info(f"Received signal {sig}, shutting down...")
            self.stop()
            scheduler.shutdown(wait=False)
            if streaming and self._bar_stream is not None:
                self._bar_stream.stop()

        signal.signal(signal.SIGINT, _signal_handler)
        signal.signal(signal.SIGTERM, _signal_handler)

        from src.broker.mode import get_trading_mode
        display_mode, _ = get_trading_mode(self._config)
        # Stamp loop-start so the stall watchdog has a "we've been alive
        # since X" reference, distinguishing a fresh boot from a real stall.
        self._loop_started_ts = self._now()
        # Match BTC/Forex startup format ("<Bot Name> | <mode> | <symbol>")
        # so the Discord notifications identify which bot just came up.
        self._notifier.send_startup(
            f"Equity Bot | {display_mode} | {self._symbol}"
        )
        logger.info(
            f"Live trading loop started: {display_mode}"
            f"{' (websocket)' if streaming else ' (polling)'}"
        )
        self._check_calendar_coverage()
        # If the bot was off during Sunday 18:00 (weekly cron) AND off during
        # the Mon-Fri 07:00 watchdog, the news gate would silently load a
        # stale calendar. APScheduler does not replay missed cron fires across
        # restarts, so the only safe catch-up is here. Idempotent: a no-op
        # when the file's mtime is fresher than last scheduled refresh.
        self._maybe_refresh_calendar_on_startup()
        # Model-age reminder: operator runs retrain_scheduler.py manually
        # (per feedback_no_autostart). One-shot startup ping when the
        # production model is older than the configured threshold.
        self._maybe_alert_model_age()

        if self._order_stream is not None:
            import threading
            if self._order_event_store is not None:
                self._order_stream.subscribe(self._order_event_store.record)
            self._order_stream.subscribe(self._on_order_event)

            # Supervised loop with exponential backoff. Without this the
            # daemon thread silently dies on a stream disconnect (Alpaca SDK
            # bug, auth blip, network), and fills/rejections become invisible
            # until the next REST poll. Phantom fills can land between the
            # _wait_for_fill timeout and the actual cancel.
            def _supervised_order_stream():
                backoff = 1.0
                while not self._stop_requested and self._running:
                    last_run_started = time.monotonic()
                    try:
                        self._order_stream.run()
                    except Exception as exc:
                        logger.exception(f"Order stream raised: {exc}")
                    else:
                        if self._stop_requested or not self._running:
                            return
                        logger.warning("Order stream returned cleanly — reconnecting")
                    if self._stop_requested or not self._running:
                        return
                    # Reset backoff after a sustained successful run so a
                    # short reconnect 8 hours into the day doesn't inherit
                    # the morning's cap-60s wait. Mirrors the pattern in
                    # scripts/run_forever.py for the supervisor process.
                    uptime = time.monotonic() - last_run_started
                    if uptime > 300:  # 5 min of clean run
                        backoff = 1.0
                    time.sleep(min(backoff, 60))
                    backoff = min(backoff * 2, 60)

            t = threading.Thread(
                target=_supervised_order_stream, daemon=True, name="order_stream_supervised"
            )
            t.start()
            logger.info("Order/fill stream started in supervised background loop")

        try:
            if streaming:
                scheduler.start()  # non-blocking
                if self._config.get("broker", {}).get("provider") == "mt5":
                    # MT5BarStream.subscribe(handler) takes only the handler;
                    # _on_bar is the hybrid-hours dispatcher (fires stops 23/5,
                    # entries only during NYSE cash session).
                    self._bar_stream.subscribe(self._on_bar)
                else:
                    self._bar_stream.subscribe([self._symbol], self._on_stream_bar)
                # _bar_stream.run() blocks until stop(). If it returns or
                # raises mid-session (clean disconnect, SDK bug, auth blip),
                # we log + alert + raise — the supervisor (scripts/run_forever)
                # then restarts the process which re-establishes the stream.
                # Without this, start() would silently exit after a clean
                # stream return and the bot would stop trading without alarm.
                stream_exc: BaseException | None = None
                try:
                    self._bar_stream.run()
                except (KeyboardInterrupt, SystemExit):
                    raise
                except Exception as exc:
                    stream_exc = exc
                    logger.exception(f"Bar stream raised: {exc}")

                if not self._stop_requested:
                    msg = (
                        f"Bar stream exited unexpectedly "
                        f"({type(stream_exc).__name__ if stream_exc else 'clean return'}) — "
                        f"surrendering to supervisor for restart"
                    )
                    logger.error(msg)
                    try:
                        self._notifier.send_error(msg, context="bar_stream_exit")
                    except Exception:
                        pass
                    self.stop()
                    try:
                        scheduler.shutdown(wait=False)
                    except Exception:
                        pass
                    if self._order_stream is not None:
                        self._order_stream.stop()
                    # Non-zero exit so run_forever supervisor restarts us.
                    raise RuntimeError(msg) from stream_exc
            else:
                scheduler.start()  # blocking
        except (KeyboardInterrupt, SystemExit):
            self.stop()
            if streaming and self._bar_stream is not None:
                self._bar_stream.stop()
            if self._order_stream is not None:
                self._order_stream.stop()

    def _on_stream_bar(self, bar: StreamBar) -> None:
        """Handler for aggregated bars from the websocket. Runs the same tick
        logic as the polling path, but uses the bar's OHLC directly instead of
        fetching via REST.

        The decision body is serialized against control-thread halt commands
        via _decision_lock so a kill_switch firing mid-decision cannot result
        in simultaneous opposing orders.
        """
        # Record bar-arrival timestamp before lock acquisition so the watchdog
        # sees fresh activity even if the lock is briefly contended.
        self._last_bar_received_ts = self._now()
        if self._stream_stall_alerted:
            self._stream_stall_alerted = False
            logger.info("Stream resumed: bars flowing again")

        try:
            with self._decision_lock:
                raw_ts = bar.timestamp
                if raw_ts.tzinfo is None:
                    # Alpaca bars are documented as UTC. A naive datetime from
                    # the SDK must be labeled UTC, NOT self._tz (US/Eastern),
                    # or every timestamp shifts by 4-5 hours and EOD logic
                    # fires at the wrong wall-clock time.
                    now = raw_ts.replace(tzinfo=timezone.utc).astimezone(self._tz)
                else:
                    now = raw_ts.astimezone(self._tz)
                if not is_market_open(now, self._market_open, self._market_close):
                    self._persist_last_intent_degraded(reason="Equity bot: market closed")
                    return

                # Half-days close at 13:00 ET; using self._market_close here would
                # leave EOD force-close dormant past the bell.
                close_str = effective_close(now.date(), self._market_close)
                close_h, close_m = map(int, close_str.split(":"))
                minutes_to_close = (close_h * 60 + close_m) - (now.hour * 60 + now.minute)
                bar_interval = self._config["live"].get("bar_interval_minutes", 15)
                if self._force_close_eod and minutes_to_close <= bar_interval and self._engine.position is not None:
                    self._force_close(now, last_close=bar.close)
                    return

                # Re-check halt flags inside the lock — a kill_switch command
                # may have arrived between bar receipt and acquiring the lock.
                if self._killed or self._paused:
                    # _persist_last_intent's halted branch fires automatically
                    # when self._paused or self._killed is set. Signal of 0.0
                    # is appropriate -- none was computed on this aborted tick.
                    self._persist_last_intent(signal_score=0.0, regime="")
                    return

                # Extend the rolling buffer in-place with this bar — no REST call.
                # Warm-up only happens on the very first tick after start.
                self._append_stream_bar(bar)
                bars = self._bars_buffer if self._bars_buffer is not None else pd.DataFrame()
                if bars.empty or len(bars) < 20:
                    logger.warning("Insufficient bar data, skipping stream tick")
                    self._persist_last_intent_degraded(reason="Equity bot: insufficient bar data")
                    return

                signal_score = self._compute_signal(bars)
                self._last_signal_score = signal_score
                atr = self._daily_atr(bars_fallback=bars)

                # Mark-to-market before decide() so can_trade() inside the engine
                # sees current unrealized drawdown on an open position.
                self._update_unrealized_pnl(bar.close)
                mtm_halted, pending_flatten = self._check_mtm_kill_switch(now)

                news_blocked = False
                if self._config.get("news", {}).get("enabled", False):
                    news_blocked, event_name = self._news_gate.should_block(now)
                    if news_blocked:
                        logger.info(f"News gate active: {event_name} — entries blocked, exits still armed")

                # FTMO forbidden-practices gate: NYSE close (16:00 ET) is followed
                # by a ~17.5h overnight gap, which qualifies as a "close that lasts
                # 2+ hours". Block new entries within pre_close_buffer minutes of
                # the bell. Existing positions, stops, and exits are unaffected.
                # Buffer of 0 disables the gate (used by tests that pre-date this).
                pre_close_buffer = int(self._config.get("live", {}).get("pre_close_entry_buffer_minutes", 0))
                pre_close_blocked = pre_close_buffer > 0 and minutes_to_close <= pre_close_buffer

                self._bar_count += 1
                regime = self._compute_regime()
                proposals = self._engine.decide(
                    bar_idx=self._bar_count,
                    timestamp=now,
                    open_=bar.open,
                    high=bar.high,
                    low=bar.low,
                    close=bar.close,
                    signal=signal_score,
                    atr=atr,
                    regime=regime,
                )

                for p in proposals:
                    if news_blocked and p.action.action in ("buy", "sell"):
                        logger.info(f"News gate suppressed entry: {p.action.action} ({p.action.reason})")
                        continue
                    if mtm_halted and p.action.action in ("buy", "sell"):
                        logger.info(f"MTM halt suppressed entry: {p.action.action}")
                        continue
                    if pre_close_blocked and p.action.action in ("buy", "sell"):
                        logger.info(
                            f"Pre-close gate suppressed entry: {p.action.action} "
                            f"({minutes_to_close}m to close, buffer={pre_close_buffer}m)"
                        )
                        continue
                    # Final halt re-check before each individual order — the
                    # iteration could span multiple submit calls and a halt
                    # may arrive between them.
                    if self._killed or self._paused:
                        logger.info(f"Halt activated mid-iteration: skipping {p.action.action}")
                        continue
                    fill_price = self._execute_action(p.action, bar.close)
                    if fill_price is not None:
                        self._adjust_proposal_to_fill(p, fill_price, atr)
                        self._engine.commit(p)
                        # Stamp the broker-side ticket onto the freshly
                        # committed position so the next close (and the
                        # soft-stop modify_stops loop) can identify it.
                        if (
                            self._engine.position is not None
                            and self._engine.position.broker_ref is None
                            and self._last_entry_broker_ref is not None
                        ):
                            self._engine.position.broker_ref = (
                                self._last_entry_broker_ref
                            )
                        self._last_entry_broker_ref = None

                # Persist durable trade state FIRST (position + risk).
                # _persist_last_intent has no try/except by design, so a
                # programmer error in intent construction (typo, None field)
                # raises out of this block — but durable state is already
                # saved, so the broker's just-executed trade survives any
                # subsequent restart.
                self._state.save_position(self._engine.position)
                self._persist_risk_state()
                self._persist_last_intent(signal_score, regime)

                # Publish equity direction to cross-bot consensus store. Align
                # the publish threshold with the engine's actual trade
                # threshold — publishing "long bias" at 0.10 when entries
                # require 0.30 misleads other bots into treating equity as
                # long when no equity trade exists. Audit B-equity-publish.
                try:
                    from src.risk.consensus_sizing import publish_direction
                    publish_threshold = float(
                        self._config.get("model", {}).get("signal_threshold", 0.30)
                    )
                    if signal_score >= publish_threshold:
                        direction = 1
                    elif signal_score <= -publish_threshold:
                        direction = -1
                    else:
                        direction = 0
                    publish_direction(self._state._db, self._state._provider, direction)
                except Exception as exc:
                    logger.warning("Equity: consensus direction publish failed: %s", exc)

            # Flatten OUTSIDE the decision lock — submit + wait_for_fill can
            # take seconds and must not starve other bar handlers (especially
            # EOD force-close, which has a one-bar window to fire at 16:00 ET).
            if pending_flatten is not None:
                try:
                    self._flatten_on_halt_now(now, halt_reason=pending_flatten)
                except Exception:
                    logger.exception("Flatten-on-halt raised after lock release")

        except Exception as e:
            logger.exception(f"Error in _on_stream_bar: {e}")
            self._notifier.send_error(str(e), context="stream_bar")

    def stop(self) -> None:
        """Graceful shutdown — persist state and notify."""
        if not self._running:
            return
        self._running = False
        self._state.save_position(self._engine.position)
        self._notifier.send_shutdown("graceful shutdown")
        logger.info("Live trading loop stopped")

    def _now(self) -> datetime:
        """Current time in the configured trading timezone."""
        return datetime.now(self._tz)

    # ------------------------------------------------------------------
    # Hybrid-hours session helpers
    # ------------------------------------------------------------------

    def _is_cfd_session_open(self) -> bool:
        """Return True when the 23/5 CFD session is currently open.

        Uses the CFD calendar's maintenance-window and holiday logic so
        stops continue to fire (and trailing stops continue to advance)
        even during the NYSE off-hours window.
        """
        from src.broker.cfd_calendar import is_cfd_session_open
        return is_cfd_session_open(datetime.now(tz=self._tz))

    def _is_cash_session_open(self) -> bool:
        """Return True during the NYSE regular cash session (09:30-16:00 ET).

        Uses the same ``is_market_open`` helper as the existing polling and
        streaming paths so holiday/half-day logic is applied consistently.
        """
        now = datetime.now(tz=self._tz)
        return is_market_open(now, self._market_open, self._market_close)

    def _set_paused(self, paused: bool = True) -> None:
        """Set the pause flag and persist it to durable storage."""
        self._paused = paused
        self._save_halt_flags()

    def _set_killed(self, killed: bool = True) -> None:
        """Set the kill-switch flag (also pauses) and persist."""
        self._killed = killed
        if killed:
            self._paused = True
        self._save_halt_flags()

    # ------------------------------------------------------------------
    # Hybrid _on_bar dispatcher (CFD / MT5 path)
    # ------------------------------------------------------------------

    def _on_bar(self, bar) -> None:
        """Bar dispatcher for the hybrid 23/5 + NYSE-hours gate.

        Stop checks (MTM, trailing, SL/TP) fire whenever the CFD session is
        open. Signal evaluation and new entries are restricted to the NYSE
        cash session (09:30-16:00 ET). This mirrors the real risk profile of
        FTMO CFD instruments: overnight gaps can hit stops, but the LightGBM
        signal is trained on daily cash closes and should only enter during
        the NYSE session.

        This method is the entry point for the MT5 bar stream. The existing
        ``_on_stream_bar`` and ``on_bar_tick`` remain unchanged for the Alpaca
        path.

        Subscription wiring: ``LiveTradingLoop.start()`` calls
        ``self._bar_stream.subscribe(self._on_bar)`` when provider=mt5.
        The Alpaca path uses ``subscribe([symbol], self._on_stream_bar)`` instead.

        The body runs under ``_decision_lock`` so MTM/FTMO halt mutations
        (which can call ``_flatten_on_halt_now`` to clear engine.position)
        cannot race with the order-stream broker-close handler, control-bus
        commands, or the FTMO baseline-reset scheduler job — all of which
        also mutate engine.position / halt flags. The lock is an RLock, so
        ``_on_stream_bar``'s nested acquisition inside ``_evaluate_signal_and_decide``
        remains safe.
        """
        if not self._is_cfd_session_open():
            return
        with self._decision_lock:
            self._update_mtm_and_stops(bar)
            if not self._is_cash_session_open():
                return
            self._enforce_ftmo_gates()
            # TODO: _update_mtm_and_stops (above) runs MTM/kill-switch checks, then
            # _evaluate_signal_and_decide (below) re-runs them internally via
            # _on_stream_bar. During the NYSE cash session this causes redundant MTM
            # work. Idempotent in effect (double-fire of already-tripped kill-switch
            # is harmless), but wasted CPU. Refactoring _evaluate_signal_and_decide
            # to skip its MTM path when called from _on_bar would be invasive --
            # deferred until the MT5 path has a full regression suite.
            self._evaluate_signal_and_decide(bar)

    def _update_mtm_and_stops(self, bar) -> None:
        """Run mark-to-market and stop checks for the current bar.

        Extracts the close price from the bar object (StreamBar or compatible
        dict/object), updates unrealized P&L in the risk manager, checks the
        MTM kill-switch / daily-loss limits, and pushes any updated trailing
        SL to the broker via ``modify_stops`` (throttled by
        ``_sl_modify_min_delta_bps``).

        Called on every CFD bar regardless of NYSE session status so that
        positions are always protected.
        """
        close = float(bar.close) if hasattr(bar, "close") else float(bar["close"])
        now = self._now()

        self._update_unrealized_pnl(close)
        # FTMO gates must fire on every CFD bar — not only during the NYSE
        # cash session — so positions cannot drift past FTMO floors overnight.
        # Checked BEFORE the inner-ring MTM kill-switch so an FTMO trip takes
        # precedence and the correct halt path (kill vs pause) is taken.
        self._enforce_ftmo_gates()
        _halted, pending_flatten = self._check_mtm_kill_switch(now)

        if pending_flatten is not None:
            try:
                self._flatten_on_halt_now(now, halt_reason=pending_flatten)
            except Exception:
                logger.exception("_update_mtm_and_stops: flatten-on-halt raised")

        # Push updated trailing SL to broker when it has moved enough.
        self._maybe_push_sl_to_broker()

        # Persist risk state so the SQLite mirror of unrealized P&L stays
        # current 23/5. Without this, the off-NYSE path updates rm._unrealized_pnl
        # in memory (for live MTM kill-switch checks) but never writes it to
        # disk — a crash and restart during the 18hr/day outside NYSE rehydrates
        # a stale kill-switch reference until the next polled bar overwrites it.
        self._persist_risk_state()

    def _maybe_push_sl_to_broker(self) -> None:
        """Sync the current trailing SL to the broker if it has moved enough.

        Only fires when:
          - An open position exists with a broker_ref (MT5 ticket string).
          - The stop has moved by at least ``_sl_modify_min_delta_bps`` bps
            since the last successful push.

        Silent no-op when the broker adapter's ``modify_stops`` is the
        default no-op (Alpaca path).

        Snapshots ``broker_ref`` / SL / TP under the decision lock so a
        concurrent close handler (broker-fired TP/SL → engine.position = None)
        can't nil out the position between the existence check and the
        attribute reads — which previously could raise AttributeError on
        ``pos.broker_ref`` when ``pos`` had been cleared. The broker call
        itself runs against the snapshot only (no further engine reads),
        so it's safe outside the lock.
        """
        with self._decision_lock:
            pos = self._engine.position
            if pos is None or pos.broker_ref is None:
                return
            if pos.stop_state is None:
                return
            new_sl = pos.stop_state.stop_loss_price
            if new_sl is None or new_sl <= 0:
                return
            if not self._should_modify_stop(new_sl):
                return
            broker_ref = pos.broker_ref
            tp = pos.stop_state.take_profit_price if pos.stop_state else None
        try:
            self.broker.modify_stops(
                position_ref=broker_ref,
                sl=new_sl,
                tp=tp,
            )
            self._last_pushed_sl = new_sl
        except Exception as e:
            logger.warning(f"modify_stops failed (non-fatal): {e}")

    def _should_modify_stop(self, new_sl: float) -> bool:
        """Return True when new_sl has moved far enough from the last pushed SL."""
        if self._last_pushed_sl is None:
            return True
        if self._last_pushed_sl <= 0:
            return True
        delta_bps = abs(new_sl - self._last_pushed_sl) / self._last_pushed_sl * 10_000
        return delta_bps >= self._sl_modify_min_delta_bps

    def _evaluate_signal_and_decide(self, bar) -> None:
        """Compute signal, run engine.decide(), and execute proposals.

        This is the signal-gated half of the per-bar logic. It only runs
        during the NYSE cash session so the daily signal and entry/exit
        decisions are made against settled, in-session prices.

        Internally delegates to the existing ``_on_stream_bar`` logic. For
        the MT5/hybrid path, the bar object must be a ``StreamBar`` or
        duck-typed equivalent. If the bar stream has already performed its
        own halting checks, this method skips duplicating them and lets the
        caller manage the session gate.

        Implementation note: this method is intentionally thin. It exists
        so the hybrid ``_on_bar`` dispatcher can call it as a named unit,
        making the split visible in tests and traceable in logs. The heavy
        lifting stays in the existing streaming / polling paths.
        """
        # For the MT5 streaming path, re-use the existing _on_stream_bar
        # handler. The stream bar must have the standard StreamBar attributes.
        # The call acquires _decision_lock internally, performing all the
        # same halt checks, signal computation, and order execution as the
        # Alpaca streaming path.
        try:
            self._on_stream_bar(bar)
            # Success — reset consecutive failure counter.
            self._consecutive_bar_exceptions = 0
        except Exception:
            logger.exception("_evaluate_signal_and_decide: _on_stream_bar raised")
            self._consecutive_bar_exceptions += 1
            if self._consecutive_bar_exceptions >= 3:
                logger.error(
                    "3 consecutive bar handler exceptions — auto-pausing loop"
                )
                try:
                    self._notifier.send_error(
                        "3 consecutive bar handler exceptions — pausing",
                        context="bar_handler_circuit",
                    )
                except Exception:
                    logger.exception("notifier failed on bar_handler_circuit")
                self._pause_reason = "bar_circuit"
                self._set_paused(True)

    # ------------------------------------------------------------------
    # FTMO gate enforcement
    # ------------------------------------------------------------------

    def _enforce_ftmo_gates(self) -> None:
        """Check FTMO loss limits and pause/kill the loop if breached.

        Called before every entry decision during the NYSE cash session.
        No-op when ``_ftmo_compliance`` is None (Alpaca / non-FTMO path).

        Order of checks:
          1. Overall limit (10% drawdown from initial balance) — kills the
             loop and requires operator intervention.
          2. Daily limit (5% drawdown from prev-day close) — pauses the loop
             for the rest of the session; daily reset clears it at open.
        """
        if self._ftmo_compliance is None:
            return
        try:
            equity = self.broker.get_account().equity
            self._ftmo_consecutive_fetch_failures = 0
        except Exception as e:
            self._ftmo_consecutive_fetch_failures += 1
            logger.error(
                f"FTMO gate: get_account failed ({self._ftmo_consecutive_fetch_failures} "
                f"consecutive): {e}"
            )
            if self._ftmo_consecutive_fetch_failures >= self._FTMO_FETCH_FAIL_LIMIT:
                # Cannot confirm FTMO floor; fail-closed by pausing. Operator
                # clears pause after broker recovers.
                try:
                    self._notifier.send_error(
                        f"Equity bot FTMO gate: {self._ftmo_consecutive_fetch_failures} "
                        f"consecutive equity-fetch failures (last: {e}). Pausing "
                        "fail-closed — clear pause after broker recovers.",
                        context="equity_ftmo_fetch_fail",
                    )
                except Exception:
                    logger.exception("notifier failed on FTMO fetch-fail halt")
                self._pause_reason = "ftmo_fetch_fail"
                self._set_paused(True)
            return

        if not self._ftmo_compliance.check_overall_limit(equity):
            logger.error(
                f"FTMO OVERALL LIMIT HIT -- equity={equity:.2f} below "
                f"floor={self._ftmo_compliance.initial_balance * 0.90:.2f}"
            )
            try:
                self._notifier.send_error(
                    "FTMO overall loss limit (10%) hit -- kill switch + flatten",
                    context="ftmo_overall_limit",
                )
            except Exception:
                logger.exception("notifier failed on FTMO overall limit")
            # Flatten BEFORE setting killed, so any remaining open exposure
            # is closed before the bot stops processing ticks. The alert
            # text already promises "+ flatten"; the code must match.
            try:
                self._flatten_on_halt_now(
                    self._now(), halt_reason="ftmo_overall_limit",
                )
            except Exception:
                logger.exception(
                    "FTMO overall limit: flatten-on-halt raised — "
                    "position may remain open"
                )
            self._set_killed(True)
            return

        if not self._ftmo_compliance.check_daily_limit(equity):
            fc = self._ftmo_compliance
            baseline = getattr(fc, "daily_loss_baseline", None)
            floor_str = (
                f"{baseline - fc.daily_loss_pct * fc.initial_balance:.2f}"
                if baseline else "n/a"
            )
            logger.error(
                f"FTMO DAILY LIMIT HIT -- equity={equity:.2f} below "
                f"floor={floor_str}"
            )
            try:
                self._notifier.send_error(
                    f"FTMO daily loss limit ({fc.daily_loss_pct:.0%}) hit -- pausing entries",
                    context="ftmo_daily_limit",
                )
            except Exception:
                logger.exception("notifier failed on FTMO daily limit")
            # Flatten on daily-limit trip too. A position underwater enough
            # to have triggered the daily floor can keep dropping; pausing
            # entries alone leaves the existing position fully exposed to a
            # gap below the floor before the next monitor tick.
            try:
                self._flatten_on_halt_now(
                    self._now(), halt_reason="ftmo_daily_limit",
                )
            except Exception:
                logger.exception(
                    "FTMO daily limit: flatten-on-halt raised — "
                    "position may remain open"
                )
            self._pause_reason = "ftmo_daily"
            self._set_paused(True)

    def _track_ftmo_daily_pnl(
        self,
        dollar_pnl: float,
    ) -> None:
        """Accumulate today's realized PnL into the FTMO daily history store.

        Called after every position close (full or partial) so that the
        consistency rule check in the dashboard has accurate per-day PnL.
        No-op when ``_ftmo_store`` is None (Alpaca / non-FTMO path).

        The history is a list of ``(date_iso, cumulative_dollar_pnl)`` tuples
        keyed by FTMO server-local date (Europe/Prague). FTMO's daily reset is
        00:00 Prague (midnight CE(S)T), so bucketing by the Prague calendar date
        matches the daily-baseline boundary; bucketing by UTC date would split a
        single FTMO trading day across two rows and give the consistency rule the
        wrong denominator. Audit B-CET-bucket.
        """
        if self._ftmo_store is None:
            return
        from zoneinfo import ZoneInfo
        server_tz_name = (
            self._config.get("broker", {}).get("mt5", {}).get("server_tz", "Europe/Prague")
        )
        try:
            server_tz = ZoneInfo(server_tz_name)
        except Exception:
            logger.warning(
                "_track_ftmo_daily_pnl: invalid server_tz=%r — falling back "
                "to Europe/Prague", server_tz_name,
            )
            server_tz = ZoneInfo("Europe/Prague")
        today_server = datetime.now(server_tz).date().isoformat()
        try:
            history: list[tuple[str, float]] = self._ftmo_store.load_daily_pnl_history()
            history_dict: dict[str, float] = dict(history)
            history_dict[today_server] = history_dict.get(today_server, 0.0) + dollar_pnl
            self._ftmo_store.save_daily_pnl_history(list(history_dict.items()))
            if self._ftmo_compliance is not None:
                positive_days = [v for v in history_dict.values() if v > 0]
                total_profit = sum(positive_days)
                today_bucket = history_dict[today_server]
                if not self._ftmo_compliance.check_consistency(today_bucket, total_profit):
                    logger.warning(
                        f"FTMO CONSISTENCY WARNING: today's realized PnL "
                        f"${today_bucket:+,.2f} exceeds 50% of total challenge "
                        f"profit ${total_profit:,.2f} — consider sizing down."
                    )
        except Exception:
            logger.exception("_track_ftmo_daily_pnl: failed to update history")

    def on_bar_tick(self) -> None:
        """Called every 15 minutes by the scheduler.

        Serialized against control-thread halts via _decision_lock for the
        same reason as _on_stream_bar.
        """
        try:
            with self._decision_lock:
                now = self._now()

                if not is_market_open(now, self._market_open, self._market_close):
                    self._persist_last_intent_degraded(reason="Equity bot: market closed")
                    return

                close_str = effective_close(now.date(), self._market_close)
                close_h, close_m = map(int, close_str.split(":"))
                minutes_to_close = (close_h * 60 + close_m) - (now.hour * 60 + now.minute)
                bar_interval = self._config["live"].get("bar_interval_minutes", 15)
                if self._force_close_eod and minutes_to_close <= bar_interval and self._engine.position is not None:
                    self._force_close(now)
                    return

                if self._killed or self._paused:
                    # _persist_last_intent's halted branch fires automatically
                    # when self._paused or self._killed is set. Signal of 0.0
                    # is appropriate -- none was computed on this aborted tick.
                    self._persist_last_intent(signal_score=0.0, regime="")
                    return

                bars = self._fetch_bars()
                if bars.empty or len(bars) < 20:
                    logger.warning("Insufficient bar data, skipping tick")
                    self._persist_last_intent_degraded(reason="Equity bot: insufficient bar data")
                    return

                close_price = float(bars.iloc[-1]["close"])
                high = float(bars.iloc[-1]["high"])
                low = float(bars.iloc[-1]["low"])
                open_ = float(bars.iloc[-1]["open"])

                signal_score = self._compute_signal(bars)
                self._last_signal_score = signal_score
                atr = self._daily_atr(bars_fallback=bars)

                self._update_unrealized_pnl(close_price)
                mtm_halted, pending_flatten = self._check_mtm_kill_switch(now)

                news_blocked = False
                if self._config.get("news", {}).get("enabled", False):
                    news_blocked, event_name = self._news_gate.should_block(now)
                    if news_blocked:
                        logger.info(f"News gate active: {event_name} — entries blocked, exits still armed")

                # FTMO forbidden-practices gate: NYSE close (16:00 ET) is followed
                # by a ~17.5h overnight gap, which qualifies as a "close that lasts
                # 2+ hours". Block new entries within pre_close_buffer minutes of
                # the bell. Existing positions, stops, and exits are unaffected.
                # Buffer of 0 disables the gate (used by tests that pre-date this).
                pre_close_buffer = int(self._config.get("live", {}).get("pre_close_entry_buffer_minutes", 0))
                pre_close_blocked = pre_close_buffer > 0 and minutes_to_close <= pre_close_buffer

                self._bar_count += 1
                regime = self._compute_regime()
                proposals = self._engine.decide(
                    bar_idx=self._bar_count,
                    timestamp=now,
                    open_=open_,
                    high=high,
                    low=low,
                    close=close_price,
                    signal=signal_score,
                    atr=atr,
                    regime=regime,
                )

                for p in proposals:
                    if news_blocked and p.action.action in ("buy", "sell"):
                        logger.info(f"News gate suppressed entry: {p.action.action} ({p.action.reason})")
                        continue
                    if mtm_halted and p.action.action in ("buy", "sell"):
                        logger.info(f"MTM halt suppressed entry: {p.action.action}")
                        continue
                    if pre_close_blocked and p.action.action in ("buy", "sell"):
                        logger.info(
                            f"Pre-close gate suppressed entry: {p.action.action} "
                            f"({minutes_to_close}m to close, buffer={pre_close_buffer}m)"
                        )
                        continue
                    if self._killed or self._paused:
                        logger.info(f"Halt activated mid-iteration: skipping {p.action.action}")
                        continue
                    fill_price = self._execute_action(p.action, close_price)
                    if fill_price is not None:
                        self._adjust_proposal_to_fill(p, fill_price, atr)
                        self._engine.commit(p)
                        if (
                            self._engine.position is not None
                            and self._engine.position.broker_ref is None
                            and self._last_entry_broker_ref is not None
                        ):
                            self._engine.position.broker_ref = (
                                self._last_entry_broker_ref
                            )
                        self._last_entry_broker_ref = None

                # Durable trade state first; intent (dashboard-only) last
                # so a programmer error in intent construction can't
                # corrupt position/risk persistence.
                self._state.save_position(self._engine.position)
                self._persist_risk_state()
                self._persist_last_intent(signal_score, regime)

            # Flatten OUTSIDE the decision lock — see _on_stream_bar comment.
            if pending_flatten is not None:
                try:
                    self._flatten_on_halt_now(now, halt_reason=pending_flatten)
                except Exception:
                    logger.exception("Flatten-on-halt raised after lock release")

        except Exception as e:
            logger.exception(f"Error in on_bar_tick: {e}")
            self._notifier.send_error(str(e), context="on_bar_tick")

    def _fetch_bars(self):
        """Return current intraday bar buffer, refreshing from REST as needed.

        First call: fetches full lookback window.
        Subsequent calls: fetches only a short trailing window (≈2 days) and
        merges into the buffer. Prunes to ``bar_buffer_size`` rows.
        """
        if self._bars_buffer is None:
            self._warm_bar_buffer()
        else:
            self._refresh_bar_buffer()
        return self._bars_buffer.copy() if self._bars_buffer is not None else pd.DataFrame()

    def _active_timeframe(self) -> str:
        """Return the timeframe string for the active provider."""
        broker_cfg = self._config["broker"]
        provider = broker_cfg.get("provider", "alpaca")
        sub = broker_cfg.get(provider, broker_cfg)
        return sub.get("timeframe", broker_cfg.get("timeframe", "15Min"))

    def _warm_bar_buffer(self) -> None:
        """One-time load of the full lookback window into the buffer."""
        lookback = self._config["live"]["feature_lookback_days"]
        start = self._now() - timedelta(days=lookback)
        df = self._broker.get_bars(
            self._symbol,
            self._active_timeframe(),
            start=start,
        )
        self._bars_buffer = self._trim_buffer(df)

    def _refresh_bar_buffer(self) -> None:
        """Pull only the trailing window (a few days) and merge into the buffer."""
        window_days = int(self._config["live"].get("bar_refresh_window_days", 2))
        start = self._now() - timedelta(days=window_days)
        df = self._broker.get_bars(
            self._symbol,
            self._active_timeframe(),
            start=start,
        )
        if df is None or df.empty:
            return
        assert self._bars_buffer is not None
        combined = pd.concat([self._bars_buffer, df], ignore_index=True)
        self._bars_buffer = self._trim_buffer(combined)

    def _append_stream_bar(self, bar: StreamBar) -> None:
        """Append a freshly-completed bar from the websocket — no REST call."""
        if self._bars_buffer is None:
            self._warm_bar_buffer()
        # Normalize tz: the historical buffer is tz-naive (yfinance default).
        # A tz-aware Alpaca timestamp would make pandas refuse to sort the
        # combined frame ("Cannot compare tz-naive and tz-aware timestamps").
        # Store the UTC value as tz-naive to preserve sort + dedupe.
        ts = bar.timestamp
        if ts.tzinfo is not None:
            ts = ts.astimezone(timezone.utc).replace(tzinfo=None)
        row = pd.DataFrame([{
            "timestamp": ts,
            "open": bar.open,
            "high": bar.high,
            "low": bar.low,
            "close": bar.close,
            "volume": bar.volume,
        }])
        assert self._bars_buffer is not None
        combined = pd.concat([self._bars_buffer, row], ignore_index=True)
        self._bars_buffer = self._trim_buffer(combined)

    def _trim_buffer(self, df: pd.DataFrame) -> pd.DataFrame:
        """Dedupe on timestamp, sort ascending, keep the last N rows.

        Normalises timestamps to tz-naive UTC. MT5Adapter.get_bars returns
        tz-aware UTC; AlpacaAdapter and yfinance return tz-naive. Without
        this normalization, concat-ing a tz-aware warm buffer with a
        tz-naive stream bar produces an object-dtype column that fails on
        sort_values("timestamp") with "Cannot compare tz-naive and tz-aware
        timestamps", which the bar handler catches, increments
        _consecutive_bar_exceptions, and after 3 strikes auto-pauses the
        loop. Strip the tz here so every downstream consumer sees a single
        canonical dtype.
        """
        if df is None or df.empty:
            return df
        out = df.copy()
        ts = out["timestamp"]
        if hasattr(ts, "dt") and ts.dt.tz is not None:
            out["timestamp"] = ts.dt.tz_convert("UTC").dt.tz_localize(None)
        out = out.drop_duplicates(subset=["timestamp"], keep="last")
        out = out.sort_values("timestamp", kind="stable").reset_index(drop=True)
        return out.tail(self._bars_buffer_max_rows).reset_index(drop=True)

    def _compute_signal(self, bars) -> float:
        """Compute signal score from multi-ticker daily features.

        Fetches VIX/TLT/HYG/DXY/etc via the MultiTickerFetcher (yfinance-backed),
        runs the feature engine, and scores the latest complete row through the
        LightGBM model. Signal is cached per *trading-TZ* calendar day since
        features are daily.

        Feature rows with timestamp dated on or after today's trading date are
        dropped to avoid using an in-progress same-day daily bar — the model
        was trained on settled T-1 daily closes and yfinance can return a
        partial current-day row intraday.

        Returns 0.0 if the model isn't configured, fetch fails, or features are NaN.
        """
        if self._model_path is None or self._fetcher is None:
            return 0.0

        today = self._now().date()
        if self._signal_cache_date == today and self._signal_cache_score is not None:
            return self._signal_cache_score

        try:
            multi_bars = self._fetch_multi()
            if not multi_bars:
                detail = self._fetch_last_error or "multi-ticker fetch returned no data"
                logger.error(f"MultiTickerFetcher returned no data — signal falling back to 0.0 ({detail})")
                self._signal_fallback_active = True
                self._alert_signal_fallback(detail)
                return 0.0

            from src.features.engine import compute_features
            from src.model.predict import predict_signal

            features_df = compute_features(multi_bars)
            if features_df.empty:
                logger.error("Feature engine returned empty DataFrame — signal falling back to 0.0")
                self._signal_fallback_active = True
                self._alert_signal_fallback("feature engine returned empty DataFrame")
                return 0.0
            cols = self._feature_cols or [c for c in features_df.columns if c != "timestamp"]
            settled = features_df.copy()
            if "timestamp" in settled.columns:
                ts_dates = pd.to_datetime(settled["timestamp"]).dt.date
                settled = settled.loc[ts_dates < today]
            settled = settled.dropna(subset=cols)
            if settled.empty:
                # Expected at first tick after market open before T-1 data is
                # fully settled. Do not alert — this resolves itself within a
                # bar or two and is not a real failure mode.
                logger.warning("No settled (T-1 or older) feature row available for signal")
                return 0.0
            latest = settled.iloc[-1:]

            score = predict_signal(self._model_path, latest[cols].iloc[0])
            self._signal_cache_score = score
            self._signal_cache_date = today
            self._signal_fallback_active = False
            logger.info(f"Signal score: {score:+.3f}")
            if self._metrics is not None:
                self._metrics.record_signal(self._now(), score)
            return score
        except Exception as e:
            logger.exception(f"Signal computation failed: {e}")
            self._signal_fallback_active = True
            self._alert_signal_fallback(f"{type(e).__name__}: {e}")
            return 0.0

    def _fetch_multi(self) -> dict:
        """Shared fetch wrapper with a data-outage circuit breaker.

        Both signal and ATR depend on ``MultiTickerFetcher.fetch()`` — if it
        returns ``{}`` (which is fail-open at the source: any single-ticker
        failure drops the whole dict), every downstream computation degrades.
        Track consecutive failures across callers and auto-pause the loop so
        operators can triage rather than watching the bot trade on stale data.

        Dedup uses ``_bar_count`` (per-tick) so the two callers on a single
        tick increment once. Failures across separate ticks accumulate even
        within one calendar day — a date-based key would never reach the
        threshold during an intraday outage.
        """
        if self._fetcher is None:
            return {}
        try:
            result = self._fetcher.fetch()
            if not result:
                self._fetch_last_error = "fetcher returned empty result"
        except Exception as e:
            self._fetch_last_error = f"{type(e).__name__}: {e}"
            logger.warning(f"Multi-ticker fetch raised: {self._fetch_last_error}")
            result = {}

        if not result:
            if self._fetch_last_failure_tick != self._bar_count:
                self._fetch_last_failure_tick = self._bar_count
                self._fetch_failure_count += 1
                if (
                    self._fetch_failure_count >= self._fetch_circuit_threshold
                    and not self._fetch_circuit_tripped
                ):
                    self._trip_fetch_circuit()
            return {}

        if self._fetch_failure_count > 0 or self._fetch_circuit_tripped:
            logger.info(
                f"Multi-ticker fetch recovered after {self._fetch_failure_count} failures"
            )
        # Clear the circuit flag on a good fetch. Without this, a stuck flag
        # would gate any future logic that reads it even after data is healthy.
        # The operator still has to un-pause via the dashboard (pause is a
        # separate bit), so auto-clearing the flag does not auto-resume trading.
        self._fetch_circuit_tripped = False
        self._fetch_failure_count = 0
        self._fetch_last_failure_tick = None
        self._fetch_last_error = None

        # Normalize timestamp tz-awareness across all tickers. MT5 returns
        # tz-aware UTC ("2026-04-29 00:00:00+00:00"); yfinance returns
        # tz-naive ("2026-04-29"). compute_features uses .reindex() to
        # align cross-asset series against the SPY index — mismatched tz
        # awareness silently produces NaN for every aligned column. In MT5
        # mode every cross-asset feature (VIX, TLT, HYG, DXY, VVIX, SKEW)
        # becomes NaN, dropna kills every row, and the bot logs "No
        # settled feature row" on every bar without trading. Coerce to
        # tz-naive UTC (matching yfinance's convention) so .reindex
        # alignment works.
        for ticker, df in result.items():
            if "timestamp" not in df.columns:
                continue
            ts = pd.to_datetime(df["timestamp"], errors="coerce")
            if hasattr(ts, "dt") and ts.dt.tz is not None:
                df = df.copy()
                df["timestamp"] = ts.dt.tz_convert("UTC").dt.tz_localize(None)
                result[ticker] = df

        # Add a "SPY" alias for the MT5 primary symbol so the feature engine
        # can find it. compute_features hardcodes the key "SPY" in REQUIRED
        # but when provider=mt5 the fetcher's tickers list has the MT5
        # symbol (e.g. "US500.sim") in slot 0 — the dict it returns is
        # keyed by that, not "SPY". Without this alias every signal
        # computation raises MissingTickerError and the bot trades zero
        # times in MT5 mode.
        #
        # Critical: ALIAS, not rename. ``_daily_atr`` looks up ``self._symbol``
        # (= the MT5 ticker, e.g. "US500.sim") and must keep finding the
        # data under that key. A pop()-style rename served the feature
        # engine but silently broke the ATR fetch — bot would compute a
        # signal but then fail-closed on ATR with "fetcher returned no SPY
        # data". Keeping both keys pointing at the same DataFrame satisfies
        # both call sites.
        provider = self._config.get("broker", {}).get("provider", "alpaca")
        if provider == "mt5":
            mt5_symbol = (
                self._config.get("broker", {}).get("mt5", {}).get("symbol")
            )
            if mt5_symbol and mt5_symbol in result and "SPY" not in result:
                result["SPY"] = result[mt5_symbol]

        self._check_stale_tickers()
        self._update_vix_cache(result)
        return result

    def _update_vix_cache(self, multi_bars: dict) -> None:
        """Refresh ``self._last_vix_close`` from the latest multi-ticker fetch.

        Tries ``^VIX`` first (the primary regime proxy in the feature set),
        then ``VIX``/``$VIX`` aliases some providers use. Silent no-op if
        neither is present or the frame lacks a close column — the attribute
        just stays at its prior value.
        """
        for key in ("^VIX", "VIX", "$VIX"):
            df = multi_bars.get(key)
            if df is None or getattr(df, "empty", True):
                continue
            if "close" not in df.columns:
                continue
            try:
                val = float(df["close"].iloc[-1])
            except Exception:
                continue
            if val > 0:
                self._last_vix_close = val
            return

    def _check_stale_tickers(self) -> None:
        """Surface secondary-ticker stale-cache reuse to the operator.

        A "successful" fetch can still serve cached copies for any ticker that
        failed today — silent edge degradation. Alert when the count crosses a
        threshold so we don't keep trading on a half-stale feature set.
        """
        if self._fetcher is None:
            return
        stale = getattr(self._fetcher, "last_stale_tickers", None)
        if not isinstance(stale, dict) or not stale:
            return
        # Threshold: any 2+ tickers stale, OR any single ticker > 1 day old.
        max_age = max(stale.values())
        if len(stale) >= 2 or max_age >= 2:
            if not self._should_send_alert("stale_tickers"):
                return
            details = ", ".join(f"{t}={age}d" for t, age in sorted(stale.items()))
            msg = (
                f"Stale ticker fallback active: {details}. Edge quality may be "
                "degraded — investigate upstream data sources."
            )
            logger.warning(msg)
            try:
                self._notifier.send_error(msg, context="stale_tickers")
            except Exception:
                logger.exception("notifier failed on stale-ticker alert")

    def _trip_fetch_circuit(self) -> None:
        """Pause the loop and alert when the data-outage threshold trips.

        Pause persists until an operator manually resumes via the dashboard —
        auto-resume on the next good fetch would hide intermittent issues.
        Flags are written to SQLite so a restart mid-outage rehydrates them
        instead of silently resuming trading on whatever the fetcher serves.
        """
        self._fetch_circuit_tripped = True
        self._paused = True
        self._pause_reason = "fetch_circuit"
        self._save_halt_flags()
        logger.error(
            f"Fetch circuit breaker tripped after "
            f"{self._fetch_failure_count} consecutive failures — loop paused."
        )
        try:
            self._notifier.send_error(
                f"Data-outage circuit breaker tripped "
                f"({self._fetch_failure_count} consecutive fetch failures). "
                f"Loop paused — resume manually once upstream data is healthy.",
                context="fetch_circuit_breaker",
            )
        except Exception:
            logger.exception("Notifier failed while reporting fetch circuit trip")

    def _track_repeated_failure(self, context: str, detail: str) -> None:
        """Record a recoverable failure and alert at first occurrence + every
        ``failure_escalate_at`` occurrences thereafter.

        Use this in scheduled-job ``except Exception`` branches where the
        existing pattern was "log and move on" — those branches preserve uptime
        but hide recurring degraded states. Pair with ``_clear_repeated_failure``
        on success so the counter resets and the next outage gets a clean alert.
        """
        count = self._failure_counts.get(context, 0) + 1
        self._failure_counts[context] = count

        if count == 1:
            try:
                self._notifier.send_error(
                    f"{context} failure: {detail}",
                    context=context,
                )
            except Exception:
                logger.exception("notifier failed reporting first failure")
            return

        if count % self._failure_escalate_at == 0:
            try:
                self._notifier.send_error(
                    f"{context} has failed {count} times in a row — investigate. "
                    f"Latest: {detail}",
                    context=f"{context}_escalation",
                )
            except Exception:
                logger.exception("notifier failed reporting escalation")

    def _clear_repeated_failure(self, context: str) -> None:
        """Reset the repeated-failure counter for ``context``.

        Call from the success path so a recovered service gets a fresh first-
        failure alert next time, instead of silently rolling into the prior
        escalation cadence."""
        self._failure_counts.pop(context, None)

    def _should_send_alert(self, context: str) -> bool:
        """Rate-limiter for operational alerts.

        A sustained upstream outage would otherwise fire on every tick (26 per
        session) with the same context, drowning real signals. The first
        failure in a context passes through; repeats within the throttle
        window are suppressed. A successful recovery (caller clears the
        failure state) resets the throttle next time it trips.
        """
        now_s = time.monotonic()
        last = self._alert_throttle.get(context)
        if last is not None and (now_s - last) < self._alert_throttle_window_s:
            return False
        self._alert_throttle[context] = now_s
        return True

    def _alert_signal_fallback(self, detail: str) -> None:
        """Notify operators when signal computation falls back to 0.0.

        A silently-zeroed signal keeps the bot flat without operator awareness,
        which means data/model issues can persist unseen. Throttled per
        context so a multi-hour outage doesn't spam Discord on every tick.
        """
        if not self._should_send_alert("compute_signal"):
            return
        try:
            self._notifier.send_error(
                f"Signal fell back to 0.0 — bot will not trade until resolved. {detail}",
                context="compute_signal",
            )
        except Exception:
            logger.exception("Notifier failed while reporting signal fallback")

    def _compute_regime(self) -> str | None:
        """Classify the current market regime from the daily multi-ticker cache.

        Returns ``None`` when inputs are missing (no fetcher / no primary
        daily / insufficient SMA-200 history) so the engine falls back to
        regime-agnostic behaviour rather than mis-gating on stale data.
        The VIX cache is maintained by ``_update_vix_cache`` off the same
        multi-ticker fetch the signal uses — no extra REST traffic.
        """
        if self._last_vix_close is None or self._last_vix_close <= 0:
            return None
        if self._fetcher is None:
            return None
        cache = getattr(self._fetcher, "_cache", {})
        spy_df = cache.get(self._symbol)
        if spy_df is None or getattr(spy_df, "empty", True):
            return None
        # Only use settled bars (same filter as signal/ATR) so today's partial
        # close doesn't flip the SMA ratio.
        settled = spy_df
        if "timestamp" in settled.columns:
            today = self._now().date()
            ts_dates = pd.to_datetime(settled["timestamp"]).dt.date
            settled = settled.loc[ts_dates < today]
        if len(settled) < 200 or "close" not in settled.columns:
            return None
        try:
            closes = settled["close"]
            latest_close = float(closes.iloc[-1])
            sma200 = float(closes.tail(200).mean())
        except Exception:
            return None
        if sma200 <= 0 or latest_close <= 0:
            return None
        from src.features.regime import classify
        snap = classify(
            vix=float(self._last_vix_close),
            close=latest_close,
            sma200=sma200,
        )
        self._current_regime = snap.regime
        return snap.regime

    def _compute_atr(self, bars, window: int = 14) -> float:
        """Compute ATR from bar data."""
        if len(bars) < window + 1:
            return 0.0
        highs = bars["high"].values[-window - 1:]
        lows = bars["low"].values[-window - 1:]
        closes = bars["close"].values[-window - 1:]

        tr_values = []
        for i in range(1, len(highs)):
            tr = max(
                highs[i] - lows[i],
                abs(highs[i] - closes[i - 1]),
                abs(lows[i] - closes[i - 1]),
            )
            tr_values.append(tr)

        return sum(tr_values) / len(tr_values) if tr_values else 0.0

    def _daily_atr(self, bars_fallback=None, window: int = 14) -> float:
        """Return previous-day daily ATR from the multi-ticker fetcher.

        Live stops must be calibrated on the same horizon the model was trained
        with — daily ATR, not intraday. Fails closed on fetch failure: returns
        the last known good daily ATR rather than the intraday buffer, since
        intraday ATR is ~5-10x smaller and would collapse stops to noise.

        The only path that still uses ``bars_fallback`` is the no-fetcher case
        (tests with no tickers configured) — in production the fetcher is
        always present, so this branch never runs live.
        """
        today = self._now().date()
        if self._atr_cache_date == today and self._atr_cache_value is not None:
            return self._atr_cache_value

        if self._fetcher is None:
            # Test/no-ticker bootstrap path only.
            return self._compute_atr(bars_fallback) if bars_fallback is not None else 0.0

        spy_daily = None
        fetch_error: str | None = None
        multi_bars = self._fetch_multi()
        if multi_bars:
            spy_daily = multi_bars.get(self._symbol)
        else:
            fetch_error = "multi-ticker fetch returned no data"

        def _fail_closed(reason: str) -> float:
            self._atr_fallback_active = True
            if (
                self._last_valid_daily_atr is not None
                and self._last_valid_daily_atr_date is not None
            ):
                # Count trading-day distance, not calendar days. A Monday
                # after a Friday outage is 3 calendar days but 0 trading
                # days — calendar-day math would wrongly block entries
                # past the weekend.
                age_days = trading_days_between(
                    self._last_valid_daily_atr_date, today
                )
                if self._atr_max_staleness_days <= 0 or age_days <= self._atr_max_staleness_days:
                    logger.error(
                        f"Daily ATR fail-closed: {reason}. Using last known good "
                        f"ATR={self._last_valid_daily_atr:.4f} (age={age_days}d)"
                    )
                    self._alert_atr_fallback(reason, self._last_valid_daily_atr)
                    return self._last_valid_daily_atr
                logger.error(
                    f"Daily ATR fail-closed: {reason}. Cached ATR age={age_days}d "
                    f"exceeds max {self._atr_max_staleness_days}d — returning 0.0 "
                    f"(entries will be blocked)."
                )
                self._alert_atr_fallback(
                    f"{reason} (cache stale: {age_days}d > {self._atr_max_staleness_days}d)",
                    0.0,
                )
                return 0.0
            logger.error(
                f"Daily ATR fail-closed: {reason}. No prior ATR cached — "
                f"returning 0.0 (entries will be blocked)."
            )
            self._alert_atr_fallback(reason, 0.0)
            return 0.0

        if spy_daily is None or spy_daily.empty:
            return _fail_closed(fetch_error or "fetcher returned no SPY data")

        settled = spy_daily
        if "timestamp" in settled.columns:
            ts_dates = pd.to_datetime(settled["timestamp"]).dt.date
            settled = settled.loc[ts_dates < today]

        if len(settled) < window + 1:
            return _fail_closed(f"only {len(settled)} settled daily bars (need >{window})")

        high = settled["high"]
        low = settled["low"]
        close = settled["close"]
        prev_close = close.shift(1)
        tr = pd.concat(
            [high - low, (high - prev_close).abs(), (low - prev_close).abs()],
            axis=1,
        ).max(axis=1)
        atr_series = tr.rolling(window=window, min_periods=window).mean()
        atr_val = float(atr_series.iloc[-1])

        if pd.isna(atr_val) or atr_val <= 0:
            return _fail_closed(f"computed ATR invalid ({atr_val})")

        self._atr_cache_value = atr_val
        self._atr_cache_date = today
        self._last_valid_daily_atr = atr_val
        self._last_valid_daily_atr_date = today
        self._atr_fallback_active = False
        return atr_val

    def _alert_atr_fallback(self, reason: str, used_atr: float) -> None:
        """Alert when daily ATR falls back, throttled per context.

        Message includes cache age (when available) so operators see how stale
        the fallback value is without grepping logs. A used_atr of 0.0 means
        the fallback is blocking entries entirely — loud wording so it doesn't
        read as a benign notice.
        """
        if not self._should_send_alert("daily_atr_fallback"):
            return
        age_days: int | None = None
        if self._last_valid_daily_atr_date is not None:
            age_days = trading_days_between(
                self._last_valid_daily_atr_date, self._now().date()
            )
        age_str = f" (cached age={age_days}td)" if age_days is not None else ""
        severity = "BLOCKED" if used_atr <= 0 else "DEGRADED"
        try:
            self._notifier.send_error(
                f"Daily ATR {severity}: {reason}. Using ATR={used_atr:.4f}{age_str}",
                context="daily_atr_fallback",
            )
        except Exception:
            logger.exception("Notifier failed while reporting ATR fallback")

    def _maybe_recalibrate_kelly(self) -> None:
        """Push rolling win_rate/avg_win/avg_loss from live trades to the engine.

        Runs every ``_kelly_recalibrate_every`` closed exits. Silently no-ops
        when disabled, when metrics is absent, or when the sample can't
        yield a valid stats dict (no winners or no losers in the window).
        The ExecutionEngine itself validates the numbers before applying
        them, so sizing cannot be silently zeroed by a short pathological
        window.
        """
        if (
            self._kelly_recalibrate_every <= 0
            or self._metrics is None
            or self._exits_since_kelly_update < self._kelly_recalibrate_every
        ):
            return

        stats = self._metrics.rolling_kelly_stats(n_trades=self._kelly_window_trades)
        self._exits_since_kelly_update = 0
        if stats is None:
            return

        # Don't recalibrate from a partially-populated window. With the
        # default kelly_window_trades=60 and kelly_recalibrate_every=20, the
        # FIRST recalibration fires at exit #20 with only 20 real exits in
        # the metrics DB — high-variance win_rate/avg_win/avg_loss feeding
        # full-Kelly sizing at 30% max. Wait until the rolling window is
        # fully populated before letting Kelly drift from configured stats.
        if stats["n"] < self._kelly_window_trades:
            logger.info(
                f"Kelly recalibration skipped: only {stats['n']} trades in "
                f"window (need {self._kelly_window_trades}). Will retry next "
                "recalibration cycle."
            )
            return

        self._engine.update_sizing_stats(
            win_rate=stats["win_rate"],
            avg_win=stats["avg_win"],
            avg_loss=stats["avg_loss"],
        )
        logger.info(
            f"Kelly recalibrated from last {stats['n']} trades: "
            f"win_rate={stats['win_rate']:.3f}, "
            f"avg_win={stats['avg_win']:.4f}, "
            f"avg_loss={stats['avg_loss']:.4f}"
        )
        self._maybe_adapt_threshold()

    def _maybe_adapt_threshold(self) -> None:
        """Widen signal_threshold when rolling live Sharpe decays.

        Uses the same DB pull as RollingKelly but feeds the pnl list (not the
        aggregate win_rate/avg_win/avg_loss). Writes the computed threshold
        back to the engine via ``set_signal_threshold`` so the next entry
        gate uses it. Silently no-ops if the adapter is disabled or the
        sample is too small.
        """
        if self._adaptive_threshold is None or self._metrics is None:
            return
        try:
            rows = self._metrics.db.conn.execute(
                "SELECT pnl_pct FROM execution_events "
                "WHERE event_type = 'exit' AND pnl_pct IS NOT NULL "
                "ORDER BY timestamp DESC LIMIT ?",
                (int(self._kelly_window_trades),),
            ).fetchall()
        except Exception:
            logger.exception("adaptive_threshold query failed")
            return
        pnls = [float(r[0]) for r in rows]
        prev = self._adaptive_threshold.current_multiplier
        self._adaptive_threshold.update(pnls)
        new = self._adaptive_threshold.threshold
        if self._adaptive_threshold.current_multiplier != prev:
            logger.info(
                f"Adaptive threshold: multiplier {prev:.2f} -> "
                f"{self._adaptive_threshold.current_multiplier:.2f}, "
                f"threshold -> {new:.3f} "
                f"(sharpe={self._adaptive_threshold.last_sharpe:.2f})"
            )
        self._engine.set_signal_threshold(new)

    def _entry_allowed_by_freshness_guard(self) -> bool:
        """Block same-day re-entries off an unchanged cached daily signal.

        The signal is cached per trading day and cooldown is short (~2h on
        15-min bars). Without this gate, a stop-out followed by cooldown
        would re-enter with the same stale conviction — effectively doubling
        exposure to a call the model made once at yesterday's close.

        Rules, evaluated in order:
          1. First entry of the day is always allowed.
          2. Hard cap at ``max_entries_per_day`` (default 1).
          3. If the cap is > 1, require the cached signal score to have
             moved by at least ``reentry_signal_delta`` since the last
             entry — a purely-cooldown re-entry with identical score
             carries no new information.
        """
        today = self._now().date()
        if self._entries_today_date != today:
            # Roll the counter on day turnover. _daily_reset also does this
            # at market open, but this keeps correctness if the scheduler
            # job is missed (e.g. late start) so the guard never silently
            # uses yesterday's counts.
            self._entries_today = 0
            self._entries_today_date = today
            self._last_entry_signal_score = None

        if self._entries_today >= self._max_entries_per_day:
            logger.info(
                f"Entry blocked by freshness guard: "
                f"entries_today={self._entries_today} "
                f">= max_entries_per_day={self._max_entries_per_day}"
            )
            return False

        if (
            self._last_entry_signal_score is not None
            and self._reentry_signal_delta > 0.0
            and abs(self._last_signal_score - self._last_entry_signal_score)
            < self._reentry_signal_delta
        ):
            logger.info(
                f"Entry blocked by freshness guard: signal score "
                f"{self._last_signal_score:+.3f} too close to prior entry "
                f"score {self._last_entry_signal_score:+.3f} "
                f"(Δ<{self._reentry_signal_delta})"
            )
            return False

        return True

    def _record_entry_for_freshness_guard(self) -> None:
        today = self._now().date()
        if self._entries_today_date != today:
            self._entries_today = 0
            self._entries_today_date = today
        self._entries_today += 1
        self._last_entry_signal_score = self._last_signal_score

    def _execute_action(self, action: TradeAction, current_price: float) -> float | None:
        """Submit an order, wait for terminal status, return the fill price.

        Returns the ``filled_avg_price`` only after the broker confirms
        ``filled``. On reject / cancel / timeout / partial fill the return is
        ``None`` so the engine does not commit, keeping engine state aligned
        with the broker. The returned fill price is used by the caller to
        rebuild the proposal with actual entry/exit prices, so risk manager
        and trade log reflect executed reality rather than theoretical close.
        """
        try:
            account = self._broker.get_account()
            equity = account.equity
            buying_power = account.buying_power

            if action.action in ("buy", "sell"):
                if self._paused or self._killed:
                    logger.info(f"{'Kill switch' if self._killed else 'Paused'} — skipping entry {action.action}")
                    return None
                if not self._entry_allowed_by_freshness_guard():
                    return None
                if not self._reconcile_before_entry():
                    return None
                # Apply notional caps (max_notional_pct and buying_power) before
                # handing off to the broker's quantize_size for instrument-specific
                # rounding (shares for Alpaca, lots for MT5).
                _eq = float(equity)
                _pr = float(current_price)
                _requested_notional = action.size * _eq
                _capped_notional = min(_requested_notional, self._max_notional_pct * _eq)
                if buying_power is not None:
                    _capped_notional = min(_capped_notional, float(buying_power))
                _capped_size_frac = _capped_notional / _eq if _eq > 0 else 0.0

                # Combined-exposure cap across all bots. BTC and forex bots
                # check this before entering; the equity bot must too. Without
                # this, equity could enter at 30% while BTC + forex are
                # already at 27%, pushing combined exposure to 57% — under
                # the 60% cap today but a single sizing change would breach.
                # Fail-CLOSED on exception (matches BTC/forex pattern):
                # missing the cap on a transient DB blip is worse than
                # missing one entry. Equity bot uses provider="mt5" for
                # state scoping (matches StateManager.provider).
                provider = self._config.get("broker", {}).get("provider", "alpaca")
                if provider == "mt5" and _capped_size_frac > 0:
                    combined_cap = float(
                        self._config.get("risk", {})
                        .get("combined_exposure_cap_pct", 0.60)
                    )
                    try:
                        from src.risk.combined_exposure import check_combined_exposure
                        allowed, combined_pct = check_combined_exposure(
                            db=self._state._db,
                            equity=_eq,
                            this_provider=self._state._provider,
                            this_size_pct=_capped_size_frac,
                            cap_pct=combined_cap,
                        )
                    except Exception as exc:
                        logger.error(
                            "Equity: combined exposure check raised: %s — "
                            "refusing entry (fail-CLOSED)", exc,
                        )
                        try:
                            self._notifier.send_error(
                                f"Equity: combined exposure check failed: {exc}",
                                context="equity_combined_exposure",
                            )
                        except Exception:
                            pass
                        return None
                    if not allowed:
                        logger.warning(
                            "Equity: combined exposure %.2f%% would exceed "
                            "cap %.2f%% — skipping entry",
                            combined_pct * 100, combined_cap * 100,
                        )
                        return None

                # Consensus sizing — modulate this entry by cross-bot direction
                # agreement. See src/risk/consensus_sizing.py. Disabled by default;
                # opt in via risk.consensus_sizing_enabled in settings.yaml.
                consensus_enabled = bool(
                    self._config.get("risk", {}).get("consensus_sizing_enabled", False)
                )
                # Fail-CLOSED on exception via the safe wrapper. Consensus is
                # a defensive layer (designed for -16.4% MaxDD reduction); a
                # kv glitch must not silently disable it. The outer try also
                # catches attribute errors from incompletely-mocked state in
                # tests so the legacy fail-open behaviour remains for those.
                try:
                    from src.risk.consensus_sizing import (
                        compute_consensus_multiplier_safe,
                    )
                    this_dir = 1 if action.action == "buy" else -1
                    _consensus_mult = compute_consensus_multiplier_safe(
                        db=self._state._db,
                        this_provider=self._state._provider,
                        this_direction=this_dir,
                        enabled=consensus_enabled,
                    )
                except AttributeError:
                    # Test-only path: incompletely-mocked StateManager.
                    _consensus_mult = 1.0
                _capped_size_frac = _capped_size_frac * _consensus_mult
                if _consensus_mult < 1.0:
                    logger.info(
                        "Equity: consensus multiplier %.2f → effective size %.2f%%",
                        _consensus_mult, _capped_size_frac * 100,
                    )

                qty = self._broker.quantize_size(
                    size_frac=_capped_size_frac,
                    equity=_eq,
                    price=_pr,
                )
                if qty <= 0:
                    logger.warning(f"Quantized size below minimum -- skipping entry. action.size={action.size}")
                    return None
                # Record pending-entry intent BEFORE the broker round-trip so
                # concurrent BTC/forex cap checks see equity's in-flight
                # notional (audit finding H1). Best-effort: if state isn't
                # accessible (mocked tests / DB blip) we proceed without the
                # intent — the cap check just falls back to its pre-fix
                # behavior, no worse than before.
                _intent_provider = None
                try:
                    from src.risk.combined_exposure import (
                        record_pending_entry, clear_pending_entry,
                    )
                    _intent_provider = self._state._provider
                    record_pending_entry(
                        self._state._db,
                        provider=_intent_provider,
                        size_pct=_capped_size_frac,
                    )
                except Exception as _exc:
                    logger.warning(
                        "Could not record pending-entry intent: %s — "
                        "proceeding without intent guard", _exc,
                    )
                    _intent_provider = None
                def _clear_intent_safe() -> None:
                    if _intent_provider is None:
                        return
                    try:
                        clear_pending_entry(self._state._db, provider=_intent_provider)
                    except Exception:
                        logger.warning("Could not clear pending-entry intent", exc_info=True)
                try:
                    order = self._broker.submit_order(
                        side=action.action,
                        qty=qty,
                        symbol=self._symbol,
                    )
                except MarketClosedError:
                    _clear_intent_safe()
                    # CFD maintenance window or unexpected broker close —
                    # quiet skip, matching BTC/forex behavior. Avoid
                    # Discord-spam since the next bar/tick will retry.
                    logger.info("Equity entry skipped — market closed")
                    return None
                except Exception:
                    _clear_intent_safe()
                    raise
                logger.info(f"Order submitted: {action.action} {qty} {self._symbol} — {order.status}")
                final = self._wait_for_fill(order)
                if final.status != "filled":
                    logger.warning(
                        f"Order {order.id} not filled ({final.status}, "
                        f"{final.filled_qty}/{qty}) — skipping commit"
                    )
                    if (final.filled_qty or 0) > 0:
                        # Residual shares landed on the broker before cancel/reject.
                        # Flatten them so engine and broker stay in sync — otherwise
                        # the orphan sits unwatched (no stops, no MTM, no kill switch).
                        partial_fill_price = (
                            float(final.filled_avg_price)
                            if final.filled_avg_price
                            else float(current_price)
                        )
                        self._flatten_entry_partial(
                            action.action,
                            float(final.filled_qty),
                            entry_price=partial_fill_price,
                            equity=float(equity),
                        )
                    if final.status in ("rejected", "canceled", "expired"):
                        self._notifier.send_error(
                            f"Order {final.status}: {action.action} {qty} {self._symbol}",
                            context=f"order_{final.status}",
                        )
                    return None
                fill_price = final.filled_avg_price if final.filled_avg_price else current_price
                # Stash for _adjust_proposal_to_fill so engine pos.size reflects
                # the executed notional, not the requested Kelly fraction.
                self._last_fill_qty = float(final.filled_qty) if final.filled_qty else float(qty)
                self._last_fill_equity = equity
                # Stash broker ticket for the post-commit stamping below.
                self._last_entry_broker_ref = (
                    str(order.id) if order.id is not None else None
                )
                # Real position persisted upstream; clear the pending intent.
                _clear_intent_safe()
                self._notifier.send_trade({
                    "side": action.action,
                    "entry_price": fill_price,
                    "size": qty,
                    "reason": action.reason,
                })
                if self._metrics is not None:
                    self._metrics.record_entry(
                        timestamp=self._now(),
                        symbol=self._symbol,
                        side=action.action,
                        expected_price=current_price,
                        fill_price=fill_price,
                        qty=qty,
                        signal_score=self._last_signal_score,
                        reason=action.reason,
                    )
                self._record_entry_for_freshness_guard()
                return fill_price

            elif action.action == "close":
                pos = self._broker.get_position(self._symbol)
                if pos is None:
                    logger.warning("Close action but no broker position found")
                    return None
                # Snapshot qty / side / avg_entry_price before submit: some
                # adapters mutate the BrokerPosition instance in place when the
                # order fills, so reading pos.qty after submit would return the
                # post-fill qty — breaking the partial-close retry math.
                pos_qty_at_submit = pos.qty
                pos_side_at_submit = pos.side
                pos_entry_at_submit = pos.avg_entry_price
                close_side = "sell" if pos_side_at_submit == "long" else "buy"
                if action.size >= 1.0:
                    close_qty = pos_qty_at_submit
                else:
                    # Partial close — compute fractional qty preserving float precision
                    # so MT5 fractional lots (0.05, 0.10 etc.) round correctly.
                    close_qty = round(float(pos_qty_at_submit) * float(action.size), 8)
                    min_qty = self._broker.min_order_qty()
                    if close_qty < min_qty or close_qty >= pos_qty_at_submit:
                        logger.warning(
                            f"Skipping partial close: pos.qty={pos_qty_at_submit} too small "
                            f"for size={action.size} (close_qty={close_qty}, min={min_qty}). "
                            f"Mark partial taken."
                        )
                        # Advance stop_state so the same partial does not re-fire every bar.
                        engine_pos = self._engine.position
                        if engine_pos is not None and engine_pos.stop_state is not None:
                            engine_pos.stop_state.partial_taken = True
                        return None
                # Hedging-mode brokers (MT5/FTMO) need the explicit ticket
                # to route as close-by-ticket — see MT5Adapter.submit_order.
                # Engine.position carries the broker_ref recorded at entry.
                _engine_pos = self._engine.position
                _close_ref = (
                    _engine_pos.broker_ref if _engine_pos is not None else None
                )
                order = self._broker.submit_order(
                    side=close_side,
                    qty=close_qty,
                    symbol=self._symbol,
                    position_ref=_close_ref,
                )
                logger.info(f"Close order: {close_side} {close_qty} {self._symbol} — {order.status} ({action.reason})")
                final = self._wait_for_fill(order)
                if final.status != "filled":
                    logger.warning(
                        f"Close order {order.id} not filled ({final.status}, "
                        f"{final.filled_qty}/{close_qty}) — skipping commit"
                    )
                    if (final.filled_qty or 0) > 0:
                        # Partial close: broker position shrank, engine still thinks
                        # it holds the full size. Retry the residual; if the retry
                        # also fails, resize engine down to match the broker so the
                        # leftover shares remain watched by stops and MTM.
                        return self._handle_close_partial_fill(
                            action=action,
                            close_side=close_side,
                            initial_fill_qty=float(final.filled_qty),
                            initial_fill_price=final.filled_avg_price,
                            pos_qty_before=pos_qty_at_submit,
                            pos_avg_entry_price=pos_entry_at_submit,
                            pos_side=pos_side_at_submit,
                            current_price=current_price,
                        )
                    if final.status in ("rejected", "canceled", "expired"):
                        self._notifier.send_error(
                            f"Close order {final.status}: {close_side} {close_qty} {self._symbol}",
                            context=f"close_{final.status}",
                        )
                    return None
                fill_price = final.filled_avg_price if final.filled_avg_price else current_price
                # Stash actual cleared qty so _adjust_proposal_to_fill can
                # thread it into TradeProposal.close_qty for an exact
                # Position.qty decrement.
                self._last_close_qty = float(final.filled_qty) if final.filled_qty else float(close_qty)
                pnl_pct = (
                    (fill_price - pos.avg_entry_price) / pos.avg_entry_price
                    if pos.side == "long"
                    else (pos.avg_entry_price - fill_price) / pos.avg_entry_price
                )
                self._notifier.send_trade({
                    "side": pos.side,
                    "entry_price": pos.avg_entry_price,
                    "exit_price": fill_price,
                    "size": close_qty,
                    "exit_reason": action.reason,
                    "pnl": pnl_pct,
                })
                if self._metrics is not None:
                    self._metrics.record_exit(
                        timestamp=self._now(),
                        symbol=self._symbol,
                        side=close_side,
                        expected_price=current_price,
                        fill_price=fill_price,
                        qty=close_qty,
                        exit_reason=action.reason,
                        pnl_pct=pnl_pct,
                        vix_close=self._last_vix_close,
                    )
                self._exits_since_kelly_update += 1
                self._maybe_recalibrate_kelly()
                # Track realized PnL in FTMO daily history for consistency rule.
                _dollar_pnl = pnl_pct * float(close_qty) * float(pos.avg_entry_price)
                self._track_ftmo_daily_pnl(_dollar_pnl)
                return fill_price

        except Exception as e:
            logger.exception(f"Failed to execute action {action}: {e}")
            self._notifier.send_error(str(e), context=f"execute_{action.action}")
            return None

        return None

    def _adjust_proposal_to_fill(self, p: TradeProposal, fill_price: float, atr: float) -> None:
        """Rewrite proposal price fields using the actual fill price.

        Without this, engine state / risk manager / trade log see the
        theoretical close used for decision-making, not the price that
        actually cleared. For entries, the stop state is rebuilt around the
        fill price so SL/TP/trailing levels are anchored on executed entry.
        """
        from src.execution.engine import Position
        from src.execution.stops import StopState

        if p.kind in ("enter_long", "enter_short"):
            assert p.new_position is not None
            old = p.new_position
            # Reconcile size to the executed notional. broker.quantize_size may have
            # capped qty by buying_power or max_notional_pct, so the requested
            # Kelly fraction overstates what actually cleared. Risk manager P&L
            # = raw_pnl * size, so an inflated size inflates kill-switch math.
            actual_size = old.size
            actual_qty = 0
            if (
                self._last_fill_qty is not None
                and self._last_fill_equity is not None
                and self._last_fill_equity > 0
            ):
                actual_size = (self._last_fill_qty * fill_price) / self._last_fill_equity
                actual_qty = float(self._last_fill_qty)
            stop_state = StopState.from_entry(
                side=old.side,
                entry_price=fill_price,
                atr=atr,
                atr_stop_loss_mult=self._engine._atr_stop_loss_mult,
                atr_take_profit_mult=self._engine._atr_take_profit_mult,
                trailing_stop_pct=self._engine._trailing_stop_pct,
                partial_profit_pct=self._engine._partial_profit_pct,
                partial_profit_threshold=self._engine._partial_profit_threshold,
                time_stop_bars=self._engine._time_stop_bars,
                entry_bar=old.entry_bar,
            )
            p.new_position = Position(
                side=old.side,
                entry_price=fill_price,
                entry_bar=old.entry_bar,
                entry_time=old.entry_time,
                size=actual_size,
                qty=actual_qty,
                stop_state=stop_state,
            )
            p.action.price = fill_price
            return

        if p.kind in ("full_close", "partial_close"):
            pos = self._engine.position
            if pos is None:
                return
            raw_pnl = (
                (fill_price - pos.entry_price) / pos.entry_price
                if pos.side == "long"
                else (pos.entry_price - fill_price) / pos.entry_price
            )
            p.exit_price = fill_price
            p.raw_pnl = raw_pnl
            p.action.price = fill_price

            # Broker partially filled a close → reconcile the proposal with
            # the actual filled fraction. Applies to BOTH full_close (demote
            # to partial_close) and an already-partial_close where the
            # broker filled even less than requested. Without this the
            # engine decrements pos.size by the REQUESTED fraction even
            # though the broker only cleared `pending` of it, leaving the
            # engine convinced it holds less than the broker still does.
            pending = self._pending_close_fill_fraction
            self._pending_close_fill_fraction = None
            if pending is not None and pending < 1.0:
                if p.kind == "full_close":
                    p.kind = "partial_close"
                    p.partial_fraction = pending
                    p.close_equity_frac = pending * pos.size
                    p.exit_reason = p.exit_reason or "partial_fill_residual"
                    p.new_stop_state = pos.stop_state
                elif p.kind == "partial_close":
                    # Engine intended to close `partial_fraction` of pos; broker
                    # only cleared `pending` of THAT amount. Effective close
                    # fraction is partial_fraction × pending.
                    orig_frac = float(p.partial_fraction or 0)
                    eff_frac = orig_frac * pending
                    orig_close_eq = float(p.close_equity_frac or 0)
                    p.partial_fraction = eff_frac
                    p.close_equity_frac = orig_close_eq * pending
                    p.exit_reason = p.exit_reason or "partial_fill_partial_close"

            # Thread actual cleared share count into the proposal so the
            # engine decrements Position.qty by exactly what the broker
            # filled — not a fraction × pos.qty approximation.
            if self._last_close_qty is not None:
                p.close_qty = self._last_close_qty
                self._last_close_qty = None

    def _update_unrealized_pnl(self, current_price: float) -> None:
        """Push current unrealized P&L into the risk manager for MTM gating.

        Without this the kill-switch and daily-loss limits only trip on
        realized exits — a deep intraday drawdown on an open position could
        breach the loss ceiling before a stop fires. The fraction is
        account-weighted ``raw_pnl * position.size`` so it combines linearly
        with the realized tallies the risk manager already tracks.
        """
        rm = self._engine._risk_manager
        pos = self._engine.position
        if pos is None or pos.entry_price <= 0:
            rm.update_unrealized(0.0)
            return
        if pos.side == "long":
            raw_pnl = (current_price - pos.entry_price) / pos.entry_price
        else:
            raw_pnl = (pos.entry_price - current_price) / pos.entry_price
        rm.update_unrealized(raw_pnl * pos.size)

    def _check_mtm_kill_switch(self, now: datetime) -> tuple[bool, str | None]:
        """Trip kill switch / daily halt if current MTM has already breached.

        Returns ``(halted, pending_flatten_reason)``. When ``halted`` is True
        the caller must skip new entries this tick. When
        ``pending_flatten_reason`` is non-None the caller should run
        ``_flatten_on_halt_now(now, halt_reason=pending_flatten_reason)``
        AFTER releasing ``_decision_lock`` — broker submit + wait_for_fill
        can take seconds and must not starve other bar handlers (the EOD
        force-close in particular fires within a 60s window of 16:00 ET).
        """
        rm = self._engine._risk_manager
        allowed, reason = rm.can_trade(now)
        if allowed:
            return False, None
        pending_flatten: str | None = None
        if reason == "kill_switch" and not self._killed:
            logger.error(
                f"Kill switch tripped on MTM: cumulative+unrealized "
                f"{rm._cumulative_pnl + rm._unrealized_pnl:+.4f}"
            )
            self._killed = True
            self._paused = True
            self._save_halt_flags()
            if self._flatten_on_halt and self._engine.position is not None:
                pending_flatten = "mtm_kill_switch"
            msg = (
                "KILL SWITCH tripped on mark-to-market drawdown — trading halted"
                + (" — flatten queued." if pending_flatten else ". Position still armed with stops.")
            )
            try:
                self._notifier.send_error(msg, context="mtm_kill_switch")
            except Exception:
                logger.exception("Notifier failed on MTM kill switch")
        elif reason == "daily_loss" and not self._paused:
            logger.error(
                f"Daily loss limit tripped on MTM: daily+unrealized "
                f"{rm._daily_pnl + rm._unrealized_pnl:+.4f}"
            )
            self._paused = True
            self._pause_reason = "mtm_daily_loss"
            self._save_halt_flags()
            if self._flatten_on_halt and self._engine.position is not None:
                pending_flatten = "mtm_daily_loss"
            msg = (
                "Daily loss limit tripped on mark-to-market drawdown — "
                + ("flatten queued and new entries halted for the day."
                   if pending_flatten
                   else "new entries halted for the day.")
            )
            try:
                self._notifier.send_error(msg, context="mtm_daily_loss")
            except Exception:
                logger.exception("Notifier failed on MTM daily-loss")
        return True, pending_flatten

    def _flatten_on_halt_now(self, now: datetime, *, halt_reason: str) -> bool:
        """Close any open position immediately when an MTM halt trips.

        Returns True if a close was submitted and filled. When
        ``flatten_on_halt`` is disabled, returns False without touching the
        broker — the existing stop/trailing stop logic is left to handle the
        exit. Errors are logged and swallowed: the halt is already active
        regardless, and the next tick's reconcile will catch any drift.
        """
        if not self._flatten_on_halt:
            return False
        if self._engine.position is None:
            return False
        try:
            pos = self._broker.get_position(self._symbol)
        except BrokerAPIError as exc:
            logger.error(f"flatten-on-halt: broker.get_position failed: {exc}")
            return False
        if pos is None:
            self._engine.position = None
            self._state.save_position(None)
            return False
        close_side = "sell" if pos.side == "long" else "buy"
        _engine_pos = self._engine.position
        _close_ref = _engine_pos.broker_ref if _engine_pos is not None else None
        try:
            order = self._broker.submit_order(
                side=close_side, qty=pos.qty, symbol=self._symbol,
                position_ref=_close_ref,
            )
        except Exception as exc:
            logger.exception(f"flatten-on-halt: submit_order failed: {exc}")
            try:
                self._notifier.send_error(
                    f"FLATTEN-ON-HALT FAILED — submit_order raised: {exc}. "
                    f"Position remains open ({pos.qty} {self._symbol}) past "
                    f"halt threshold (reason={halt_reason}). MANUAL "
                    "INTERVENTION REQUIRED.",
                    context="flatten_on_halt_failed",
                )
            except Exception:
                logger.exception("notifier failed on flatten_on_halt_failed alert")
            return False
        final = self._wait_for_fill(order)
        if final.status != "filled":
            logger.error(
                f"flatten-on-halt close did not fill ({final.status}, "
                f"{final.filled_qty}/{pos.qty}) — position may remain open"
            )
            try:
                self._notifier.send_error(
                    f"FLATTEN-ON-HALT DID NOT FILL — order status={final.status}, "
                    f"filled={final.filled_qty}/{pos.qty}. Position {pos.qty} "
                    f"{self._symbol} remains open past halt threshold "
                    f"(reason={halt_reason}). MANUAL INTERVENTION REQUIRED.",
                    context="flatten_on_halt_failed",
                )
            except Exception:
                logger.exception("notifier failed on flatten_on_halt_failed alert")
            return False
        fill_price = (
            final.filled_avg_price if final.filled_avg_price else pos.avg_entry_price
        )
        self._engine._close_position(self._bar_count, now, fill_price, halt_reason)
        self._state.save_position(None)
        self._persist_risk_state()
        logger.warning(
            f"flatten-on-halt: closed {pos.qty} {self._symbol} @ {fill_price:.2f} "
            f"(reason={halt_reason})"
        )
        return True

    def _reconcile_before_entry(self) -> bool:
        """Verify broker-engine position parity before placing a new entry.

        The timeout path cancels pending orders, but a race remains: Alpaca
        could fill just before the cancel request lands. If engine believes
        it's flat while the broker holds shares, a fresh Kelly entry would
        stack exposure on top of the orphan.

        Orphan handling: engine-flat but broker-long (or short) → submit an
        immediate flattening order so the next entry proceeds against a clean
        book. Side mismatch (engine-long, broker-short or vice versa) is still
        aborted; that implies a deeper state desync that warrants operator
        review before any automated action.

        Returns True when it is safe to submit the entry, False otherwise.
        """
        try:
            broker_pos = self._broker.get_position(self._symbol)
        except BrokerAPIError as exc:
            logger.error(f"Pre-entry get_position failed: {exc} — skipping entry")
            self._notifier.send_error(
                f"Pre-entry reconcile failed ({exc}) — entry skipped",
                context="reconcile_entry",
            )
            return False

        engine_pos = self._engine.position
        if broker_pos is None:
            return True

        if engine_pos is None:
            flattened = self._auto_flatten_orphan(broker_pos)
            if flattened:
                logger.warning(
                    f"Orphan broker position flattened automatically: "
                    f"{broker_pos.side} {broker_pos.qty} {self._symbol}. "
                    "Entry skipped for this bar — re-evaluates next tick."
                )
                self._notifier.send_error(
                    f"Orphan broker position auto-flattened "
                    f"({broker_pos.side} {broker_pos.qty} {self._symbol}). "
                    "Entry skipped this bar.",
                    context="orphan_position_flattened",
                )
            else:
                self._notifier.send_error(
                    f"Orphan broker position ({broker_pos.side} {broker_pos.qty} "
                    f"{self._symbol}) — auto-flatten failed; manual reconcile required",
                    context="orphan_position",
                )
            # Always skip the entry on this bar — orphan handling must not
            # stack with a fresh Kelly entry in the same tick. Next bar,
            # broker should report flat and we proceed normally.
            return False

        if broker_pos.side != engine_pos.side:
            logger.error(
                f"Side mismatch: broker={broker_pos.side} engine={engine_pos.side} "
                f"— skipping entry"
            )
            self._notifier.send_error(
                f"Broker/engine side mismatch (broker={broker_pos.side}, "
                f"engine={engine_pos.side}) — entry skipped; reconcile required",
                context="side_mismatch",
            )
            return False

        return True

    def _auto_flatten_orphan(self, broker_pos) -> bool:
        """Close an orphan broker position (engine is flat, broker is not).

        Returns True on a clean full fill, False otherwise. Non-fills are
        escalated via the caller's alert path; we do not retry here — the
        next tick's reconcile will re-attempt or downgrade to a manual flag.

        On a clean flatten we also book the realised PnL (broker avg entry vs.
        counter fill) through the risk manager and trade log — otherwise an
        orphan that cost us real capital never shows up in daily-loss or
        kill-switch accounting.
        """
        close_side = "sell" if broker_pos.side == "long" else "buy"
        try:
            order = self._broker.submit_order(
                side=close_side, qty=broker_pos.qty, symbol=self._symbol
            )
        except Exception as exc:
            logger.exception(f"Auto-flatten submit failed: {exc}")
            return False
        final = self._wait_for_fill(order)
        if final.status != "filled":
            logger.error(
                f"Auto-flatten did not fully fill ({final.status}, "
                f"{final.filled_qty}/{broker_pos.qty})"
            )
            return False
        exit_price = (
            float(final.filled_avg_price)
            if final.filled_avg_price
            else float(broker_pos.current_price)
        )
        try:
            equity = float(self._broker.get_account().equity)
        except Exception:
            logger.exception("auto_flatten_orphan: get_account failed — skipping PnL accounting")
            equity = None
        if equity is not None:
            self._record_phantom_exit(
                side=broker_pos.side,
                qty=float(final.filled_qty or broker_pos.qty),
                entry_price=float(broker_pos.avg_entry_price),
                exit_price=exit_price,
                equity=equity,
                reason="orphan_flatten",
            )
            # Orphan flatten can take equity past the FTMO floor (the close
            # books realized loss). Without an immediate FTMO recheck the
            # bot may attempt a fresh Kelly entry on the very next tick
            # before the periodic _enforce_ftmo_gates job notices the new
            # equity. Force the gate now so a breach pauses entries
            # synchronously with the orphan close.
            try:
                self._enforce_ftmo_gates()
            except Exception:
                logger.exception(
                    "auto_flatten_orphan: _enforce_ftmo_gates raised — "
                    "next tick's periodic check will retry"
                )
        return True

    def _wait_for_fill(self, order: Order) -> Order:
        """Poll broker until the order reaches a terminal state or timeout.

        Terminal = filled, rejected, canceled, expired. Anything else
        (``new``, ``accepted``, ``partially_filled``, ``pending_new``) keeps
        us waiting up to ``order_fill_timeout_s``.

        On timeout, we actively cancel the order and poll briefly for a
        terminal status. Without the cancel, Alpaca could still fill a pending
        order after we've returned control — the engine would then believe it
        is flat while the broker carries shares, and the next Kelly entry
        would stack exposure on top of an orphan fill.
        """
        terminal = {"filled", "rejected", "canceled", "expired"}
        if order.status in terminal:
            return order

        deadline = time.monotonic() + self._fill_timeout_s
        current = order
        while current.status not in terminal and time.monotonic() < deadline:
            time.sleep(self._fill_poll_s)
            try:
                current = self._broker.get_order(current.id)
            except Exception as e:
                logger.warning(f"get_order({current.id}) failed: {e}")
                return current

        if current.status in terminal:
            return current

        logger.warning(
            f"Order {current.id} still {current.status} after {self._fill_timeout_s}s — "
            f"attempting cancel to prevent orphan fill"
        )
        try:
            self._broker.cancel_order(current.id)
        except Exception as e:
            logger.warning(f"cancel_order({current.id}) failed: {e}")

        cancel_deadline = time.monotonic() + self._cancel_grace_s
        while current.status not in terminal and time.monotonic() < cancel_deadline:
            time.sleep(self._fill_poll_s)
            try:
                current = self._broker.get_order(current.id)
            except Exception as e:
                logger.warning(f"post-cancel get_order({current.id}) failed: {e}")
                break
        return current

    def _flatten_entry_partial(
        self,
        entry_side: str,
        filled_qty: float,
        *,
        entry_price: float,
        equity: float,
    ) -> None:
        """Flatten a residual position left behind by a partially filled entry.

        Why: an entry that times out / cancels with filled_qty > 0 leaves shares
        on the broker that the engine never committed — no stops, no MTM, no
        kill-switch coverage. We submit a counter-order to flatten them so the
        engine-flat invariant holds. If the counter-order itself can't fully
        fill, we escalate loudly: operator must intervene.

        The round-trip (partial entry → counter exit) typically realises a
        small loss from slippage/commissions. Without flowing that loss back
        through the risk manager and trade log, repeated partial-fill churn
        would bleed capital while staying invisible to daily-loss and kill
        switch guardrails. ``entry_price`` is the partial fill's avg fill and
        ``equity`` is the account equity at entry time — we use both to book
        a phantom exit sized as the partial's notional fraction of equity.
        """
        counter_side = "sell" if entry_side == "buy" else "buy"
        logger.warning(
            f"Flattening entry partial fill: {counter_side} {filled_qty} {self._symbol}"
        )
        try:
            counter = self._broker.submit_order(
                side=counter_side, qty=filled_qty, symbol=self._symbol
            )
        except Exception as exc:
            logger.exception(f"Partial-fill flatten submit failed: {exc}")
            self._notifier.send_error(
                f"CRITICAL: partial-fill flatten crashed ({exc}). "
                f"{filled_qty} {self._symbol} shares may remain on broker — manual intervention required.",
                context="partial_fill_stuck",
            )
            return
        counter_final = self._wait_for_fill(counter)
        if counter_final.status != "filled":
            stuck = float(filled_qty) - float(counter_final.filled_qty or 0)
            self._notifier.send_error(
                f"CRITICAL: partial-fill flatten incomplete — {stuck} {self._symbol} "
                f"units still on broker (counter status={counter_final.status}). "
                "Manual reconcile required.",
                context="partial_fill_stuck",
            )
            return
        exit_price = (
            float(counter_final.filled_avg_price)
            if counter_final.filled_avg_price
            else float(entry_price)
        )
        self._record_phantom_exit(
            side="long" if entry_side == "buy" else "short",
            qty=float(counter_final.filled_qty or filled_qty),
            entry_price=float(entry_price),
            exit_price=exit_price,
            equity=float(equity),
            reason="partial_fill_flatten",
        )

    def _handle_close_partial_fill(
        self,
        *,
        action: TradeAction,
        close_side: str,
        initial_fill_qty: float,
        initial_fill_price: float | None,
        pos_qty_before: float,
        pos_avg_entry_price: float,
        pos_side: str,
        current_price: float,
    ) -> float | None:
        """Reconcile a partially filled close so engine size matches broker.

        Strategy: retry the close once for the remaining broker qty. If the
        retry fully fills, combine into one execution; if the retry also fails,
        commit a partial close to the engine so pos.size tracks the leftover
        shares that are still on the book. Alert on anything non-clean.
        """
        self._notifier.send_error(
            f"Close partial fill: {close_side} {initial_fill_qty}/{pos_qty_before} "
            f"{self._symbol} — retrying residual",
            context="close_partial_fill",
        )
        residual_qty = pos_qty_before - initial_fill_qty
        total_filled_qty = initial_fill_qty
        total_fill_notional = (initial_fill_price or current_price) * initial_fill_qty

        if residual_qty > 0:
            try:
                _engine_pos = self._engine.position
                _close_ref = (
                    _engine_pos.broker_ref if _engine_pos is not None else None
                )
                retry = self._broker.submit_order(
                    side=close_side, qty=residual_qty, symbol=self._symbol,
                    position_ref=_close_ref,
                )
                retry_final = self._wait_for_fill(retry)
            except Exception as exc:
                logger.exception(f"Close retry submit failed: {exc}")
                retry_final = None

            if retry_final is not None and (retry_final.filled_qty or 0) > 0:
                retry_fill_price = retry_final.filled_avg_price or current_price
                total_filled_qty += float(retry_final.filled_qty)
                total_fill_notional += retry_fill_price * float(retry_final.filled_qty)

            if retry_final is None or retry_final.status != "filled":
                still_stuck = pos_qty_before - total_filled_qty
                self._notifier.send_error(
                    f"CRITICAL: close retry incomplete — {still_stuck} {self._symbol} "
                    f"shares still on broker after partial + retry. Engine resized to "
                    f"match; next bar should reconcile.",
                    context="close_partial_stuck",
                )

        if total_filled_qty <= 0:
            return None

        avg_fill_price = total_fill_notional / total_filled_qty
        # Stash the filled fraction of the original position so
        # _adjust_proposal_to_fill can demote a full_close proposal to a
        # partial_close when the broker only closed part of the position.
        # Without this, engine.commit(full_close) would clear position=None
        # even though residual shares remain on the broker.
        filled_fraction_of_position = total_filled_qty / pos_qty_before
        filled_fraction_of_position = max(0.0, min(1.0, filled_fraction_of_position))
        self._pending_close_fill_fraction = filled_fraction_of_position
        # Also stash the AUTHORITATIVE filled qty so the engine decrements
        # Position.qty by exactly what the broker cleared, instead of a
        # fraction × pos.qty approximation. The clean-fill path (line ~2042)
        # always set this; the retry path used to leave it None, leading to
        # engine state that disagreed with the broker after partial fills.
        self._last_close_qty = float(total_filled_qty)
        if filled_fraction_of_position < 1.0:
            action.size = filled_fraction_of_position

        pnl_pct = (
            (avg_fill_price - pos_avg_entry_price) / pos_avg_entry_price
            if pos_side == "long"
            else (pos_avg_entry_price - avg_fill_price) / pos_avg_entry_price
        )
        self._notifier.send_trade({
            "side": pos_side,
            "entry_price": pos_avg_entry_price,
            "exit_price": avg_fill_price,
            "size": total_filled_qty,
            "exit_reason": action.reason,
            "pnl": pnl_pct,
        })
        if self._metrics is not None:
            self._metrics.record_exit(
                timestamp=self._now(),
                symbol=self._symbol,
                side=close_side,
                expected_price=current_price,
                fill_price=avg_fill_price,
                qty=total_filled_qty,
                exit_reason=action.reason,
                pnl_pct=pnl_pct,
                vix_close=self._last_vix_close,
            )
        self._exits_since_kelly_update += 1
        self._maybe_recalibrate_kelly()
        # Track realized PnL in FTMO daily history for consistency rule.
        _dollar_pnl = pnl_pct * float(total_filled_qty) * float(pos_avg_entry_price)
        self._track_ftmo_daily_pnl(_dollar_pnl)
        return avg_fill_price

    def _size_to_shares(
        self,
        size_fraction: float,
        equity: float,
        price: float,
        buying_power: float | None = None,
    ) -> int:
        """Convert position size fraction to number of shares.

        NOTE: The live entry path no longer calls this directly; it routes
        through self._broker.quantize_size() instead so MT5 lot-rounding is
        handled by the adapter. This method is retained because existing tests
        call it directly to verify the capping arithmetic in isolation.

        Capped by both the execution engine's sizing fraction and by the
        account's buying power (notional must not exceed buying_power) and
        by ``max_notional_pct`` of equity as a per-order ceiling.
        """
        if price <= 0:
            return 0
        notional_cap_equity = self._max_notional_pct * equity
        requested_notional = size_fraction * equity
        notional = min(requested_notional, notional_cap_equity)
        if buying_power is not None:
            notional = min(notional, buying_power)
        return max(0, int(math.floor(notional / price)))

    def _force_close(self, now: datetime, last_close: float | None = None) -> None:
        """Force-close any open position at end of day with proper accounting.

        Waits for the broker to confirm the close has filled and verifies the
        broker reports flat before clearing local state. If the fill never
        lands, engine state is left untouched so reconcile catches the orphan
        next tick — clearing state while the broker still holds shares would
        leave an undetected overnight position.

        ``last_close`` is used when the engine carries a phantom position
        (engine thinks it's long, broker is flat) so that close-out PnL is
        stamped with the current market price rather than the entry price.
        Falls back to the latest bar-buffer close, then to entry price.
        """
        logger.info("EOD force-close triggered")
        try:
            pos = self._broker.get_position(self._symbol)
        except BrokerAPIError as exc:
            # Broker call failed for something other than a 'no position'
            # response. We must assume shares may still be held — never clear
            # local state on an ambiguous result.
            logger.error(f"EOD force-close: broker.get_position failed: {exc}")
            self._notifier.send_error(
                f"EOD close aborted — broker.get_position failed ({exc}). "
                "Engine state preserved; reconcile manually.",
                context="eod_force_close",
            )
            return
        if pos is None and self._engine.position is None:
            return

        exit_price = None
        if pos is not None:
            close_side = "sell" if pos.side == "long" else "buy"
            _engine_pos = self._engine.position
            _close_ref = _engine_pos.broker_ref if _engine_pos is not None else None
            order = self._broker.submit_order(
                close_side, pos.qty, self._symbol, position_ref=_close_ref,
            )
            final = self._wait_for_fill(order)
            if final.status != "filled":
                logger.error(
                    f"EOD force-close did not fill: {final.status} "
                    f"({final.filled_qty}/{pos.qty})"
                )
                self._notifier.send_error(
                    f"EOD close {final.status} ({final.filled_qty}/{pos.qty}) — "
                    f"position may remain overnight",
                    context="eod_force_close",
                )
                return
            try:
                remaining = self._broker.get_position(self._symbol)
            except BrokerAPIError as exc:
                logger.error(
                    f"EOD close filled but verification call failed: {exc}"
                )
                self._notifier.send_error(
                    f"EOD close filled but broker verification failed ({exc}) — "
                    "engine state preserved; reconcile manually.",
                    context="eod_force_close",
                )
                return
            if remaining is not None:
                logger.error(
                    f"EOD close filled but broker still reports {remaining.qty} shares"
                )
                self._notifier.send_error(
                    f"EOD close filled but broker still shows {remaining.qty} "
                    f"{self._symbol} — manual intervention required",
                    context="eod_force_close",
                )
                return
            exit_price = final.filled_avg_price if final.filled_avg_price else pos.avg_entry_price

        if self._engine.position is not None:
            epos = self._engine.position
            if exit_price is not None:
                price = exit_price
                reason = "eod_force_close"
            else:
                # Phantom engine position: broker is flat but engine thinks it
                # holds shares. Record the close at the best market price we
                # have rather than entry_price (which would fabricate zero
                # PnL and hide a real loss from the risk manager).
                price = last_close
                if price is None and self._bars_buffer is not None and not self._bars_buffer.empty:
                    price = float(self._bars_buffer.iloc[-1]["close"])
                if price is None:
                    # No market price available — closing at entry price would
                    # silently book 0 P&L and leave the risk manager blind to
                    # the real move. Preserve engine state and require a
                    # manual reconcile rather than fabricate a number.
                    logger.error(
                        "Phantom engine position: broker flat, engine has "
                        f"{epos.side} from {epos.entry_price:.2f} but no market "
                        "price available — preserving engine state, manual reconcile required"
                    )
                    self._notifier.send_error(
                        f"Phantom {epos.side} position — broker flat, engine "
                        f"holds entry {epos.entry_price:.2f}; no market price "
                        "to close against. Engine state preserved; reconcile manually.",
                        context="eod_force_close",
                    )
                    return
                reason = "eod_force_close_phantom"
                self._notifier.send_error(
                    f"Engine had {epos.side} position but broker reports flat — "
                    f"closing at last market {price:.2f} (entry {epos.entry_price:.2f})",
                    context="eod_force_close",
                )
            self._engine._close_position(self._bar_count, now, price, reason)

        self._state.save_position(None)
        self._persist_risk_state()

    def _stream_stall_watchdog(self) -> None:
        """Alert if the websocket stream stops delivering bars during market hours.

        Without this, a silent stream stall (auth expiry, connection drop that
        doesn't raise) leaves the heartbeat fresh and the dashboard showing
        "live" while zero decisions are made. Throttled via the existing
        per-context alert throttle so a sustained outage pages once, not every
        minute.
        """
        try:
            now = self._now()
            if not is_market_open(now, self._market_open, self._market_close):
                return
            bar_interval = int(self._config["live"].get("bar_interval_minutes", 15))
            stall_threshold_s = bar_interval * 60 * 2

            # Three time windows gate the alert. We fire ONLY when ALL three
            # exceed the threshold:
            #   - alive_s: how long the loop has been running (wall clock)
            #   - since_open_s: minutes since today's NYSE open
            #   - elapsed_s (when last_bar exists): time since last bar
            #
            # Without alive_s the watchdog screams on every fresh boot.
            # Without since_open_s it screams every morning because last_bar
            # is from yesterday's close (a 17-hour gap by 09:30 today).
            # Without elapsed_s the steady-state stall detection breaks.
            open_h, open_m = map(int, self._market_open.split(":"))
            open_minutes = open_h * 60 + open_m
            cur_minutes = now.hour * 60 + now.minute
            since_open_s = (cur_minutes - open_minutes) * 60
            if self._loop_started_ts is not None:
                alive_s = (now - self._loop_started_ts).total_seconds()
            else:
                alive_s = since_open_s  # legacy: no start stamp

            last = self._last_bar_received_ts
            elapsed_s = (now - last).total_seconds() if last is not None else float("inf")

            if (
                alive_s > stall_threshold_s
                and since_open_s > stall_threshold_s
                and elapsed_s > stall_threshold_s
                and not self._stream_stall_alerted
            ):
                self._stream_stall_alerted = True
                if last is None:
                    detail = f"no bars received since boot ({int(alive_s / 60)} min)"
                else:
                    detail = f"last bar {int(elapsed_s / 60)} min ago"
                msg = (
                    f"Stream stall: {detail}. Bot is effectively offline; "
                    f"investigate websocket."
                )
                logger.error(msg)
                self._notifier.send_error(msg, context="stream_stall")
        except Exception:
            logger.exception("stream_stall_watchdog failed")

    def _persist_risk_state(self) -> None:
        """Save risk manager state after each bar for crash recovery.

        Persists realized + unrealized + peak so that on restart the
        peak-relative kill-switch reference and any in-flight unrealized
        drawdown are restored. Without unrealized + peak, a crash mid-trade
        could let the bot wake up below its own kill-switch threshold.
        """
        rm = self._engine._risk_manager
        self._state.save_risk_state(
            rm._cumulative_pnl,
            rm._daily_pnl,
            unrealized_pnl=rm._unrealized_pnl,
            peak_cumulative_pnl=rm._peak_cumulative_pnl,
        )
        self._state.save_last_trade_time(self._engine._last_trade_time)
        self._state.save_last_trade_bar(self._engine._last_trade_bar)
        self._state.save_circuit_breaker(rm._stop_loss_times, rm._circuit_breaker_until)
        self._state.save_bar_count(self._bar_count)

    def _record_phantom_exit(
        self,
        *,
        side: str,
        qty: float,
        entry_price: float,
        exit_price: float,
        equity: float,
        reason: str,
    ) -> None:
        """Book the PnL of an orphan/partial-fill round-trip through risk state.

        These flattens never committed a position in the engine, so the normal
        close path (``engine.commit`` → ``risk_manager.record_exit``) never
        runs. Without this helper, repeated partial-fill or orphan churn bleeds
        real capital that the daily-loss and kill-switch guardrails can't see.
        We mirror the engine's account-weighted PnL formula: raw return
        scaled by notional-as-fraction-of-equity. The exit reason is kept
        distinct from ``stop_loss`` so the circuit breaker does not fire on
        broker-side anomalies we did not strategically take.
        """
        if qty <= 0 or entry_price <= 0 or equity <= 0:
            logger.warning(
                f"phantom exit skipped: qty={qty} entry={entry_price} equity={equity}"
            )
            return
        if side == "long":
            raw_pnl = (exit_price - entry_price) / entry_price
        else:
            raw_pnl = (entry_price - exit_price) / entry_price
        notional = qty * entry_price
        size_frac = notional / equity
        account_pnl = raw_pnl * size_frac
        now = self._now()
        rm = self._engine._risk_manager
        rm.record_exit(account_pnl, reason, now)
        self._engine.trade_log.append({
            "side": side,
            "entry_bar": self._bar_count,
            "exit_bar": self._bar_count,
            "entry_price": entry_price,
            "exit_price": exit_price,
            "entry_time": now,
            "exit_time": now,
            "pnl": raw_pnl,
            "size": size_frac,
            "exit_reason": reason,
        })
        self._persist_risk_state()
        logger.warning(
            f"Phantom exit booked ({reason}): {side} {qty} @ entry={entry_price:.2f} "
            f"exit={exit_price:.2f} raw_pnl={raw_pnl:+.4f} "
            f"account_pnl={account_pnl:+.4f}"
        )
        if account_pnl < 0:
            try:
                self._notifier.send_error(
                    f"Phantom exit realised {account_pnl:+.4f} "
                    f"({reason}, qty={qty}, entry={entry_price:.2f}, exit={exit_price:.2f}). "
                    "Counted toward daily-loss / kill-switch guardrails.",
                    context=reason,
                )
            except Exception:
                logger.exception("Notifier failed on phantom exit")

    def _daily_reset(self) -> None:
        """Reset daily state at market open (bar count kept monotonic for time-stop).

        A pause set by yesterday's daily-loss trip belongs to yesterday; clear it
        now so the bot resumes trading on a fresh day. The kill switch and the
        fetch-circuit pause are NOT daily — they persist until an operator acts.
        A manual pause is also left alone (the operator explicitly asked for it).

        MT5/FTMO exception: when provider=mt5 and _ftmo_compliance is configured,
        do NOT clear _paused at NYSE 09:30 ET. The FTMO daily-loss baseline resets
        on its own schedule (00:00 Europe/Prague — midnight CE(S)T), not at the
        NYSE open. Clearing the pause here would allow entries while the account is
        still below the FTMO floor for the current FTMO day. The FTMO baseline
        reset job (_ftmo_daily_baseline_reset) is responsible for un-pausing once
        the new day's baseline is captured and compliance re-confirmed.
        """
        logger.info("Daily reset")
        self._engine._risk_manager.reset_daily()
        # Reset the re-entry guard on a new session so yesterday's entry
        # count doesn't block today's first entry.
        self._entries_today = 0
        self._entries_today_date = self._now().date()
        self._last_entry_signal_score = None
        # On the MT5/FTMO path, defer pause-clearing to the FTMO baseline reset
        # job so entries cannot fire before the new FTMO daily floor is set.
        provider = self._config.get("broker", {}).get("provider", "")
        if provider == "mt5" and self._ftmo_compliance is not None:
            logger.info(
                "Daily reset: MT5/FTMO provider detected — deferring pause-clear "
                "to FTMO baseline reset job at 00:00 Prague"
            )
            return
        if (
            self._paused
            and not self._killed
            and not self._fetch_circuit_tripped
            and not self._manual_pause
        ):
            logger.info("Clearing daily-loss pause at daily reset")
            self._paused = False
            self._save_halt_flags()

    def _ftmo_daily_baseline_reset(self) -> None:
        """Capture broker BALANCE at 00:00 Europe/Prague as the FTMO daily baseline.

        FTMO's daily floor = day-start balance - 5% of initial; the reference is
        the BALANCE at midnight CE(S)T (equity fallback for adapters that don't
        report balance). Called by the APScheduler cron job. No-op when
        ftmo_compliance or ftmo_store are not configured (Alpaca / non-FTMO path).

        After resetting the baseline, clears _paused if the only reason for
        the pause was an FTMO daily-loss trip and the new baseline brings
        equity comfortably above both FTMO limits. Manual pause / kill
        switch / fetch-circuit / drift-pause are NOT auto-cleared.

        Runs under ``_decision_lock`` so the read-check-write sequence on
        ``_paused`` / ``_pause_reason`` cannot interleave with the bar
        handler thread (which also reads/writes those flags). Without the
        lock, a bar arriving within ~1s of the 00:00 cron job could either
        leave the bot paused all day or admit an entry the moment after the
        scheduler clears the pause.
        """
        if self._ftmo_compliance is None or self._ftmo_store is None:
            return
        try:
            acct = self._broker.get_account()
            equity = acct.equity
            # FTMO references the BALANCE (realized) at midnight, not equity.
            # Fall back to equity for adapters that don't report balance.
            day_start = acct.balance if acct.balance and acct.balance > 0 else equity
        except Exception as exc:
            logger.error(f"FTMO baseline reset: get_account failed: {exc}")
            return
        with self._decision_lock:
            self._ftmo_store.save_prev_day_close(day_start)
            self._ftmo_compliance.update_daily_baseline(day_start)
            logger.info(
                f"FTMO daily baseline reset: balance={day_start:.2f} equity={equity:.2f}"
            )

            # Auto-clear an FTMO-trip-only pause. The new baseline grants a fresh
            # 5% daily envelope; if no other halt source is active and both FTMO
            # gates pass against the new baseline, the bot can resume trading at
            # the next signal without operator intervention.
            #
            # Critical: only auto-clear when the pause's recorded REASON is
            # "ftmo_daily". Drift / 3-strike-bar-circuit / MTM-daily-loss also
            # set _paused=True (without _manual_pause) — those must NOT be
            # silently cleared overnight; operator must investigate first.
            if (
                self._paused
                and self._pause_reason == "ftmo_daily"
                and not self._killed
                and not self._manual_pause
                and not self._fetch_circuit_tripped
                and self._ftmo_compliance.check_overall_limit(equity)
                and self._ftmo_compliance.check_daily_limit(equity)
            ):
                self._paused = False
                self._pause_reason = None
                self._save_halt_flags()
                logger.info(
                    "FTMO baseline reset: auto-cleared FTMO-daily-trip pause "
                    "(equity above both FTMO floors)"
                )

    def _maybe_alert_model_age(self) -> None:
        """Send a one-shot Discord nudge if the production model is stale."""
        from src.model.age_check import model_age_warning
        try:
            model_path = self._config.get("model", {}).get("path")
            if not model_path:
                return
            threshold = int(
                self._config.get("model", {}).get("age_warning_days", 90)
            )
            msg = model_age_warning(model_path, now=self._now(), threshold_days=threshold)
            if msg is None:
                return
            self._notifier.send_error(msg, context="model_age_warning")
        except Exception:
            logger.exception("model_age_warning check failed")

    def _inactivity_check(self) -> None:
        """Alert when FTMO 30-day inactivity termination is approaching.

        Aggregates activity across all bots: takes the most recent
        open_time OR close_time from closed_trades, plus checks for any
        currently-open positions on the account. Opening a position counts
        as activity, so a long hold is not flagged.
        """
        from src.risk.inactivity import check_inactivity
        try:
            row = self._state._db.conn.execute(
                "SELECT MAX(t) FROM ("
                "  SELECT MAX(open_time) AS t FROM closed_trades "
                "  UNION ALL "
                "  SELECT MAX(close_time) AS t FROM closed_trades"
                ")"
            ).fetchone()
            last_iso = row[0] if row else None
        except Exception:
            logger.exception("inactivity_check: closed_trades query failed")
            return
        last_dt = None
        if last_iso:
            try:
                last_dt = datetime.fromisoformat(last_iso.replace("Z", "+00:00"))
            except Exception:
                logger.warning("inactivity_check: cannot parse %r", last_iso)
        has_open = False
        # Prefer MT5's account-wide positions_get (sees BTC/forex/equity
        # in one call). Fall back to the equity-symbol get_position so
        # test/mock paths still produce a signal even without MT5.
        try:
            import MetaTrader5 as _mt5  # noqa: N813
            positions = _mt5.positions_get()
            has_open = bool(positions)
        except Exception:
            try:
                has_open = self._broker.get_position(self._symbol) is not None
            except Exception:
                logger.exception("inactivity_check: get_position failed")
                return
        alert = check_inactivity(
            last_activity=last_dt, has_open_positions=has_open, now=self._now()
        )
        if alert is None:
            return
        context = f"ftmo_inactivity_{alert.severity}"
        try:
            self._notifier.send_error(alert.message, context=context)
        except Exception:
            logger.exception("notifier failed on inactivity alert")

    def _maybe_refresh_calendar_on_startup(self) -> None:
        """Catch up the weekly refresh if it was missed while the bot was off.

        Checks calendar file mtime against the most recent Sunday 18:00 cron
        fire time. If older, runs `_refresh_calendar()` (which reloads the
        news gate and fires the runway alert as needed). Idempotent.
        """
        if self._calendar_updater is None:
            return
        news_cfg = self._config.get("news", {}) if hasattr(self._config, "get") else {}
        cal_path = (
            news_cfg.get("calendar_path") if isinstance(news_cfg, dict) else None
        )
        if not cal_path:
            return
        try:
            if not missed_scheduled_refresh(cal_path, now=self._now(), tz=self._tz):
                return
            logger.info(
                "Calendar mtime is older than most recent Sunday 18:00 cron "
                "fire -- running missed refresh on startup"
            )
            self._refresh_calendar()
        except Exception:
            logger.exception("startup calendar catch-up failed")

    def _refresh_calendar(self) -> None:
        """Weekly economic calendar refresh. Runs Sunday 18:00.

        Reads from the hand-maintained StaticFileProvider — refresh is
        idempotent (file IS the source of truth). The bot can't pull new
        dates itself, so it nags the operator via a runway alert when the
        cached calendar is approaching expiry, prompting a manual
        repopulation from official central-bank and statistics-agency
        calendars.
        """
        if self._calendar_updater is None:
            return
        try:
            from datetime import date as _date
            today = _date.today()
            horizon = today + timedelta(days=90)
            n = self._calendar_updater.update(today, horizon)
            self._news_gate.reload()
            logger.info(f"Calendar refreshed: {n} events for {today}..{horizon}")
            if n == 0:
                self._notifier.send_error(
                    "Provider returned no events; calendar not updated — "
                    "if using gov-direct workflow, refresh "
                    "config/economic_calendar.json manually from Fed/BLS/"
                    "BEA/ECB/BoJ/BoE sources (see StaticFileProvider "
                    "docstring for URLs).",
                    context="weekly_calendar_refresh",
                )
                # Still check runway here so the operator sees the same
                # 'manually refresh' hint when the file is fully expired
                # (n==0 short-circuited before, hiding the actionable hint).
                news_cfg = self._config.get("news", {}) if hasattr(self._config, "get") else {}
                cal_path = news_cfg.get("calendar_path") if isinstance(news_cfg, dict) else None
                if cal_path:
                    runway = calendar_runway_days(cal_path, today)
                    if runway < 0:
                        logger.error(
                            "Calendar appears fully expired (no future events). "
                            "Refresh from gov sources urgently."
                        )
                return
            self._clear_repeated_failure("weekly_calendar_refresh")

            # Runway alert: when calendar coverage drops below the threshold,
            # ping operator to manually refresh from gov sources.
            news_cfg = self._config.get("news", {}) if hasattr(self._config, "get") else {}
            cal_path = news_cfg.get("calendar_path") if isinstance(news_cfg, dict) else None
            threshold = (
                news_cfg.get("runway_alert_threshold_days", 30)
                if isinstance(news_cfg, dict) else 30
            )
            if cal_path:
                runway = calendar_runway_days(cal_path, today)
                if 0 < runway < threshold:
                    self._notifier.send_error(
                        f"Calendar runway down to {runway} days — refresh "
                        f"manually from gov sources (see calendar_updater.py "
                        f"StaticFileProvider docstring)",
                        context="weekly_calendar_runway",
                    )
        except Exception as e:
            logger.exception(f"Calendar refresh failed: {e}")
            self._track_repeated_failure("weekly_calendar_refresh", str(e))

    def _drift_check(self) -> None:
        """Auto-pause when live signal distribution drifts > Nσ from baseline.

        The existing ``TradeMetrics.backtest_divergence`` call already surfaces
        drift to the dashboard; this promotes it to an active protection.
        Require three consecutive breaches (throttled to one check per call)
        so a single day of unusual prints doesn't halt trading. The noise
        floor (``drift_min_samples``) prevents false positives when the live
        signal log is still small.

        Recovery resets the strike counter but does not auto-resume — the
        operator still has to clear the pause after confirming the feature
        pipeline / regime shift. That matches how the fetch-circuit pause
        works and keeps auto-pause as a one-way protection.
        """
        if self._metrics is None:
            return
        try:
            div = self._metrics.backtest_divergence(n_days=7)
        except Exception:
            logger.exception("backtest_divergence failed inside drift_check")
            return

        # Record the scalar values for the dashboard even when we decide
        # not to act — otherwise the panel always shows 0.0 except in the
        # brief window where strikes happen.
        self._last_drift_z = abs(float(div.get("mean_z", 0.0)))
        self._last_drift_live_n = int(div.get("live_n", 0))

        if div["live_n"] < self._drift_min_samples or div["backtest_std"] <= 0:
            # Either we haven't accumulated enough live signals yet or no
            # baseline was computed — silent no-op rather than a noisy alert.
            self._drift_consecutive_strikes = 0
            return

        z = abs(div["mean_z"])
        if z < self._drift_z_threshold:
            self._drift_consecutive_strikes = 0
            return

        self._drift_consecutive_strikes += 1
        logger.warning(
            f"Signal drift strike {self._drift_consecutive_strikes}/"
            f"{self._drift_strikes_required}: |mean_z|={z:.2f} vs threshold "
            f"{self._drift_z_threshold:.2f} over {div['live_n']} samples"
        )
        if self._drift_consecutive_strikes < self._drift_strikes_required:
            return
        if self._paused:
            # Already halted for another reason — no point double-pausing.
            return

        # Regime gate: don't auto-pause during a crisis regime. Drift z-scores
        # legitimately spike during regime shifts (FOMC + bond rout, COVID-style
        # vol spike) — the live signal mean can move 3+ SE within hours simply
        # because the model is reading the new regime. Pausing exactly when the
        # bot most needs to act would convert real-world volatility into missed
        # exits AND missed entries. Crisis-regime drift is logged + alerted but
        # not enforced; operator can still pause manually via the dashboard.
        current_regime = self._compute_regime()
        if current_regime == "crisis":
            logger.warning(
                f"Drift {self._drift_consecutive_strikes} strikes hit but current "
                f"regime is 'crisis' — skipping auto-pause (regime-driven drift "
                f"is expected). Operator should review and manually pause if "
                f"feature-pipeline regression suspected."
            )
            try:
                self._notifier.send_error(
                    f"Signal drift |mean_z|={z:.2f} reached strikes threshold "
                    f"during 'crisis' regime — auto-pause SKIPPED. "
                    f"live_mean={div['live_mean']:+.3f} vs baseline_mean="
                    f"{div['backtest_mean']:+.3f}, n={div['live_n']}.",
                    context="drift_crisis_skip",
                )
            except Exception:
                logger.exception("notifier failed on drift crisis-skip")
            # Don't reset strike counter — if we exit crisis and drift persists,
            # auto-pause should fire on the next non-crisis check.
            return

        self._paused = True
        self._pause_reason = "drift"
        self._save_halt_flags()
        msg = (
            f"Signal drift auto-pause: |mean_z|={z:.2f} > "
            f"{self._drift_z_threshold:.2f} for "
            f"{self._drift_strikes_required} consecutive checks "
            f"(live_mean={div['live_mean']:+.3f}, baseline_mean="
            f"{div['backtest_mean']:+.3f}, n={div['live_n']}, regime="
            f"{current_regime or 'unknown'}). "
            "Loop paused — verify feature pipeline and regime before resuming."
        )
        logger.error(msg)
        try:
            self._notifier.send_error(msg, context="drift_auto_pause")
        except Exception:
            logger.exception("notifier failed on drift auto-pause")

    def _calendar_watchdog(self) -> None:
        """Daily check for calendar staleness with auto-refresh attempt.

        Runs before market open each trading day. Catches the case where the
        weekly Sunday refresh silently failed for multiple weeks — the news
        gate would keep loading a stale file and trade through events the
        operator assumed were covered. If an updater is configured we try to
        fix it in place; otherwise we alert and leave it to the operator.

        Intentionally separate from ``_refresh_calendar``: the weekly job only
        runs Sunday 18:00, so a Sunday outage followed by a Monday run would
        leave a whole week uncovered. This closes that window.
        """
        try:
            if not self._news_gate.is_stale():
                self._clear_repeated_failure("calendar_watchdog")
                return
            logger.warning(
                "Calendar is stale (no events within "
                f"{self._news_gate.STALE_HORIZON_DAYS}d) — attempting refresh"
            )
            if self._calendar_updater is not None:
                self._refresh_calendar()
                # Re-check after refresh; if still stale the provider failed
                # silently (returned 0 events) and we need to surface it.
                if self._news_gate.is_stale():
                    self._track_repeated_failure(
                        "calendar_watchdog",
                        "calendar still stale after auto-refresh attempt",
                    )
                    return
                self._clear_repeated_failure("calendar_watchdog")
                return
            # No updater configured — can't auto-fix. Alert once (throttled via
            # _track_repeated_failure).
            self._track_repeated_failure(
                "calendar_watchdog",
                "calendar stale and no updater configured — refresh manually",
            )
        except Exception as e:
            logger.exception("Calendar watchdog failed")
            self._track_repeated_failure("calendar_watchdog", f"{type(e).__name__}: {e}")

    def _send_weekly_summary(self) -> None:
        """Send 7-day P&L summary via Discord. Fires Friday 16:15 ET."""
        account = self._broker.get_account()
        now = self._now()
        cutoff = now - timedelta(days=7)
        trades_window = [
            t for t in self._engine.trade_log
            if t.get("exit_time") and t["exit_time"] >= cutoff
        ]
        # trade_log["pnl"] is the raw price return (engine.py:405); "size" is the
        # account fraction closed. P&L must be account-weighted, otherwise
        # a 1% raw move on a 10% position reads as "1% P&L" instead of 10 bps.
        account_pnls = [t.get("pnl", 0) * t.get("size", 0) for t in trades_window]
        total_pnl = sum(account_pnls)
        wins = [p for p in account_pnls if p > 0]
        win_rate = len(wins) / len(trades_window) if trades_window else 0

        payload = {
            "total_pnl": total_pnl,
            "num_trades": len(trades_window),
            "win_rate": win_rate,
            "equity": account.equity,
        }
        if self._metrics is not None:
            slip = self._metrics.weekly_summary()
            payload["mean_entry_slippage_bps"] = slip["mean_entry_slippage_bps"]
            payload["max_entry_slippage_bps"] = slip["max_entry_slippage_bps"]
            payload["mean_exit_slippage_bps"] = slip["mean_exit_slippage_bps"]

        self._notifier.send_weekly_summary(payload)

    def _daily_snapshot(self) -> None:
        """Persist account state + closed trades to daily_snapshots / closed_trades.

        Without this, MT5's terminal history is the only ledger and we can
        never reconstruct an equity curve or compare live to backtest. Failure
        is logged but does not raise — the snapshot is best-effort and never
        gates trading.

        Also fires the FTMO 8-10% stagnation alert: if today's snapshot
        crosses into the danger band (DD >= 8%), Discord gets one warning
        per day so the operator can decide whether to keep grinding or
        intervene before the 30-day termination timer runs out.
        """
        try:
            from scripts.daily_snapshot import run as run_snapshot
            from src.broker.dashboard_data import ftmo_drawdown_state
            import MetaTrader5 as mt5
        except ImportError as e:
            logger.warning("Daily snapshot skipped — import failed: %s", e)
            self._track_repeated_failure("daily_snapshot", f"ImportError: {e}")
            return
        try:
            # LiveTradingLoop holds the DB via self._state (StateManager);
            # there is no top-level self._db. The ``self._db`` typo silently
            # broke the equity-bot snapshot every day at 17:00 ET — only
            # caught because BTC and forex bots also write snapshots
            # (redundancy added for exactly this kind of failure).
            db = self._state._db
            result = run_snapshot(db, mt5)
            if result.get("snapshot_written"):
                logger.info(
                    "Daily snapshot persisted: %d new closed trades",
                    result.get("trades_inserted", 0),
                )
            else:
                logger.warning("Daily snapshot run returned no state: %s", result)
                self._track_repeated_failure(
                    "daily_snapshot",
                    f"run_snapshot returned no state: {result}",
                )
                return

            mt5_cfg = self._config.get("broker", {}).get("mt5", {})
            if "challenge_initial_balance" not in mt5_cfg:
                logger.error(
                    "settings.yaml missing broker.mt5.challenge_initial_balance — "
                    "skipping FTMO stagnation check (would compute against wrong floor)"
                )
                self._clear_repeated_failure("daily_snapshot")
                return
            initial_balance = float(mt5_cfg["challenge_initial_balance"])
            dd_state = ftmo_drawdown_state(db, initial_balance=initial_balance)
            self._maybe_alert_ftmo_stagnation(dd_state)
            self._clear_repeated_failure("daily_snapshot")
        except Exception as e:
            logger.exception("Daily snapshot failed")
            self._track_repeated_failure(
                "daily_snapshot", f"{type(e).__name__}: {e}"
            )

    def _daily_db_backup(self) -> None:
        """Copy trading.db to data/backups/trading_YYYY-MM-DD.db. Best-effort.

        Uses sqlite3's online-backup API so concurrent writers (this bot,
        BTC/forex bots) are handled correctly without stopping anything.
        Failure is logged but never raises — losing today's backup is bad,
        but disrupting trading to fix it is worse.
        """
        try:
            from pathlib import Path as _Path
            from scripts.backup_state_db import run as run_backup
        except ImportError as exc:
            logger.warning("DB backup skipped — import failed: %s", exc)
            self._track_repeated_failure(
                "daily_db_backup", f"ImportError: {exc}"
            )
            return
        try:
            db_path = _Path(self._config["data"]["db_path"])
            backup_dir = db_path.parent / "backups"
            result = run_backup(db_path, backup_dir)
            if result.get("backed_up"):
                logger.info(
                    "State DB backed up to %s (%d bytes); pruned %d old backups",
                    result["dest"], result["size_bytes"], len(result.get("pruned", [])),
                )
            self._clear_repeated_failure("daily_db_backup")
        except Exception as e:
            logger.exception("Daily DB backup failed")
            self._track_repeated_failure(
                "daily_db_backup", f"{type(e).__name__}: {e}"
            )

    def _daily_divergence(self) -> None:
        """Run the live-vs-backtest divergence alerter once per day.

        Reads closed_trades / daily_snapshots (no MT5 connection needed),
        writes a dated JSON snapshot, and posts a Discord alert on any breach.
        Best-effort: a failure is logged and tracked for the maintenance alert
        but never gates trading. Shares ``run_from_config`` with the operator
        CLI so both honour the settings ``enabled`` switch.
        """
        try:
            from scripts.divergence_alert import run_from_config
        except ImportError as exc:
            logger.warning("Divergence alert skipped — import failed: %s", exc)
            self._track_repeated_failure(
                "daily_divergence", f"ImportError: {exc}"
            )
            return
        try:
            run_from_config()
            self._clear_repeated_failure("daily_divergence")
        except Exception as e:
            logger.exception("Daily divergence alert failed")
            self._track_repeated_failure(
                "daily_divergence", f"{type(e).__name__}: {e}"
            )

    def _maybe_alert_ftmo_stagnation(self, dd_state: dict) -> None:
        """Send a Discord alert if drawdown is in the 8-10% danger band.

        Fires once per snapshot run. Escalates as ``days_in_danger`` grows.
        Below 8% drawdown is silent (status='green' or 'yellow').
        """
        status = dd_state.get("status")
        if status not in ("orange", "red"):
            return
        dd_pct = dd_state.get("drawdown_pct") or 0.0
        days = dd_state.get("days_in_danger") or 0
        days_left = max(0, 30 - days)
        if status == "red":
            msg = (
                f"FTMO STAGNATION RISK: equity {dd_pct*100:.2f}% below initial, "
                f"day {days} of 30-day window. Account will be terminated in "
                f"{days_left} days if equity stays at-or-below -8%. "
                "Manual review required."
            )
        else:
            msg = (
                f"FTMO drawdown crossed -8% threshold: {dd_pct*100:.2f}% below "
                f"initial, day {days} of 30-day window ({days_left}d remaining). "
                "Bot continuing normal trading; recovery requires equity above "
                "-8% before day 30."
            )
        try:
            self._notifier.send_error(msg, context="ftmo_stagnation")
        except Exception:
            logger.exception("FTMO stagnation alert failed to send")

    def _on_order_event(self, ev: OrderEvent) -> None:
        """React to async order updates from broker — alert on rejections/cancels."""
        if ev.event_type in ("rejected", "canceled", "expired"):
            self._notifier.send_error(
                f"Order {ev.event_type}: {ev.side} {ev.qty} {ev.symbol} ({ev.status})",
                context=f"order_{ev.event_type}",
            )
        elif ev.event_type == "partial_fill":
            logger.warning(
                f"Partial fill on {ev.order_id}: {ev.filled_qty}/{ev.qty} @ {ev.filled_avg_price}"
            )
        elif ev.event_type == "close":
            self._handle_broker_close(ev)

    def _handle_broker_close(self, ev: OrderEvent) -> None:
        """Book a broker-initiated close (TP fill, SL fill, manual close).

        MT5 fills broker-attached TP/SL orders autonomously: the position
        simply vanishes from positions_get without the bot's bar handler ever
        deciding to close. Without this path the engine keeps a stale
        position, daily/cumulative P&L diverge from reality, and the auto
        reconcile job alerts every 30 minutes until manual intervention.

        Idempotent against the bar-driven close path: if the engine has
        already cleared its position (because its own ``_close_position``
        ran before the order stream caught up), this is a no-op.
        """
        with self._decision_lock:
            pos = self._engine.position
            if pos is None:
                return
            exit_price = ev.filled_avg_price
            if exit_price is None or exit_price <= 0:
                # No usable price — surface as an error so we don't silently
                # book a fabricated zero-P&L close.
                self._notifier.send_error(
                    f"Broker closed position but no fill price reported "
                    f"(order_id={ev.order_id}). Engine state preserved; "
                    "reconcile manually.",
                    context="broker_close",
                )
                return
            reason = self._classify_broker_close(pos, exit_price)
            try:
                self._engine._close_position(
                    self._bar_count, self._now(), float(exit_price), reason,
                )
            except Exception:
                logger.exception("engine._close_position raised on broker_close")
                self._notifier.send_error(
                    f"Broker close booking failed for {self._symbol} @ "
                    f"{exit_price}; engine state may be inconsistent. "
                    "Reconcile manually.",
                    context="broker_close",
                )
                return
            self._state.save_position(None)
            try:
                self._persist_risk_state()
            except Exception:
                logger.exception("persist_risk_state failed after broker_close")
            # Stops are no longer attached on the broker side after a close.
            # Pinning _last_pushed_sl to the old level would cause the next
            # entry's first SL push to be skipped by the delta-bps filter.
            self._last_pushed_sl = None
            self._notify_broker_close(reason, pos, float(exit_price))
            # Mirror the bar-driven close paths (_execute_action /
            # _handle_close_partial_fill): log the exit to execution_events so
            # slippage, divergence, and regime KPIs see broker-fired TP/SL fills
            # too. Without this, stopped-out trades vanished from the ledger --
            # the same notification asymmetry _notify_broker_close fixed, but for
            # metrics. Expected price is the resting TP/SL level we matched so
            # slippage_bps captures any gap-through; fall back to the fill price
            # for an unclassified broker_close.
            if self._metrics is not None:
                exit_px = float(exit_price)
                close_side = "sell" if pos.side == "long" else "buy"
                pnl_pct = (
                    (exit_px - pos.entry_price) / pos.entry_price
                    if pos.side == "long"
                    else (pos.entry_price - exit_px) / pos.entry_price
                )
                ss = pos.stop_state
                if reason == "broker_take_profit" and ss is not None and ss.take_profit_price > 0:
                    expected_px = ss.take_profit_price
                elif reason == "broker_stop_loss" and ss is not None and ss.stop_loss_price > 0:
                    expected_px = ss.stop_loss_price
                else:
                    expected_px = exit_px
                self._metrics.record_exit(
                    timestamp=self._now(),
                    symbol=self._symbol,
                    side=close_side,
                    expected_price=expected_px,
                    fill_price=exit_px,
                    qty=pos.qty,
                    exit_reason=reason,
                    pnl_pct=pnl_pct,
                    vix_close=self._last_vix_close,
                )

    def _classify_broker_close(self, pos, exit_price: float) -> str:
        """Map an exit price to a reason string by comparing to the position's
        attached TP/SL. Tolerance handles intra-bar slippage between the
        broker's TP/SL push and the actual fill (10 bps is typical for index
        CFDs and forex majors).
        """
        ss = pos.stop_state
        if ss is None:
            return "broker_close"
        tol_bps = 10.0
        def _within(target: float, actual: float) -> bool:
            if target <= 0:
                return False
            return abs(actual - target) / target * 10_000.0 <= tol_bps
        if _within(ss.take_profit_price, exit_price):
            return "broker_take_profit"
        if _within(ss.stop_loss_price, exit_price):
            return "broker_stop_loss"
        return "broker_close"

    def _notify_broker_close(self, reason: str, pos, exit_price: float) -> None:
        """Send a trade-record Discord notification for a broker-initiated
        close, matching the format the engine's own close path uses. Without
        this, broker-side TP/SL fills land silently while engine closes get
        properly logged -- exactly the asymmetry that hid today's TP fill."""
        pnl_pct = (
            (exit_price - pos.entry_price) / pos.entry_price
            if pos.side == "long"
            else (pos.entry_price - exit_price) / pos.entry_price
        )
        try:
            self._notifier.send_trade({
                "side": pos.side,
                "entry_price": pos.entry_price,
                "exit_price": exit_price,
                "size": pos.qty,
                "exit_reason": reason,
                "pnl": pnl_pct,
            })
        except Exception:
            logger.exception("notifier.send_trade failed on broker_close")

    def _check_calendar_coverage(self) -> None:
        """Surface NYSE calendar expiry before silent misclassification.

        Past LAST_COVERED_DATE the helpers raise; this proactive check turns
        an "approaching horizon" into a Discord alert so the operator extends
        the table before holidays start being treated as trading days.
        """
        from src.broker.market_calendar import coverage_status

        status = coverage_status(self._now().date())
        if status.expired:
            msg = (
                f"NYSE calendar EXPIRED — last covered {status.last_covered.isoformat()}. "
                "Trading will fail-closed on calendar lookups. Extend "
                "src/broker/market_calendar.py immediately."
            )
            logger.error(msg)
            try:
                self._notifier.send_error(msg, context="calendar_expired")
            except Exception:
                logger.exception("notifier failed on calendar expiry alert")
        elif status.warning:
            msg = (
                f"NYSE calendar approaching expiry — {status.days_remaining} days "
                f"until {status.last_covered.isoformat()}. Extend the table soon."
            )
            logger.warning(msg)
            try:
                self._notifier.send_error(msg, context="calendar_expiring_soon")
            except Exception:
                logger.exception("notifier failed on calendar warning alert")

    def _persist_last_intent(self, signal_score: float, regime: str) -> None:
        """Build and persist a last_intent JSON snapshot for the dashboard.

        Reflects the bot's current direction, the metric it's watching, and
        the threshold it's being compared against. ``intent_mod.write_intent``
        owns the safety net for state-write failures (logs + swallows), so
        an intent persistence failure can never abort the bar handler. This
        helper deliberately does NOT add an outer try/except so programmer
        errors in intent construction surface loudly in tests.
        """
        from src.broker import intent as intent_mod

        if self._paused or self._killed:
            intent = intent_mod.build_intent(
                direction="halted",
                reason="Bot is halted (kill switch or operator pause)",
            )
        elif self._engine.position is not None:
            side = "held_long" if self._engine.position.side == "long" else "held_short"
            intent = intent_mod.build_intent(
                direction=side,
                reason=(
                    f"Holding {self._engine.position.side} from "
                    f"${self._engine.position.entry_price:.2f}; "
                    f"signal {signal_score:+.3f}"
                ),
                key_metric={"name": "signal_score", "value": float(signal_score), "fmt": "score"},
                threshold={"name": "exit_signal", "value": 0.0, "fmt": "score"},
                next_check_utc="on-bar",
            )
        else:
            threshold = float(self._config.get("model", {}).get("signal_threshold", 0.30))
            # Engine owns the regime block-list; reading it here avoids
            # duplicating the config in two places. Fall back to no blocking
            # if the engine doesn't expose it (defensive — current engine
            # always sets _regime_blocks).
            blocked_regimes = getattr(self._engine, "_regime_blocks", ()) or ()
            blocked_regime = bool(regime) and regime in blocked_regimes
            if abs(signal_score) >= threshold and not blocked_regime:
                direction = "long" if signal_score > 0 else "short"
                reason = f"Signal {signal_score:+.3f} crossed threshold {threshold:+.3f}"
            elif blocked_regime:
                direction = "flat"
                reason = f"Regime '{regime}' is blocked; signal {signal_score:+.3f}"
            else:
                direction = "flat"
                reason = f"Signal {signal_score:+.3f} below threshold {threshold:+.3f}"
            intent = intent_mod.build_intent(
                direction=direction,
                reason=reason,
                key_metric={"name": "signal_score", "value": float(signal_score), "fmt": "score"},
                threshold={"name": "signal_threshold", "value": threshold, "fmt": "score"},
                next_check_utc="on-bar",
            )
        intent_mod.write_intent(self._state, "last_intent", intent)

    def _persist_last_intent_degraded(self, reason: str) -> None:
        """Persist a 'degraded' intent (direction='flat' with a descriptive reason)
        when an early-return path prevents a normal signal evaluation.

        Mirrors the BTC/forex bots' ``degraded_reason`` kwarg pattern. Without
        this, the dashboard would keep showing the previous (non-halted) intent
        until the 2h staleness tag kicks in -- masking the fact that the bot is
        no longer evaluating signals.
        """
        from src.broker import intent as intent_mod

        intent = intent_mod.build_intent(
            direction="flat",
            reason=reason,
            next_check_utc="on-bar",
        )
        intent_mod.write_intent(self._state, "last_intent", intent)

    def _heartbeat(self) -> None:
        """Write a heartbeat timestamp to state for dashboard liveness check.

        Builds a single dict of all heartbeat keys and writes them in one
        transaction via set_state_many. ~20 separate set_state calls each
        commit their own transaction, serializing against the websocket
        bar handler's save_position write under SQLite's write lock — that
        adds tens of milliseconds of jitter per heartbeat tick. Batching
        cuts the write-lock contention window proportionally.
        """
        try:
            # NOTE: don't write unscoped "paused" here — the durable halt
            # state lives in the provider-scoped halt flags (e.g.
            # "mt5:halt_paused") written by _save_halt_flags. Writing both
            # creates two sources of truth that drift across crash/restart
            # cycles. Dashboard now reads the scoped halt_paused directly.
            updates: dict[str, str] = {
                "heartbeat_iso": self._now().isoformat(),
                "model_path": self._model_path or "",
                "stream_mode": "1" if self._bar_stream is not None else "0",
                "fetch_circuit_tripped": "1" if self._fetch_circuit_tripped else "0",
                "signal_fallback_active": "1" if self._signal_fallback_active else "0",
                "atr_fallback_active": "1" if self._atr_fallback_active else "0",
                "drift_strikes": str(self._drift_consecutive_strikes),
                "drift_last_z": f"{self._last_drift_z:.3f}",
                "drift_last_live_n": str(self._last_drift_live_n),
                "regime": self._current_regime or "",
            }
            if self._last_valid_daily_atr_date is not None:
                age = trading_days_between(
                    self._last_valid_daily_atr_date, self._now().date()
                )
                updates["atr_staleness_age_days"] = str(age)
            else:
                updates["atr_staleness_age_days"] = ""
            if self._metrics is not None:
                updates["metrics_write_failures"] = str(self._metrics.write_failures)
                updates["metrics_last_write_error"] = self._metrics.last_write_error or ""
            if self._last_vix_close is not None:
                updates["vix_close"] = f"{self._last_vix_close:.2f}"
            if self._adaptive_threshold is not None:
                at = self._adaptive_threshold
                updates["adaptive_threshold_mult"] = f"{at.current_multiplier:.3f}"
                updates["adaptive_threshold_value"] = f"{at.threshold:.4f}"
                if at.last_sharpe == at.last_sharpe:  # not NaN
                    updates["adaptive_threshold_sharpe"] = f"{at.last_sharpe:.3f}"
                else:
                    updates["adaptive_threshold_sharpe"] = ""
            else:
                updates["adaptive_threshold_mult"] = ""
                updates["adaptive_threshold_value"] = ""
                updates["adaptive_threshold_sharpe"] = ""
            # Wrap the broker call separately so an Alpaca blip doesn't drop
            # the heartbeat itself — equity is nice-to-have for the dashboard,
            # not load-bearing for liveness.
            try:
                acct = self._broker.get_account()
                updates["account_equity"] = f"{acct.equity:.2f}"
                updates["account_cash"] = f"{acct.cash:.2f}"
                updates["account_buying_power"] = f"{acct.buying_power:.2f}"
                updates["account_equity_iso"] = self._now().isoformat()
            except Exception as e:
                logger.warning(f"heartbeat: get_account failed: {e}")

            self._state.set_state_many(updates)
            self._save_halt_flags()
            self._clear_repeated_failure("heartbeat")
        except Exception as e:
            logger.exception("heartbeat write failed")
            self._track_repeated_failure("heartbeat", f"{type(e).__name__}: {e}")

    def _save_halt_flags(self) -> None:
        """Persist the durable halt flags so a restart rehydrates them."""
        try:
            self._state.save_halt_flags(
                paused=self._paused,
                killed=self._killed,
                fetch_circuit_tripped=self._fetch_circuit_tripped,
                manual_pause=self._manual_pause,
            )
        except Exception:
            logger.exception("save_halt_flags failed")

    def _poll_control(self) -> None:
        """Claim and dispatch any pending control commands targeted at the equity bot."""
        if self._control_bus is None:
            return
        try:
            pending = self._control_bus.claim_pending(target="equity")
        except Exception:
            logger.exception("control_bus.claim_pending failed")
            return
        for cmd in pending:
            self._handle_command(cmd)

    def _handle_command(self, cmd: Command) -> None:
        handlers = {
            "kill_switch": self._cmd_kill_switch,
            "pause": self._cmd_pause,
            "resume": self._cmd_resume,
            "close_position": self._cmd_close_position,
            "refresh_calendar": self._cmd_refresh_calendar,
            "reload_model": self._cmd_reload_model,
            "reconcile": self._cmd_reconcile,
            "shutdown": self._cmd_shutdown,
        }
        handler = handlers.get(cmd.command)
        if handler is None:
            self._control_bus.mark_failed(cmd.id, f"unknown command: {cmd.command}")
            return
        try:
            result = handler(cmd)
            self._control_bus.mark_completed(cmd.id, result)
            logger.info(f"Control command {cmd.command} (#{cmd.id}): {result}")
        except Exception as e:
            logger.exception(f"Control command {cmd.command} failed")
            self._control_bus.mark_failed(cmd.id, str(e))

    def _cmd_pause(self, cmd: Command) -> str:
        # Acquire decision lock so this can't slip in mid-decision and let
        # an order submit go out after _paused was nominally set.
        with self._decision_lock:
            self._paused = True
            self._manual_pause = True
            self._save_halt_flags()
        return "paused"

    def _cmd_resume(self, cmd: Command) -> str:
        if self._killed:
            raise RuntimeError("kill switch is active — restart the loop to resume trading")
        force = bool((cmd.args or {}).get("force"))
        # Run the FTMO probe + flag-clear under the decision lock (matches
        # _cmd_pause). Without this, a concurrent bar handler can be
        # holding the lock booking a fresh loss while we read stale equity,
        # pass both gates, clear _paused, and resume — the loss completes
        # under the lock and the bot is now trading on equity that's
        # actually below the FTMO daily floor.
        with self._decision_lock:
            # If the data-outage circuit was tripped, probe the fetcher
            # before clearing it. Operators in a hurry used to clear the
            # flag implicitly on resume — but if upstream is still broken
            # the loop quietly resumes trading on whatever the fetcher
            # serves next tick. Force-flag exists for cases where the
            # operator has out-of-band evidence of health.
            if self._fetch_circuit_tripped and not force:
                if self._fetcher is None:
                    self._fetch_circuit_tripped = False
                else:
                    try:
                        probe = self._fetcher.fetch()
                    except Exception as exc:
                        raise RuntimeError(
                            f"resume probe failed: fetcher raised {type(exc).__name__}: {exc}. "
                            "Investigate upstream or resume with args={'force': true}."
                        ) from exc
                    if not probe:
                        raise RuntimeError(
                            "resume probe failed: fetcher returned empty. "
                            "Upstream is still degraded. Investigate or resume with "
                            "args={'force': true}."
                        )
                    self._fetch_circuit_tripped = False
            elif self._fetch_circuit_tripped and force:
                self._fetch_circuit_tripped = False
            # Re-check FTMO compliance before clearing pause. Force bypasses.
            if not force and self._ftmo_compliance is not None:
                try:
                    equity = self._broker.get_account().equity
                except Exception as exc:
                    raise RuntimeError(
                        f"resume FTMO probe failed: get_account raised "
                        f"{type(exc).__name__}: {exc}. Resume with args={{'force': true}} "
                        "to bypass."
                    ) from exc
                if not self._ftmo_compliance.check_overall_limit(equity):
                    raise RuntimeError(
                        f"resume blocked: equity {equity:.2f} below FTMO overall floor. "
                        "Resume with args={'force': true} to bypass."
                    )
                if not self._ftmo_compliance.check_daily_limit(equity):
                    raise RuntimeError(
                        f"resume blocked: equity {equity:.2f} below FTMO daily floor. "
                        "Wait for 00:00 Prague baseline reset or resume with "
                        "args={'force': true}."
                    )
            self._paused = False
            self._manual_pause = False
            self._pause_reason = None
            self._save_halt_flags()
        return "resumed"

    def _cmd_kill_switch(self, cmd: Command) -> str:
        # Run the entire kill flow under the decision lock so an in-flight
        # bar-decision can't issue an entry after halt flags are set but
        # before the close order is submitted. The decision holders
        # (_on_stream_bar / on_bar_tick) re-check _killed/_paused inside
        # the lock, making this a serialization point.
        with self._decision_lock:
            return self._do_kill_switch()

    def _do_kill_switch(self) -> str:
        self._paused = True
        self._killed = True
        self._save_halt_flags()
        try:
            pos = self._broker.get_position(self._symbol)
        except BrokerAPIError as exc:
            self._notifier.send_error(
                f"KILL SWITCH: broker.get_position failed ({exc}) — trading "
                "paused but position status unknown. MANUAL INTERVENTION REQUIRED.",
                context="kill_switch",
            )
            raise RuntimeError(
                f"kill switch engaged but broker call failed: {exc}. Trading paused; "
                "verify position manually"
            ) from exc
        if pos is None:
            self._engine.position = None
            self._state.save_position(None)
            self._notifier.send_error("KILL SWITCH activated (no position)", context="kill_switch")
            return "no position; trading paused"
        close_side = "sell" if pos.side == "long" else "buy"
        _engine_pos = self._engine.position
        _close_ref = _engine_pos.broker_ref if _engine_pos is not None else None
        order = self._broker.submit_order(
            side=close_side, qty=pos.qty, symbol=self._symbol,
            position_ref=_close_ref,
        )
        final = self._wait_for_fill(order)
        if final.status != "filled":
            self._notifier.send_error(
                f"KILL SWITCH: close {final.status} ({final.filled_qty}/{pos.qty}) — "
                f"position remains, manual intervention required",
                context="kill_switch",
            )
            return (
                f"close order {final.status}; trading paused — "
                f"MANUAL INTERVENTION REQUIRED"
            )
        try:
            remaining = self._broker.get_position(self._symbol)
        except BrokerAPIError as exc:
            self._notifier.send_error(
                f"KILL SWITCH: broker verification failed ({exc}) — engine state "
                "preserved, reconcile manually.",
                context="kill_switch",
            )
            raise RuntimeError(
                f"close filled but broker verification failed: {exc}"
            ) from exc
        if remaining is not None:
            self._notifier.send_error(
                f"KILL SWITCH: order filled but broker still shows "
                f"{remaining.qty} {self._symbol}",
                context="kill_switch",
            )
            return "order filled but broker position persists; MANUAL INTERVENTION REQUIRED"
        # Route through engine so realized P&L is booked into trade_log + risk
        # manager. Without this, daily-loss / cumulative drawdown drift from
        # reality after operator action.
        if self._engine.position is not None:
            fill_price = (
                final.filled_avg_price if final.filled_avg_price else pos.avg_entry_price
            )
            self._engine._close_position(
                self._bar_count, self._now(), fill_price, "manual_kill_switch"
            )
        else:
            self._engine.position = None
        self._state.save_position(None)
        self._persist_risk_state()
        self._notifier.send_error("KILL SWITCH activated", context="kill_switch")
        return f"flattened {pos.qty} {self._symbol}; trading paused"

    def _cmd_close_position(self, cmd: Command) -> str:
        # Run under the decision lock for the same reason as _cmd_kill_switch:
        # an in-flight bar-decision must not issue an entry order during the
        # window between get_position and the close fill.
        with self._decision_lock:
            return self._do_close_position()

    def _do_close_position(self) -> str:
        try:
            pos = self._broker.get_position(self._symbol)
        except BrokerAPIError as exc:
            raise RuntimeError(
                f"broker.get_position failed: {exc}. Retry or reconcile manually."
            ) from exc
        if pos is None:
            return "no position to close"
        close_side = "sell" if pos.side == "long" else "buy"
        _engine_pos = self._engine.position
        _close_ref = _engine_pos.broker_ref if _engine_pos is not None else None
        order = self._broker.submit_order(
            side=close_side, qty=pos.qty, symbol=self._symbol,
            position_ref=_close_ref,
        )
        final = self._wait_for_fill(order)
        if final.status != "filled":
            self._notifier.send_error(
                f"close_position: order {final.status} "
                f"({final.filled_qty}/{pos.qty})",
                context="close_position",
            )
            return f"close order {final.status}; position not cleared"
        try:
            remaining = self._broker.get_position(self._symbol)
        except BrokerAPIError as exc:
            raise RuntimeError(
                f"close order filled but broker verification failed: {exc}. "
                "Engine state preserved; reconcile manually."
            ) from exc
        if remaining is not None:
            self._notifier.send_error(
                f"close_position: order filled but broker still shows "
                f"{remaining.qty} {self._symbol}",
                context="close_position",
            )
            return "order filled but broker position persists"
        # Route through engine so realized P&L is booked into trade_log + risk
        # manager. Direct `self._engine.position = None` would drop the loss
        # from daily/cumulative accounting silently.
        if self._engine.position is not None:
            fill_price = (
                final.filled_avg_price if final.filled_avg_price else pos.avg_entry_price
            )
            self._engine._close_position(
                self._bar_count, self._now(), fill_price, "manual_close"
            )
        else:
            self._engine.position = None
        self._state.save_position(None)
        self._persist_risk_state()
        return f"closed {pos.qty} {self._symbol}"

    def _cmd_refresh_calendar(self, cmd: Command) -> str:
        if self._calendar_updater is None:
            raise RuntimeError("calendar updater not configured")
        days = int(cmd.args.get("days", 90))
        today = date.today()
        horizon = today + timedelta(days=days)
        n = self._calendar_updater.update(today, horizon)
        self._news_gate.reload()
        if n == 0:
            raise RuntimeError("provider returned no events; calendar untouched")
        return f"refreshed {n} events ({days}d horizon)"

    def _cmd_reload_model(self, cmd: Command) -> str:
        from src.model.predict import invalidate_model_cache
        from src.model.train import load_sizing_stats
        import json as _json

        # Wait briefly for any in-flight retrain promotion to complete so we
        # don't read a half-promoted model bundle (model.lgb new but sidecars
        # still old — threshold/sizing wouldn't match the model). The retrain
        # scheduler creates this sentinel before the multi-file replace and
        # removes it after; max wait is the duration of N file renames on
        # local filesystem (sub-second).
        sentinel = Path(self._model_path or "models/production.lgb").parent / ".promotion_in_progress"
        if sentinel.exists():
            for _ in range(30):  # up to ~3s wait
                if not sentinel.exists():
                    break
                time.sleep(0.1)
            else:
                logger.warning(
                    f"Promotion sentinel {sentinel} still present after 3s — "
                    "proceeding with reload anyway (may read inconsistent bundle)"
                )

        new_path = cmd.args.get("path")
        if new_path:
            if not Path(new_path).exists():
                raise FileNotFoundError(f"model file not found: {new_path}")
            self._model_path = new_path
        invalidate_model_cache()
        self._signal_cache_score = None
        self._signal_cache_date = None

        # Refresh the sizing and threshold files produced by the retraining
        # pipeline. Without this, a retrain that tuned the threshold from 0.3
        # -> 0.35 would leave the engine on 0.3 until the next process restart.
        model_cfg = self._config.get("model", {})
        sizing_path = model_cfg.get("sizing_stats_path", "models/sizing_stats.json")
        stats = load_sizing_stats(sizing_path)
        if stats is not None:
            self._engine.update_sizing_stats(
                win_rate=stats["win_rate"],
                avg_win=stats["avg_win"],
                avg_loss=stats["avg_loss"],
            )

        threshold_path = Path(
            model_cfg.get("signal_threshold_path", "models/signal_threshold.json")
        )
        if threshold_path.exists():
            try:
                tuned = _json.loads(threshold_path.read_text())
                if isinstance(tuned, dict) and "signal_threshold" in tuned:
                    self._engine.set_signal_threshold(float(tuned["signal_threshold"]))
            except Exception as exc:
                logger.warning(f"Could not reload {threshold_path}: {exc}")

        # Reset the adaptive threshold so the new model's base is authoritative —
        # carrying widened state across a model swap would unfairly penalise
        # the replacement before its own Sharpe can be measured.
        if self._adaptive_threshold is not None:
            self._adaptive_threshold.base_threshold = self._engine._signal_threshold
            self._adaptive_threshold.reset()

        return f"model reloaded: {self._model_path or 'none'}"

    def _reconcile_status(
        self,
        *,
        qty_tolerance: int = 0,
        price_tolerance_bps: float = 25.0,
    ) -> tuple[bool, str]:
        """Compare broker vs engine across side, qty, and entry price.

        Returns (in_sync, message). ``in_sync=False`` means at least one of
        side / qty / entry price deviates beyond tolerance — caller decides
        whether to alert, halt, or auto-flatten.
        """
        try:
            broker_pos = self._broker.get_position(self._symbol)
        except BrokerAPIError as exc:
            raise RuntimeError(
                f"broker.get_position failed: {exc}; cannot reconcile"
            ) from exc
        engine_pos = self._engine.position
        if broker_pos is None and engine_pos is None:
            return True, "in sync (no position)"
        if broker_pos is not None and engine_pos is None:
            return False, (
                f"broker has {broker_pos.side} {broker_pos.qty} shares, "
                f"engine has none"
            )
        if broker_pos is None and engine_pos is not None:
            return False, (
                f"engine has {engine_pos.side} position, broker has none"
            )

        if broker_pos.side != engine_pos.side:
            return False, (
                f"side mismatch: broker={broker_pos.side} {broker_pos.qty} shares, "
                f"engine={engine_pos.side}"
            )

        issues: list[str] = []
        if engine_pos.qty > 0 and abs(broker_pos.qty - engine_pos.qty) > qty_tolerance:
            issues.append(
                f"qty mismatch: broker={broker_pos.qty}, engine={engine_pos.qty}"
            )

        if engine_pos.entry_price > 0:
            price_delta_bps = (
                abs(broker_pos.avg_entry_price - engine_pos.entry_price)
                / engine_pos.entry_price
                * 10_000.0
            )
            if price_delta_bps > price_tolerance_bps:
                issues.append(
                    f"entry price mismatch: broker={broker_pos.avg_entry_price}, "
                    f"engine={engine_pos.entry_price} (Δ={price_delta_bps:.1f}bps > "
                    f"{price_tolerance_bps}bps tolerance)"
                )

        if issues:
            return False, "; ".join(issues)
        return True, (
            f"in sync ({broker_pos.side} {broker_pos.qty} shares "
            f"@ {broker_pos.avg_entry_price})"
        )

    def _cmd_reconcile(self, cmd: Command) -> str:
        """Compare broker vs engine position across side, qty, and entry price.

        Mirrors the startup reconcile in ``src.broker.main.reconcile_startup``
        so a dashboard-triggered check catches the same partial-fill or manual-
        adjustment drift that startup would halt on. A side-only match that
        differs in qty or entry price would silently keep an inflated Kelly
        sizing assumption alive.

        Tolerances come from optional command args:
            qty_tolerance (int, default 0)
            price_tolerance_bps (float, default 25.0)
        """
        qty_tolerance = int(cmd.args.get("qty_tolerance", 0))
        price_tolerance_bps = float(cmd.args.get("price_tolerance_bps", 25.0))
        _, msg = self._reconcile_status(
            qty_tolerance=qty_tolerance,
            price_tolerance_bps=price_tolerance_bps,
        )
        return msg

    # Sustained reconcile drift counts toward an automatic pause. Audit M3:
    # equity bot previously only alerted indefinitely while BTC/forex bots
    # halt on mismatch on startup. After this many consecutive drift
    # detections the equity bot pauses so the operator can investigate.
    _RECONCILE_DRIFT_PAUSE_LIMIT: int = 4

    def _auto_reconcile(self) -> None:
        """Periodic parity check — alerts on drift; pauses after K sustained drifts.

        Runs every ~30 min. Halting on every transient mismatch would starve
        valid trading during partial-fill windows. The first few drift
        detections only alert (operator can investigate without disrupting
        trading); after _RECONCILE_DRIFT_PAUSE_LIMIT consecutive drifts the
        loop pauses fail-closed (audit M3 — BTC/forex bots already halt on
        mismatch but the equity bot used to merely alert indefinitely).
        """
        try:
            in_sync, msg = self._reconcile_status(
                qty_tolerance=0,
                price_tolerance_bps=50.0,
            )
        except Exception as exc:
            logger.exception("auto_reconcile failed")
            self._track_repeated_failure("auto_reconcile", str(exc))
            return
        if in_sync:
            self._clear_repeated_failure("auto_reconcile_drift")
            self._reconcile_drift_streak = 0
            return
        logger.warning(f"auto_reconcile drift: {msg}")
        self._track_repeated_failure("auto_reconcile_drift", msg)
        # Increment streak and pause if it's been drifting too long.
        if not hasattr(self, "_reconcile_drift_streak"):
            self._reconcile_drift_streak = 0
        self._reconcile_drift_streak += 1
        if self._reconcile_drift_streak >= self._RECONCILE_DRIFT_PAUSE_LIMIT and not self._paused:
            try:
                self._notifier.send_error(
                    f"auto_reconcile drift persisted for "
                    f"{self._reconcile_drift_streak} consecutive checks: {msg}. "
                    "Pausing fail-closed — operator must investigate and "
                    "resume manually.",
                    context="auto_reconcile_persistent_drift",
                )
            except Exception:
                logger.exception("notifier failed on persistent-drift pause")
            self._pause_reason = "auto_reconcile_drift"
            self._set_paused(True)

    def _cmd_shutdown(self, cmd: Command) -> str:
        self._stop_requested = True
        return "shutdown requested"
