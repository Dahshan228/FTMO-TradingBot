from __future__ import annotations

"""Live trading loop — APScheduler-based bar-by-bar execution during market hours."""

import logging
import math
import signal
import sys
from datetime import date, datetime, timedelta
from zoneinfo import ZoneInfo

from pathlib import Path

from src.broker.adapter import BrokerAdapter
from src.broker.calendar_updater import CalendarUpdater
from src.broker.control_bus import Command, ControlBus
from src.broker.discord import DiscordNotifier
from src.broker.live_data import MultiTickerFetcher
from src.broker.metrics import TradeMetrics
from src.broker.news_gate import NewsGate
from src.broker.order_stream import OrderEvent, OrderEventStore, OrderStream
from src.broker.state import StateManager
from src.broker.stream import BarStream, StreamBar
from src.execution.engine import ExecutionEngine, TradeAction, TradeProposal

logger = logging.getLogger(__name__)


def is_market_open(dt: datetime, market_open: str, market_close: str) -> bool:
    """Check if the given datetime falls within market hours on a weekday."""
    if dt.weekday() >= 5:
        return False

    open_h, open_m = map(int, market_open.split(":"))
    close_h, close_m = map(int, market_close.split(":"))

    open_minutes = open_h * 60 + open_m
    close_minutes = close_h * 60 + close_m
    current_minutes = dt.hour * 60 + dt.minute

    return open_minutes <= current_minutes < close_minutes


class LiveTradingLoop:
    """Drives the ExecutionEngine on a 15-minute schedule during market hours."""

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
        self._paused = False
        self._killed = False
        self._stop_requested = False

        live_cfg = config["live"]
        self._market_open = live_cfg["market_open"]
        self._market_close = live_cfg["market_close"]
        self._force_close_eod = live_cfg.get("force_close_eod", True)
        self._symbol = config["broker"]["symbol"]

        self._tz = ZoneInfo(live_cfg.get("timezone", "US/Eastern"))

        self._model_path = model_path
        self._model = None
        if multi_ticker_fetcher is not None:
            self._fetcher = multi_ticker_fetcher
        else:
            tickers = config.get("data", {}).get("tickers", [])
            lookback = live_cfg.get("feature_lookback_days", 120)
            self._fetcher = MultiTickerFetcher(tickers=tickers, lookback_days=max(lookback, 120)) if tickers else None

        self._feature_cols = config.get("model", {}).get("features", [])
        self._signal_cache_score: float | None = None
        self._signal_cache_date: date | None = None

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

        if streaming:
            scheduler = BackgroundScheduler()
        else:
            scheduler = BlockingScheduler()
            scheduler.add_job(
                self.on_bar_tick,
                CronTrigger(minute="0,15,30,45", day_of_week="mon-fri"),
                id="bar_tick",
            )

        open_h, open_m = self._market_open.split(":")
        scheduler.add_job(
            self._daily_reset,
            CronTrigger(hour=int(open_h), minute=int(open_m), day_of_week="mon-fri"),
            id="daily_reset",
        )
        scheduler.add_job(
            self._send_daily_summary,
            CronTrigger(hour=16, minute=15, day_of_week="mon-fri"),
            id="daily_summary",
        )
        if self._calendar_updater is not None:
            scheduler.add_job(
                self._refresh_calendar,
                CronTrigger(day_of_week="sun", hour=18, minute=0),
                id="weekly_calendar_refresh",
            )
        if self._control_bus is not None:
            scheduler.add_job(
                self._poll_control,
                IntervalTrigger(seconds=5),
                id="control_poll",
            )
            scheduler.add_job(
                self._heartbeat,
                IntervalTrigger(seconds=10),
                id="heartbeat",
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

        def _signal_handler(sig, frame):
            logger.info(f"Received signal {sig}, shutting down...")
            self.stop()
            scheduler.shutdown(wait=False)
            if streaming and self._bar_stream is not None:
                self._bar_stream.stop()

        signal.signal(signal.SIGINT, _signal_handler)
        signal.signal(signal.SIGTERM, _signal_handler)

        mode = "paper" if "paper" in self._config["broker"].get("base_url", "") else "live"
        self._notifier.send_startup(mode)
        logger.info(f"Live trading loop started in {mode} mode"
                    f"{' (websocket)' if streaming else ' (polling)'}")

        if self._order_stream is not None:
            import threading
            if self._order_event_store is not None:
                self._order_stream.subscribe(self._order_event_store.record)
            self._order_stream.subscribe(self._on_order_event)
            t = threading.Thread(target=self._order_stream.run, daemon=True, name="order_stream")
            t.start()
            logger.info("Order/fill stream started in background")

        try:
            if streaming:
                scheduler.start()  # non-blocking
                self._bar_stream.subscribe([self._symbol], self._on_stream_bar)
                self._bar_stream.run()  # blocks until stop()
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
        """
        try:
            raw_ts = bar.timestamp
            if raw_ts.tzinfo is None:
                now = raw_ts.replace(tzinfo=self._tz)
            else:
                now = raw_ts.astimezone(self._tz)
            if not is_market_open(now, self._market_open, self._market_close):
                return

            close_h, close_m = map(int, self._market_close.split(":"))
            minutes_to_close = (close_h * 60 + close_m) - (now.hour * 60 + now.minute)
            bar_interval = self._config["live"].get("bar_interval_minutes", 15)
            if self._force_close_eod and minutes_to_close <= bar_interval and self._engine.position is not None:
                self._force_close(now)
                return

            # Pull recent history for ATR — stream gives us only one completed bar
            bars = self._fetch_bars()
            if bars.empty or len(bars) < 20:
                logger.warning("Insufficient bar data, skipping stream tick")
                return

            signal_score = self._compute_signal(bars)
            self._last_signal_score = signal_score
            atr = self._compute_atr(bars)

            news_blocked = False
            if self._config.get("news", {}).get("enabled", False):
                news_blocked, event_name = self._news_gate.should_block(now)
                if news_blocked:
                    logger.info(f"News gate active: {event_name} — entries blocked, exits still armed")

            self._bar_count += 1
            proposals = self._engine.decide(
                bar_idx=self._bar_count,
                timestamp=now,
                open_=bar.open,
                high=bar.high,
                low=bar.low,
                close=bar.close,
                signal=signal_score,
                atr=atr,
            )

            for p in proposals:
                if news_blocked and p.action.action in ("buy", "sell"):
                    logger.info(f"News gate suppressed entry: {p.action.action} ({p.action.reason})")
                    continue
                if self._execute_action(p.action, bar.close):
                    self._engine.commit(p)

            self._state.save_position(self._engine.position)
            self._persist_risk_state()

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

    def on_bar_tick(self) -> None:
        """Called every 15 minutes by the scheduler."""
        try:
            now = self._now()

            if not is_market_open(now, self._market_open, self._market_close):
                return

            close_h, close_m = map(int, self._market_close.split(":"))
            minutes_to_close = (close_h * 60 + close_m) - (now.hour * 60 + now.minute)
            bar_interval = self._config["live"].get("bar_interval_minutes", 15)
            if self._force_close_eod and minutes_to_close <= bar_interval and self._engine.position is not None:
                self._force_close(now)
                return

            bars = self._fetch_bars()
            if bars.empty or len(bars) < 20:
                logger.warning("Insufficient bar data, skipping tick")
                return

            close_price = float(bars.iloc[-1]["close"])
            high = float(bars.iloc[-1]["high"])
            low = float(bars.iloc[-1]["low"])
            open_ = float(bars.iloc[-1]["open"])

            signal_score = self._compute_signal(bars)
            self._last_signal_score = signal_score
            atr = self._compute_atr(bars)

            news_blocked = False
            if self._config.get("news", {}).get("enabled", False):
                news_blocked, event_name = self._news_gate.should_block(now)
                if news_blocked:
                    logger.info(f"News gate active: {event_name} — entries blocked, exits still armed")

            self._bar_count += 1
            proposals = self._engine.decide(
                bar_idx=self._bar_count,
                timestamp=now,
                open_=open_,
                high=high,
                low=low,
                close=close_price,
                signal=signal_score,
                atr=atr,
            )

            for p in proposals:
                if news_blocked and p.action.action in ("buy", "sell"):
                    logger.info(f"News gate suppressed entry: {p.action.action} ({p.action.reason})")
                    continue
                if self._execute_action(p.action, close_price):
                    self._engine.commit(p)

            self._state.save_position(self._engine.position)
            self._persist_risk_state()

        except Exception as e:
            logger.exception(f"Error in on_bar_tick: {e}")
            self._notifier.send_error(str(e), context="on_bar_tick")

    def _fetch_bars(self):
        """Fetch enough historical bars for feature computation."""
        lookback = self._config["live"]["feature_lookback_days"]
        start = self._now() - timedelta(days=lookback)
        return self._broker.get_bars(
            self._symbol,
            self._config["broker"]["timeframe"],
            start=start,
        )

    def _compute_signal(self, bars) -> float:
        """Compute signal score from multi-ticker daily features.

        Fetches VIX/TLT/HYG/DXY/etc via the MultiTickerFetcher (yfinance-backed),
        runs the feature engine, and scores the latest complete row through the
        LightGBM model. Signal is cached per calendar day since features are daily.
        Returns 0.0 if the model isn't configured, fetch fails, or features are NaN.
        """
        if self._model_path is None or self._fetcher is None:
            return 0.0

        today = date.today()
        if self._signal_cache_date == today and self._signal_cache_score is not None:
            return self._signal_cache_score

        try:
            multi_bars = self._fetcher.fetch()
            if not multi_bars:
                return 0.0

            from src.features.engine import compute_features
            from src.model.predict import predict_signal

            features_df = compute_features(multi_bars)
            cols = self._feature_cols or [c for c in features_df.columns if c != "timestamp"]
            latest = features_df.dropna(subset=cols).iloc[-1:] if not features_df.empty else features_df
            if latest.empty:
                logger.warning("No complete feature row available for signal")
                return 0.0

            score = predict_signal(self._model_path, latest[cols].iloc[0])
            self._signal_cache_score = score
            self._signal_cache_date = today
            logger.info(f"Signal score: {score:+.3f}")
            if self._metrics is not None:
                self._metrics.record_signal(self._now(), score)
            return score
        except Exception as e:
            logger.warning(f"Signal computation failed: {e}")
            return 0.0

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

    def _execute_action(self, action: TradeAction, current_price: float) -> bool:
        """Submit an order for the action. Return True if the broker accepted it.

        When False is returned, the caller must not ``commit`` the corresponding
        proposal so engine state stays aligned with broker state.
        """
        try:
            account = self._broker.get_account()
            equity = account.equity

            if action.action in ("buy", "sell"):
                if self._paused or self._killed:
                    logger.info(f"{'Kill switch' if self._killed else 'Paused'} — skipping entry {action.action}")
                    return False
                qty = self._size_to_shares(action.size, equity, current_price)
                if qty <= 0:
                    logger.warning(f"Computed qty=0 for action {action}, skipping")
                    return False
                order = self._broker.submit_order(
                    side=action.action,
                    qty=qty,
                    symbol=self._symbol,
                )
                logger.info(f"Order submitted: {action.action} {qty} {self._symbol} — {order.status}")
                fill_price = order.filled_avg_price if order.filled_avg_price else current_price
                self._notifier.send_trade({
                    "side": action.action,
                    "entry_price": current_price,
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
                return True

            elif action.action == "close":
                pos = self._broker.get_position(self._symbol)
                if pos is None:
                    logger.warning("Close action but no broker position found")
                    return False
                close_side = "sell" if pos.side == "long" else "buy"
                close_qty = pos.qty if action.size >= 1.0 else max(1, int(action.size * pos.qty))
                order = self._broker.submit_order(
                    side=close_side,
                    qty=close_qty,
                    symbol=self._symbol,
                )
                logger.info(f"Close order: {close_side} {close_qty} {self._symbol} — {order.status} ({action.reason})")
                fill_price = order.filled_avg_price if order.filled_avg_price else current_price
                pnl_pct = (
                    (current_price - pos.avg_entry_price) / pos.avg_entry_price
                    if pos.side == "long"
                    else (pos.avg_entry_price - current_price) / pos.avg_entry_price
                )
                self._notifier.send_trade({
                    "side": pos.side,
                    "entry_price": pos.avg_entry_price,
                    "exit_price": current_price,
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
                    )
                return True

        except Exception as e:
            logger.exception(f"Failed to execute action {action}: {e}")
            self._notifier.send_error(str(e), context=f"execute_{action.action}")
            return False

        return False

    def _size_to_shares(self, size_fraction: float, equity: float, price: float) -> int:
        """Convert position size fraction to number of shares."""
        if price <= 0:
            return 0
        return int(math.floor(size_fraction * equity / price))

    def _force_close(self, now: datetime) -> None:
        """Force-close any open position at end of day with proper accounting."""
        logger.info("EOD force-close triggered")
        pos = self._broker.get_position(self._symbol)
        if pos is None and self._engine.position is None:
            return

        current_price = None
        if pos is not None:
            close_side = "sell" if pos.side == "long" else "buy"
            order = self._broker.submit_order(close_side, pos.qty, self._symbol)
            current_price = order.filled_avg_price if order.filled_avg_price else pos.avg_entry_price

        if self._engine.position is not None:
            epos = self._engine.position
            exit_price = current_price or epos.entry_price
            self._engine._close_position(self._bar_count, now, exit_price, "eod_force_close")

        self._state.save_position(None)
        self._persist_risk_state()

    def _persist_risk_state(self) -> None:
        """Save risk manager state after each bar for crash recovery."""
        rm = self._engine._risk_manager
        self._state.save_risk_state(rm._cumulative_pnl, rm._daily_pnl)
        self._state.save_last_trade_time(self._engine._last_trade_time)
        self._state.save_circuit_breaker(rm._stop_loss_times, rm._circuit_breaker_until)
        self._state.save_bar_count(self._bar_count)

    def _daily_reset(self) -> None:
        """Reset daily state at market open (bar count kept monotonic for time-stop)."""
        logger.info("Daily reset")
        self._engine._risk_manager.reset_daily()

    def _refresh_calendar(self) -> None:
        """Weekly economic calendar refresh. Runs Sunday 18:00."""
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
                    "Provider returned no events; calendar not updated",
                    context="weekly_calendar_refresh",
                )
        except Exception as e:
            logger.exception(f"Calendar refresh failed: {e}")
            self._notifier.send_error(str(e), context="weekly_calendar_refresh")

    def _send_daily_summary(self) -> None:
        """Send daily P&L summary via Discord."""
        account = self._broker.get_account()
        trades_today = [
            t for t in self._engine.trade_log
            if t.get("exit_time") and t["exit_time"].date() == self._now().date()
        ]
        total_pnl = sum(t.get("pnl", 0) for t in trades_today)
        wins = [t for t in trades_today if t.get("pnl", 0) > 0]
        win_rate = len(wins) / len(trades_today) if trades_today else 0

        payload = {
            "total_pnl": total_pnl,
            "num_trades": len(trades_today),
            "win_rate": win_rate,
            "equity": account.equity,
        }
        if self._metrics is not None:
            slip = self._metrics.daily_summary()
            payload["mean_entry_slippage_bps"] = slip["mean_entry_slippage_bps"]
            payload["max_entry_slippage_bps"] = slip["max_entry_slippage_bps"]
            payload["mean_exit_slippage_bps"] = slip["mean_exit_slippage_bps"]

        self._notifier.send_daily_summary(payload)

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

    def _heartbeat(self) -> None:
        """Write a heartbeat timestamp to state for dashboard liveness check."""
        try:
            self._state.set_state("heartbeat_iso", self._now().isoformat())
            self._state.set_state("paused", "1" if self._paused else "0")
            self._state.set_state("model_path", self._model_path or "")
            self._state.set_state("stream_mode", "1" if self._bar_stream is not None else "0")
        except Exception:
            logger.exception("heartbeat write failed")

    def _poll_control(self) -> None:
        """Claim and dispatch any pending control commands."""
        if self._control_bus is None:
            return
        try:
            pending = self._control_bus.claim_pending()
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
        self._paused = True
        return "paused"

    def _cmd_resume(self, cmd: Command) -> str:
        if self._killed:
            raise RuntimeError("kill switch is active — restart the loop to resume trading")
        self._paused = False
        return "resumed"

    def _cmd_kill_switch(self, cmd: Command) -> str:
        self._paused = True
        self._killed = True
        pos = self._broker.get_position(self._symbol)
        if pos is None:
            return "no position; trading paused"
        close_side = "sell" if pos.side == "long" else "buy"
        self._broker.submit_order(side=close_side, qty=pos.qty, symbol=self._symbol)
        self._engine.position = None
        self._state.save_position(None)
        self._notifier.send_error("KILL SWITCH activated", context="kill_switch")
        return f"flattened {pos.qty} {self._symbol}; trading paused"

    def _cmd_close_position(self, cmd: Command) -> str:
        pos = self._broker.get_position(self._symbol)
        if pos is None:
            return "no position to close"
        close_side = "sell" if pos.side == "long" else "buy"
        self._broker.submit_order(side=close_side, qty=pos.qty, symbol=self._symbol)
        self._engine.position = None
        self._state.save_position(None)
        return f"closed {pos.qty} {self._symbol}"

    def _cmd_refresh_calendar(self, cmd: Command) -> str:
        if self._calendar_updater is None:
            raise RuntimeError("calendar updater not configured (FMP_API_KEY missing?)")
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

        new_path = cmd.args.get("path")
        if new_path:
            if not Path(new_path).exists():
                raise FileNotFoundError(f"model file not found: {new_path}")
            self._model_path = new_path
        invalidate_model_cache()
        self._signal_cache_score = None
        self._signal_cache_date = None
        return f"model reloaded: {self._model_path or 'none'}"

    def _cmd_reconcile(self, cmd: Command) -> str:
        broker_pos = self._broker.get_position(self._symbol)
        engine_pos = self._engine.position
        if broker_pos is None and engine_pos is None:
            return "in sync (no position)"
        if broker_pos is not None and engine_pos is not None:
            if broker_pos.side == engine_pos.side:
                return f"in sync ({broker_pos.side} {broker_pos.qty} shares)"
            return (
                f"side mismatch: broker={broker_pos.side} {broker_pos.qty} shares, "
                f"engine={engine_pos.side}"
            )
        if broker_pos is not None:
            return f"broker has {broker_pos.side} {broker_pos.qty} shares, engine has none"
        return f"engine has {engine_pos.side} position, broker has none"

    def _cmd_shutdown(self, cmd: Command) -> str:
        self._stop_requested = True
        return "shutdown requested"
