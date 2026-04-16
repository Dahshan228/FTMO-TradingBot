from __future__ import annotations

"""Live trading loop — APScheduler-based bar-by-bar execution during market hours."""

import logging
import math
import signal
import sys
from datetime import date, datetime, timedelta

from src.broker.adapter import BrokerAdapter
from src.broker.calendar_updater import CalendarUpdater
from src.broker.discord import DiscordNotifier
from src.broker.live_data import MultiTickerFetcher
from src.broker.metrics import TradeMetrics
from src.broker.news_gate import NewsGate
from src.broker.state import StateManager
from src.broker.stream import BarStream, StreamBar
from src.execution.engine import ExecutionEngine, TradeAction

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
        self._running = False
        self._bar_count = 0
        self._last_signal_score: float = 0.0

        live_cfg = config["live"]
        self._market_open = live_cfg["market_open"]
        self._market_close = live_cfg["market_close"]
        self._force_close_eod = live_cfg.get("force_close_eod", True)
        self._symbol = config["broker"]["symbol"]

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

    def _on_stream_bar(self, bar: StreamBar) -> None:
        """Handler for aggregated bars from the websocket. Runs the same tick
        logic as the polling path, but uses the bar's OHLC directly instead of
        fetching via REST.
        """
        try:
            now = bar.timestamp
            if not is_market_open(now, self._market_open, self._market_close):
                return

            close_h, close_m = map(int, self._market_close.split(":"))
            minutes_to_close = (close_h * 60 + close_m) - (now.hour * 60 + now.minute)
            if self._force_close_eod and minutes_to_close <= 0 and self._engine.position is not None:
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

            if self._config.get("news", {}).get("enabled", False):
                blocked, event_name = self._news_gate.should_block(now)
                if blocked:
                    logger.info(f"News gate blocked: {event_name}")
                    return

            self._bar_count += 1
            actions = self._engine.on_bar(
                bar_idx=self._bar_count,
                timestamp=now,
                open_=bar.open,
                high=bar.high,
                low=bar.low,
                close=bar.close,
                signal=signal_score,
                atr=atr,
            )

            for action in actions:
                self._execute_action(action, bar.close)

            self._state.save_position(self._engine.position)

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

    def on_bar_tick(self) -> None:
        """Called every 15 minutes by the scheduler."""
        try:
            now = datetime.now()

            if not is_market_open(now, self._market_open, self._market_close):
                return

            close_h, close_m = map(int, self._market_close.split(":"))
            minutes_to_close = (close_h * 60 + close_m) - (now.hour * 60 + now.minute)
            if self._force_close_eod and minutes_to_close <= 0 and self._engine.position is not None:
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

            if self._config.get("news", {}).get("enabled", False):
                blocked, event_name = self._news_gate.should_block(now)
                if blocked:
                    logger.info(f"News gate blocked: {event_name}")
                    return

            self._bar_count += 1
            actions = self._engine.on_bar(
                bar_idx=self._bar_count,
                timestamp=now,
                open_=open_,
                high=high,
                low=low,
                close=close_price,
                signal=signal_score,
                atr=atr,
            )

            for action in actions:
                self._execute_action(action, close_price)

            self._state.save_position(self._engine.position)

        except Exception as e:
            logger.exception(f"Error in on_bar_tick: {e}")
            self._notifier.send_error(str(e), context="on_bar_tick")

    def _fetch_bars(self):
        """Fetch enough historical bars for feature computation."""
        lookback = self._config["live"]["feature_lookback_days"]
        start = datetime.now() - timedelta(days=lookback)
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
                self._metrics.record_signal(datetime.now(), score)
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

    def _execute_action(self, action: TradeAction, current_price: float) -> None:
        """Convert a TradeAction to a broker order."""
        try:
            account = self._broker.get_account()
            equity = account.equity

            if action.action in ("buy", "sell"):
                qty = self._size_to_shares(action.size, equity, current_price)
                if qty <= 0:
                    logger.warning(f"Computed qty=0 for action {action}, skipping")
                    return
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
                        timestamp=datetime.now(),
                        symbol=self._symbol,
                        side=action.action,
                        expected_price=current_price,
                        fill_price=fill_price,
                        qty=qty,
                        signal_score=self._last_signal_score,
                        reason=action.reason,
                    )

            elif action.action == "close":
                pos = self._broker.get_position(self._symbol)
                if pos is None:
                    logger.warning("Close action but no broker position found")
                    return
                close_side = "sell" if pos.side == "long" else "buy"
                close_qty = int(action.size * pos.qty) if action.size < 1.0 else pos.qty
                if close_qty <= 0:
                    close_qty = pos.qty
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
                        timestamp=datetime.now(),
                        symbol=self._symbol,
                        side=close_side,
                        expected_price=current_price,
                        fill_price=fill_price,
                        qty=close_qty,
                        exit_reason=action.reason,
                        pnl_pct=pnl_pct,
                    )

        except Exception as e:
            logger.exception(f"Failed to execute action {action}: {e}")
            self._notifier.send_error(str(e), context=f"execute_{action.action}")

    def _size_to_shares(self, size_fraction: float, equity: float, price: float) -> int:
        """Convert position size fraction to number of shares."""
        if price <= 0:
            return 0
        return int(math.floor(size_fraction * equity / price))

    def _force_close(self, now: datetime) -> None:
        """Force-close any open position at end of day."""
        logger.info("EOD force-close triggered")
        pos = self._broker.get_position(self._symbol)
        if pos is not None:
            close_side = "sell" if pos.side == "long" else "buy"
            self._broker.submit_order(close_side, pos.qty, self._symbol)
        self._engine.position = None
        self._state.save_position(None)

    def _daily_reset(self) -> None:
        """Reset daily state at market open."""
        logger.info("Daily reset")
        self._engine._risk_manager.reset_daily()
        self._bar_count = 0

    def _refresh_calendar(self) -> None:
        """Weekly economic calendar refresh. Runs Sunday 18:00."""
        if self._calendar_updater is None:
            return
        try:
            from datetime import date as _date
            today = _date.today()
            horizon = today + timedelta(days=90)
            n = self._calendar_updater.update(today, horizon)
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
            if t.get("exit_time") and t["exit_time"].date() == datetime.now().date()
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
