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
"""

import logging
import threading
from datetime import datetime, timedelta, timezone
from typing import TYPE_CHECKING

import pandas as pd

from src.strategies.btc_trend import _atr_pct, golden_cross_signals

if TYPE_CHECKING:
    from src.broker.adapter import BrokerAdapter
    from src.broker.discord import DiscordNotifier
    from src.broker.state import StateManager
    from src.risk.ftmo_compliance import FTMOCompliance

logger = logging.getLogger(__name__)

_MIN_BARS_FOR_SIGNAL = 200  # need at least slow_ma_window bars


class BTCTrendRunner:
    """APScheduler-based live runner for the BTC golden-cross strategy."""

    def __init__(
        self,
        config: dict,
        broker: "BrokerAdapter",
        state_manager: "StateManager",
        notifier: "DiscordNotifier",
        ftmo_compliance: "FTMOCompliance | None" = None,
    ) -> None:
        self._config = config
        self._broker = broker
        self._state = state_manager
        self._notifier = notifier
        self._ftmo = ftmo_compliance

        btc_cfg = config["broker"]["btc"]
        self._symbol: str = btc_cfg["symbol"]
        self._timeframe: str = btc_cfg.get("timeframe", "D1")
        self._position_size_pct: float = float(btc_cfg.get("position_size_pct", 0.10))
        self._atr_stop_mult: float = float(btc_cfg.get("atr_stop_mult", 3.0))
        self._fast_window: int = int(btc_cfg.get("fast_ma_window", 50))
        self._slow_window: int = int(btc_cfg.get("slow_ma_window", 200))
        self._signal_hour: int = int(btc_cfg.get("signal_check_hour_utc", 0))
        self._signal_minute: int = int(btc_cfg.get("signal_check_minute_utc", 5))
        self._monitor_interval: int = int(btc_cfg.get("monitoring_interval_min", 5))

        # In-memory state: None when flat, dict when long.
        # Keys: entry_price (float), entry_atr_price (float), lots (float),
        #       broker_ref (str | None), entry_time (datetime).
        self._position: dict | None = None
        self._running = False
        self._stop_event = threading.Event()

        # Restore any persisted position across restarts.
        self._restore_state()

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def start(self) -> None:
        """Start the APScheduler loop and block until interrupted."""
        from apscheduler.schedulers.blocking import BlockingScheduler

        logger.info(
            "BTCTrendRunner starting: symbol=%s fast=%d slow=%d "
            "size_pct=%.0f%% atr_stop=%.1fx monitor=%dmin",
            self._symbol, self._fast_window, self._slow_window,
            self._position_size_pct * 100, self._atr_stop_mult,
            self._monitor_interval,
        )

        scheduler = BlockingScheduler(timezone="UTC")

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

        # Fresh daily-bar signal at configured UTC time.
        scheduler.add_job(
            self._daily_signal_check,
            "cron",
            hour=self._signal_hour,
            minute=self._signal_minute,
            id="btc_daily_signal",
        )

        self._running = True
        try:
            scheduler.start()
        except (KeyboardInterrupt, SystemExit):
            logger.info("BTCTrendRunner: shutdown requested")
        finally:
            self._running = False
            scheduler.shutdown(wait=False)

    # ------------------------------------------------------------------
    # Scheduled jobs
    # ------------------------------------------------------------------

    def _daily_signal_check(self) -> None:
        """Run once per day at the configured UTC time for a fresh daily-bar check."""
        logger.info("BTCTrendRunner: daily signal check at %s UTC", datetime.now(timezone.utc).strftime("%H:%M"))
        self._check_signal(log_bars=True)

    def _check_signal(self, *, log_bars: bool = False) -> None:
        """Fetch daily bars, compute crossover, and enter or exit as needed."""
        try:
            bars = self._fetch_daily_bars()
        except Exception as exc:
            logger.error("BTCTrendRunner: bar fetch failed: %s", exc)
            self._notifier.send_error(str(exc), context="btc_bar_fetch")
            return

        if bars is None or len(bars) < _MIN_BARS_FOR_SIGNAL:
            bar_count = len(bars) if bars is not None else 0
            logger.warning(
                "BTCTrendRunner: insufficient bars (%d < %d) — skipping signal",
                bar_count, _MIN_BARS_FOR_SIGNAL,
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

        if self._position is None:
            if current_signal == 1:
                self._enter_long(current_price, atr_price)
        else:
            if current_signal == 0:
                logger.info(
                    "BTCTrendRunner: death cross detected — closing position "
                    "(entry=%.2f current=%.2f)", self._position["entry_price"], current_price
                )
                self._close_position(current_price, reason="death_cross")

    def _check_stops_and_ftmo(self) -> None:
        """Check ATR stop and FTMO gates; close position if triggered."""
        if self._position is None and self._ftmo is None:
            return  # Nothing to do when flat and no compliance check.

        # Always check FTMO compliance when a position is open.
        if not self._enforce_ftmo():
            return  # Already handled inside _enforce_ftmo (closes if needed).

        if self._position is None:
            return

        # Fetch current price.
        try:
            current_price = self._get_current_price()
        except Exception as exc:
            logger.error("BTCTrendRunner: price fetch failed: %s", exc)
            return

        if current_price is None:
            return

        self._check_atr_stop(current_price)

    # ------------------------------------------------------------------
    # Entry / exit
    # ------------------------------------------------------------------

    def _enter_long(self, price: float, atr_price: float) -> None:
        """Submit a buy order and persist the new position."""
        try:
            account = self._broker.get_account()
            equity = float(account.equity)
        except Exception as exc:
            logger.error("BTCTrendRunner: could not fetch equity for sizing: %s", exc)
            return

        lots = self._broker.quantize_size(
            size_frac=self._position_size_pct,
            equity=equity,
            price=price,
        )
        if lots == 0.0:
            logger.warning(
                "BTCTrendRunner: size below min lot — skipping entry "
                "(equity=%.2f price=%.2f size_pct=%.0f%%)",
                equity, price, self._position_size_pct * 100,
            )
            return

        # SL attached at entry: entry_price - atr_stop_mult * ATR_price.
        sl_price = price - self._atr_stop_mult * atr_price
        if sl_price <= 0:
            sl_price = None  # degenerate case; avoid negative price

        logger.info(
            "BTCTrendRunner: golden cross — entering LONG symbol=%s lots=%.4f "
            "price=%.2f sl=%.2f atr_price=%.4f",
            self._symbol, lots, price, sl_price or 0.0, atr_price,
        )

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
            logger.error("BTCTrendRunner: entry order failed: %s", exc)
            self._notifier.send_error(str(exc), context="btc_entry")
            return

        fill_price = order.filled_avg_price if order.filled_avg_price else price
        self._position = {
            "entry_price": fill_price,
            "entry_atr_price": atr_price,
            "lots": lots,
            "broker_ref": order.id,
            "entry_time": datetime.now(timezone.utc),
            "sl_price": sl_price,
        }
        self._persist_position()

        self._notifier.send_trade({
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
        """Submit a sell (close) order and clear persisted position."""
        if self._position is None:
            return

        lots = self._position["lots"]
        entry_price = self._position["entry_price"]

        logger.info(
            "BTCTrendRunner: closing LONG reason=%s lots=%.4f entry=%.2f current=%.2f",
            reason, lots, entry_price, price,
        )

        try:
            order = self._broker.submit_order(
                side="sell",
                qty=lots,
                symbol=self._symbol,
                order_type="market",
            )
        except Exception as exc:
            logger.error("BTCTrendRunner: close order failed (reason=%s): %s", reason, exc)
            self._notifier.send_error(str(exc), context=f"btc_close_{reason}")
            return

        fill_price = order.filled_avg_price if order.filled_avg_price else price
        pnl = (fill_price - entry_price) / entry_price * self._position_size_pct

        self._notifier.send_trade({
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

        self._position = None
        self._persist_position()

    # ------------------------------------------------------------------
    # Stop checks
    # ------------------------------------------------------------------

    def _check_atr_stop(self, current_price: float) -> None:
        """Fire ATR stop if price has dropped below the threshold."""
        if self._position is None:
            return

        sl_price = self._position.get("sl_price")
        if sl_price is None:
            # Compute from ATR if not already stored.
            atr_price = self._position["entry_atr_price"]
            sl_price = self._position["entry_price"] - self._atr_stop_mult * atr_price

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
        immediately.
        """
        if self._ftmo is None:
            return True

        try:
            equity = float(self._broker.get_account().equity)
        except Exception as exc:
            logger.error("BTCTrendRunner: equity fetch failed in FTMO check: %s", exc)
            return True  # Fail-open on transient fetch errors; do not force-close.

        if not self._ftmo.check_overall_limit(equity):
            logger.error(
                "BTCTrendRunner: FTMO overall loss limit hit (equity=%.2f)", equity
            )
            self._notifier.send_error(
                f"FTMO overall loss limit hit — equity={equity:.2f}",
                context="btc_ftmo_overall",
            )
            if self._position is not None:
                price = self._get_current_price() or self._position["entry_price"]
                self._close_position(price, reason="ftmo_overall_limit")
            return False

        if not self._ftmo.check_daily_limit(equity):
            logger.error(
                "BTCTrendRunner: FTMO daily loss limit hit (equity=%.2f)", equity
            )
            self._notifier.send_error(
                f"FTMO daily loss limit hit — equity={equity:.2f}",
                context="btc_ftmo_daily",
            )
            if self._position is not None:
                price = self._get_current_price() or self._position["entry_price"]
                self._close_position(price, reason="ftmo_daily_limit")
            return False

        return True

    # ------------------------------------------------------------------
    # Bar / price fetching
    # ------------------------------------------------------------------

    def _fetch_daily_bars(self) -> pd.DataFrame | None:
        """Fetch 400+ daily bars from MT5; fall back to yfinance if too few."""
        lookback_days = 400  # ~400 calendar days covers 200+ trading days
        start = datetime.now(timezone.utc) - timedelta(days=lookback_days)

        bars: pd.DataFrame | None = None
        try:
            bars = self._broker.get_bars(
                symbol=self._symbol,
                timeframe=self._timeframe,
                start=start,
            )
        except Exception as exc:
            logger.warning("BTCTrendRunner: MT5 get_bars failed: %s — trying yfinance", exc)

        if bars is not None and len(bars) >= _MIN_BARS_FOR_SIGNAL:
            return bars

        # Fall back to yfinance for BTC-USD.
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
                return bars  # return whatever MT5 gave us (may be None)
            yf_bars = yf_bars.rename(columns=str.lower).reset_index()
            yf_bars = yf_bars.rename(columns={"date": "timestamp", "index": "timestamp"})
            if "timestamp" not in yf_bars.columns and "Date" in yf_bars.columns:
                yf_bars = yf_bars.rename(columns={"Date": "timestamp"})
            # Ensure required columns present.
            for col in ("open", "high", "low", "close"):
                if col not in yf_bars.columns:
                    logger.error("BTCTrendRunner: yfinance missing column %s", col)
                    return bars
            logger.info(
                "BTCTrendRunner: yfinance returned %d bars for BTC-USD", len(yf_bars)
            )
            return yf_bars
        except Exception as exc:
            logger.error("BTCTrendRunner: yfinance fallback failed: %s", exc)
            return bars

    def _get_current_price(self) -> float | None:
        """Return the current BTC price from the broker position or last bar."""
        try:
            pos = self._broker.get_position(self._symbol)
            if pos is not None and pos.current_price:
                return float(pos.current_price)
        except Exception:
            pass

        # Fall back to latest bar close.
        try:
            start = datetime.now(timezone.utc) - timedelta(hours=2)
            bars = self._broker.get_bars(
                symbol=self._symbol,
                timeframe="H1",
                start=start,
            )
            if bars is not None and len(bars) > 0:
                return float(bars["close"].iloc[-1])
        except Exception as exc:
            logger.warning("BTCTrendRunner: could not fetch current price: %s", exc)

        return None

    # ------------------------------------------------------------------
    # State persistence
    # ------------------------------------------------------------------

    def _persist_position(self) -> None:
        """Persist the current position dict to the state KV store."""
        import json
        if self._position is None:
            self._state.set_state(f"{self._state._provider}:btc_position", "")
        else:
            # Serialize entry_time separately as isoformat.
            data = dict(self._position)
            entry_time = data.get("entry_time")
            if isinstance(entry_time, datetime):
                data["entry_time"] = entry_time.isoformat()
            self._state.set_state(
                f"{self._state._provider}:btc_position",
                json.dumps(data),
            )

    def _restore_state(self) -> None:
        """Restore in-memory position from the KV store on startup."""
        import json
        raw = self._state.get_state(f"{self._state._provider}:btc_position")
        if not raw:
            return
        try:
            data = json.loads(raw)
            # Rehydrate entry_time.
            if "entry_time" in data and data["entry_time"]:
                data["entry_time"] = datetime.fromisoformat(data["entry_time"])
            self._position = data
            logger.info(
                "BTCTrendRunner: restored position entry=%.2f lots=%.4f",
                data.get("entry_price", 0.0), data.get("lots", 0.0),
            )
        except Exception as exc:
            logger.warning("BTCTrendRunner: could not restore position state: %s", exc)
            self._position = None
