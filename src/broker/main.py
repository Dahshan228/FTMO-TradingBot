from __future__ import annotations

"""CLI entry point for live trading."""

import argparse
import logging
import os
import sys
from pathlib import Path

from src.broker.adapter import AlpacaAdapter
from src.broker.calendar_updater import CalendarUpdater, FMPProvider
from src.broker.control_bus import ControlBus
from src.broker.discord import DiscordNotifier
from src.broker.live_loop import LiveTradingLoop
from src.broker.metrics import TradeMetrics
from src.broker.news_gate import NewsGate
from src.broker.order_stream import AlpacaOrderStream, OrderEventStore
from src.broker.state import StateManager
from src.broker.stream import AlpacaBarStream
from src.config import load_config
from src.data.database import Database
from src.execution.engine import ExecutionEngine
from src.model.train import load_sizing_stats


def main() -> None:
    parser = argparse.ArgumentParser(description="SPY Trading Bot — Live Trading")
    parser.add_argument("--live", action="store_true", help="Run in live mode (default: paper)")
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
        handlers=[
            logging.StreamHandler(sys.stdout),
            logging.FileHandler("trading.log"),
        ],
    )
    logger = logging.getLogger(__name__)

    config = load_config()

    if args.live:
        config["broker"]["base_url"] = "https://api.alpaca.markets"
        confirm = input("WARNING: Running in LIVE mode with real money. Type 'YES' to confirm: ")
        if confirm != "YES":
            print("Aborted.")
            sys.exit(1)

    mode = "LIVE" if args.live else "PAPER"
    logger.info(f"Starting SPY Trading Bot in {mode} mode")
    logger.info(f"Symbol: {config['broker']['symbol']}")
    logger.info(f"Timeframe: {config['broker']['timeframe']}")
    logger.info(f"Risk limits: {config['risk']['daily_loss_limit_pct']:.0%} daily / {config['risk']['kill_switch_pct']:.0%} kill switch")

    broker = AlpacaAdapter(config)

    db = Database(config["data"]["db_path"])
    db.create_tables()

    # Load sizing stats from the last training run if available; otherwise
    # fall back to conservative defaults. Keeps Kelly calibrated to actual
    # walk-forward edge rather than hardcoded constants.
    sizing_cfg_path = config.get("model", {}).get(
        "sizing_stats_path", "models/sizing_stats.json"
    )
    stats = load_sizing_stats(sizing_cfg_path) or {
        "win_rate": 0.55, "avg_win": 0.02, "avg_loss": 0.015,
    }
    logger.info(
        f"Sizing stats (win_rate={stats['win_rate']:.3f}, "
        f"avg_win={stats['avg_win']:.4f}, avg_loss={stats['avg_loss']:.4f})"
    )

    engine = ExecutionEngine(
        config,
        win_rate=stats["win_rate"],
        avg_win=stats["avg_win"],
        avg_loss=stats["avg_loss"],
    )

    news_cfg = config.get("news", {})
    news_gate = NewsGate(
        calendar_path=news_cfg.get("calendar_path", "config/economic_calendar.json"),
        block_before_min=news_cfg.get("block_minutes_before", 30),
        block_after_min=news_cfg.get("block_minutes_after", 15),
    )

    notifier = DiscordNotifier(webhook_url=os.environ.get("DISCORD_WEBHOOK_URL"))

    state_manager = StateManager(db)
    metrics = TradeMetrics(db)
    control_bus = ControlBus(db)
    order_event_store = OrderEventStore(db)

    saved_pos = state_manager.load_position()
    if saved_pos is not None:
        logger.info(f"Restored position: {saved_pos.side} at {saved_pos.entry_price}")
        engine.position = saved_pos

    cum_pnl, daily_pnl = state_manager.load_risk_state()
    if cum_pnl != 0.0:
        engine._risk_manager._cumulative_pnl = cum_pnl
        logger.info(f"Restored cumulative P&L: {cum_pnl:.4f}")
    if daily_pnl != 0.0:
        engine._risk_manager._daily_pnl = daily_pnl
        logger.info(f"Restored daily P&L: {daily_pnl:.4f}")

    last_trade_time = state_manager.load_last_trade_time()
    if last_trade_time is not None:
        engine._last_trade_time = last_trade_time
        logger.info(f"Restored last trade time: {last_trade_time}")

    cb_times, cb_until = state_manager.load_circuit_breaker()
    if cb_times:
        engine._risk_manager._stop_loss_times = cb_times
        logger.info(f"Restored circuit breaker: {len(cb_times)} recent stop-loss exits")
    if cb_until is not None:
        engine._risk_manager._circuit_breaker_until = cb_until
        logger.info(f"Restored circuit breaker cooldown until: {cb_until}")

    initial_bar_count = state_manager.load_bar_count()
    if saved_pos is not None:
        # Keep bar counter monotonic with the restored position so time-stop
        # fires correctly. If we lost the counter but kept the position, advance
        # it past entry_bar to avoid negative bars_held.
        if initial_bar_count < saved_pos.entry_bar:
            initial_bar_count = saved_pos.entry_bar
            logger.warning(
                f"bar_count was stale — advancing to restored entry_bar "
                f"({saved_pos.entry_bar}) to preserve time-stop semantics"
            )
    if initial_bar_count > 0:
        logger.info(f"Restored bar count: {initial_bar_count}")

    broker_pos = broker.get_position(config["broker"]["symbol"])
    if saved_pos is None and broker_pos is not None:
        logger.error(
            f"Broker holds {broker_pos.side} {broker_pos.qty} shares @ "
            f"{broker_pos.avg_entry_price} but DB has no position. "
            "Halting startup. Resolve via the dashboard (close or reconcile) "
            "and restart."
        )
        sys.exit(1)
    elif saved_pos is not None and broker_pos is None:
        logger.warning("DB has position but broker does not — clearing DB position")
        engine.position = None
        state_manager.save_position(None)
    elif saved_pos is not None and broker_pos is not None:
        if saved_pos.side != broker_pos.side:
            logger.error(
                f"Side mismatch: broker={broker_pos.side} {broker_pos.qty} shares, "
                f"engine={saved_pos.side}. Halting startup — reconcile manually."
            )
            sys.exit(1)

    model_path = config.get("model", {}).get("path")
    if model_path and not Path(model_path).exists():
        logger.warning(f"Model file not found at {model_path} — signals will return 0.0")
        model_path = None
    elif model_path:
        logger.info(f"Using signal model: {model_path}")
    else:
        logger.warning("No model.path configured — signals will return 0.0")

    live_cfg = config.get("live", {})
    use_stream = live_cfg.get("websocket", True)
    bar_stream = None
    if use_stream:
        try:
            tf_minutes = live_cfg.get("bar_interval_minutes", 15)
            feed = live_cfg.get("websocket_feed", "iex")
            bar_stream = AlpacaBarStream(
                api_key=os.environ["ALPACA_API_KEY"],
                secret_key=os.environ["ALPACA_SECRET_KEY"],
                timeframe_minutes=tf_minutes,
                feed=feed,
            )
            logger.info(f"Websocket bar streaming enabled ({feed}, {tf_minutes}Min)")
        except (KeyError, EnvironmentError) as e:
            logger.warning(f"Websocket streaming disabled: {e}")

    order_stream = None
    try:
        order_stream = AlpacaOrderStream(
            api_key=os.environ["ALPACA_API_KEY"],
            secret_key=os.environ["ALPACA_SECRET_KEY"],
            paper=not args.live,
        )
        logger.info("Order/fill stream enabled (TradingStream)")
    except (KeyError, EnvironmentError) as e:
        logger.warning(f"Order stream disabled: {e}")

    fmp_key = os.environ.get("FMP_API_KEY")
    if fmp_key:
        calendar_updater = CalendarUpdater(
            FMPProvider(api_key=fmp_key),
            news_cfg.get("calendar_path", "config/economic_calendar.json"),
        )
        logger.info("Weekly calendar refresh enabled (FMP)")
    else:
        calendar_updater = None
        logger.warning("FMP_API_KEY not set — automated calendar refresh disabled")

    loop = LiveTradingLoop(
        config=config,
        broker=broker,
        engine=engine,
        news_gate=news_gate,
        state_manager=state_manager,
        notifier=notifier,
        model_path=model_path,
        metrics=metrics,
        calendar_updater=calendar_updater,
        bar_stream=bar_stream,
        control_bus=control_bus,
        order_stream=order_stream,
        order_event_store=order_event_store,
        initial_bar_count=initial_bar_count,
    )

    loop.start()


if __name__ == "__main__":
    main()
