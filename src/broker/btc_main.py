from __future__ import annotations

"""CLI entry point for the BTC trend-following bot.

Runs the golden-cross strategy on BTCUSD.sim (FTMO Demo) via MT5.
This process is entirely separate from ``src.broker.main`` (equity LightGBM
bot on US500.sim). Both connect to the same MT5 terminal and FTMO account;
FTMO sees the combined account-level P&L. Each bot enforces FTMO gates
independently against current equity (which is already combined).

Usage:
    python -m src.broker.btc_main            # demo / paper mode
    python -m src.broker.btc_main --live     # funded (real money) -- prompts for confirmation

Environment variables:
    FTMO_MT5_ACCOUNT   -- required
    FTMO_MT5_PASSWORD  -- required
    FTMO_MT5_SERVER    -- optional (falls back to settings.yaml mt5.server)
    DISCORD_WEBHOOK_URL -- optional (notifications disabled if missing)
    BTC_BOT_LIVE_CONFIRMED=YES -- allows non-interactive funded launch
"""

import argparse
import logging
import os
import sys

from src.broker.control_bus import ControlBus
from src.broker.discord import DiscordNotifier
from src.broker.mode import get_trading_mode
from src.broker.state import StateManager
from src.config import load_config
from src.data.database import Database
from src.strategies.btc_runner import BTCTrendRunner, reconcile_btc_startup

logger = logging.getLogger(__name__)

_STATE_PROVIDER = "mt5_btc"


def _build_config_with_btc_mode(config: dict, *, live: bool) -> dict:
    """Return config with mt5.mode set to 'funded' when --live is passed."""
    if live:
        import copy
        config = copy.deepcopy(config)
        config["broker"]["mt5"]["mode"] = "funded"
    return config


def _make_mt5_broker(config: dict):
    """Construct an MT5Adapter pointing at the BTC symbol."""
    import copy
    cfg = copy.deepcopy(config)
    # Temporarily override the mt5 symbol so MT5Adapter resolves BTCUSD.sim
    # instead of the equity symbol (US500.sim).
    btc_cfg = cfg["broker"].get("btc", {})
    cfg["broker"]["mt5"]["symbol"] = btc_cfg.get("symbol", "BTCUSD.sim")
    from src.broker.mt5_adapter import MT5Adapter
    return MT5Adapter(cfg)


def main() -> None:
    parser = argparse.ArgumentParser(description="BTC Trend Bot -- FTMO MT5")
    parser.add_argument(
        "--live", action="store_true",
        help="Run in funded (real money) mode -- requires confirmation",
    )
    args = parser.parse_args()

    # RotatingFileHandler caps btc_trading.log at 10 MB × 10 backups
    # (100 MB max). Plain FileHandler grows unbounded — a bot running for
    # months eventually fills the disk.
    from logging.handlers import RotatingFileHandler
    _btc_file_handler = RotatingFileHandler(
        "btc_trading.log", maxBytes=10_000_000, backupCount=10, encoding="utf-8",
    )
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
        handlers=[
            logging.StreamHandler(sys.stdout),
            _btc_file_handler,
        ],
    )
    # APScheduler logs every job run at INFO ("Running job ...", "Job ...
    # executed successfully") which floods the bot log with one heartbeat
    # entry every 10s — making real signal noise impossible to find. Raise
    # to WARNING so only failures and misfires surface; the trading-loop
    # logger keeps its own INFO-level entries for actionable events.
    logging.getLogger("apscheduler.executors.default").setLevel(logging.WARNING)
    logging.getLogger("apscheduler.scheduler").setLevel(logging.WARNING)

    config = load_config()
    config = _build_config_with_btc_mode(config, live=args.live)

    display_mode, is_real_money = get_trading_mode(config)

    if is_real_money:
        if sys.stdin.isatty():
            confirm = input(
                f"WARNING: Running BTC bot in {display_mode} with REAL MONEY. "
                "Type 'YES' to confirm: "
            )
            if confirm != "YES":
                print("Aborted.")
                sys.exit(1)
        else:
            env_confirm = os.environ.get("BTC_BOT_LIVE_CONFIRMED", "")
            if env_confirm != "YES":
                print(
                    f"ERROR: {display_mode} requires interactive confirmation OR "
                    "BTC_BOT_LIVE_CONFIRMED=YES set in env (non-interactive run)."
                )
                sys.exit(1)
            logger.warning(
                "%s confirmed via BTC_BOT_LIVE_CONFIRMED env var (non-TTY)",
                display_mode,
            )

    btc_cfg = config["broker"].get("btc", {})
    symbol = btc_cfg.get("symbol", "BTCUSD.sim")

    logger.info("Starting BTC Trend Bot: %s", display_mode)
    logger.info("Symbol: %s", symbol)
    logger.info(
        "Strategy: golden cross fast=%s slow=%s size=%.0f%% atr_stop=%.1fx",
        btc_cfg.get("fast_ma_window", 50),
        btc_cfg.get("slow_ma_window", 200),
        float(btc_cfg.get("position_size_pct", 0.10)) * 100,
        float(btc_cfg.get("atr_stop_mult", 3.0)),
    )
    logger.info(
        "Risk limits: %.0f%% daily / %.0f%% kill switch (FTMO account-level)",
        float(config.get("risk", {}).get("daily_loss_limit_pct", 0.03)) * 100,
        float(config.get("risk", {}).get("kill_switch_pct", 0.06)) * 100,
    )

    broker = _make_mt5_broker(config)

    db = Database(config["data"]["db_path"])
    db.create_tables()

    # State provider="mt5_btc" keeps BTC state separate from equity bot ("mt5").
    state_manager = StateManager(db, provider=_STATE_PROVIDER)

    mt5_cfg = config["broker"]["mt5"]
    from src.risk.ftmo_compliance import FTMOCompliance, FTMOStateStore

    # Use a separate FTMOStateStore provider so BTC prev-day-close baseline does
    # not overwrite the equity bot's baseline. Both still read current equity
    # from the live MT5 account_info call so they share the true combined P&L.
    ftmo_store = FTMOStateStore(db, provider=_STATE_PROVIDER)
    ftmo_compliance = FTMOCompliance.from_store(
        initial_balance=float(mt5_cfg["challenge_initial_balance"]),
        profit_target_pct=float(mt5_cfg.get("profit_target_pct", 0.10)),
        daily_loss_pct=float(mt5_cfg.get("daily_loss_pct", 0.05)),
        store=ftmo_store,
    )
    logger.info(
        "FTMO compliance loaded: initial_balance=%s profit_target=%.0f%% daily_loss=%.0f%%",
        mt5_cfg["challenge_initial_balance"],
        float(mt5_cfg.get("profit_target_pct", 0.10)) * 100,
        ftmo_compliance.daily_loss_pct * 100,
    )

    notifier = DiscordNotifier(webhook_url=os.environ.get("DISCORD_WEBHOOK_URL"))

    # BLOCKING-5: ControlBus so the dashboard can send kill_switch / shutdown.
    control_bus = ControlBus(db)

    # News gate — only constructed when news.enabled=true. Same calendar
    # file the equity bot uses; the country expansion to JP/GB/EU added
    # for forex protection benefits BTC too (Fed days move BTC).
    news_gate = None
    news_cfg = config.get("news", {})
    if news_cfg.get("enabled", False):
        from src.broker.news_gate import NewsGate
        news_gate = NewsGate(
            calendar_path=news_cfg.get("calendar_path", "config/economic_calendar.json"),
            block_before_min=int(news_cfg.get("block_minutes_before", 30)),
            block_after_min=int(news_cfg.get("block_minutes_after", 15)),
        )
        logger.info("News gate enabled (%d events loaded)", len(news_gate._events))

    notifier.send_startup(f"BTC Trend Bot | {display_mode} | {symbol}")

    runner = BTCTrendRunner(
        config=config,
        broker=broker,
        state_manager=state_manager,
        notifier=notifier,
        ftmo_compliance=ftmo_compliance,
        ftmo_store=ftmo_store,
        control_bus=control_bus,
        news_gate=news_gate,
    )

    # BLOCKING-2: startup reconciliation before any scheduled jobs run.
    status, msg = reconcile_btc_startup(runner)
    if status == "clear_db":
        logger.warning("BTC startup reconcile: %s", msg)
        runner._position = None
        runner._persist_position()
    elif status == "halt":
        logger.error("BTC startup reconcile HALT: %s", msg)
        notifier.send_error(msg, context="btc_reconcile_halt")
        sys.exit(1)
    else:
        logger.info("BTC startup reconcile: OK")

    # M2: Wire MT5OrderStream so BTC fills are persisted to order_events table.
    # The stream polls MT5 positions every 2 s and emits OrderEvent records;
    # OrderEventStore persists each to the same order_events table used by the
    # equity bot, queryable by symbol after the fact.
    order_stream = None
    try:
        from src.broker.mt5_stream import MT5OrderStream
        from src.broker.order_stream import OrderEventStore
        order_stream = MT5OrderStream(symbol=symbol, poll_interval_s=2)
        order_event_store = OrderEventStore(db)
        order_stream.subscribe(order_event_store.record)
        order_stream.start()
        logger.info("BTC MT5OrderStream started (symbol=%s)", symbol)
    except Exception as exc:
        logger.warning("BTC MT5OrderStream failed to start: %s — fill audit disabled", exc)
        order_stream = None

    try:
        runner.start()
    except Exception as exc:
        logger.exception("BTC bot fatal error: %s", exc)
        notifier.send_error(str(exc), context="btc_fatal")
        sys.exit(1)
    finally:
        if order_stream is not None:
            try:
                order_stream.stop()
            except Exception:
                pass


if __name__ == "__main__":
    main()
