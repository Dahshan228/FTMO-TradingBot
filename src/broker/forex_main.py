from __future__ import annotations

"""CLI entry point for the multi-pair forex trend bot.

Trades 2-3 forex majors via golden-cross trend on daily bars.  Runs as a
separate process from the equity bot (``src.broker.main``) and BTC bot
(``src.broker.btc_main``); all three share the same MT5 terminal and FTMO
account, with combined exposure capped at ``risk.combined_exposure_cap_pct``.

Usage:
    python -m src.broker.forex_main            # demo / paper mode
    python -m src.broker.forex_main --live     # funded (real money) -- prompts for confirmation

Environment variables:
    FTMO_MT5_ACCOUNT   -- required
    FTMO_MT5_PASSWORD  -- required
    FTMO_MT5_SERVER    -- optional (falls back to settings.yaml mt5.server)
    DISCORD_WEBHOOK_URL -- optional (notifications disabled if missing)
    FOREX_BOT_LIVE_CONFIRMED=YES -- allows non-interactive funded launch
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
from src.strategies.forex_runner import ForexTrendRunner, reconcile_forex_startup

logger = logging.getLogger(__name__)

_STATE_PROVIDER = "mt5_forex"


def _build_config_with_forex_mode(config: dict, *, live: bool) -> dict:
    """Return config with mt5.mode set to 'funded' when --live is passed."""
    if live:
        import copy
        config = copy.deepcopy(config)
        config["broker"]["mt5"]["mode"] = "funded"
    return config


def _make_mt5_broker(config: dict):
    """Construct an MT5Adapter.  Forex pairs are passed per-call so we leave
    the default mt5.symbol untouched (broker still works even though the
    'default' symbol won't be one of the forex pairs)."""
    from src.broker.mt5_adapter import MT5Adapter
    return MT5Adapter(config)


def main() -> None:
    parser = argparse.ArgumentParser(description="Forex Trend Bot -- FTMO MT5")
    parser.add_argument(
        "--live", action="store_true",
        help="Run in funded (real money) mode -- requires confirmation",
    )
    args = parser.parse_args()

    # RotatingFileHandler caps forex_trading.log at 10 MB × 10 backups
    # (100 MB max). Plain FileHandler grows unbounded — a bot running for
    # months eventually fills the disk.
    from logging.handlers import RotatingFileHandler
    _forex_file_handler = RotatingFileHandler(
        "forex_trading.log", maxBytes=10_000_000, backupCount=10, encoding="utf-8",
    )
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
        handlers=[
            logging.StreamHandler(sys.stdout),
            _forex_file_handler,
        ],
    )
    # APScheduler INFO-level logs flood every 5s control-poll; quiet to
    # WARNING so only real failures appear in forex_trading.log.
    logging.getLogger("apscheduler.executors.default").setLevel(logging.WARNING)
    logging.getLogger("apscheduler.scheduler").setLevel(logging.WARNING)

    config = load_config()
    config = _build_config_with_forex_mode(config, live=args.live)

    display_mode, is_real_money = get_trading_mode(config)

    if is_real_money:
        if sys.stdin.isatty():
            confirm = input(
                f"WARNING: Running Forex bot in {display_mode} with REAL MONEY. "
                "Type 'YES' to confirm: "
            )
            if confirm != "YES":
                print("Aborted.")
                sys.exit(1)
        else:
            env_confirm = os.environ.get("FOREX_BOT_LIVE_CONFIRMED", "")
            if env_confirm != "YES":
                print(
                    f"ERROR: {display_mode} requires interactive confirmation OR "
                    "FOREX_BOT_LIVE_CONFIRMED=YES set in env (non-interactive run)."
                )
                sys.exit(1)
            logger.warning(
                "%s confirmed via FOREX_BOT_LIVE_CONFIRMED env var (non-TTY)",
                display_mode,
            )

    fx_cfg = config["broker"].get("forex", {})
    pairs = fx_cfg.get("pairs", [])
    if not pairs:
        logger.error(
            "No forex pairs configured. Add broker.forex.pairs to settings.yaml "
            "before launching the forex bot."
        )
        sys.exit(1)
    symbols = [p["symbol"] for p in pairs]

    logger.info("Starting Forex Trend Bot: %s", display_mode)
    logger.info("Pairs: %s", ", ".join(symbols))
    for p in pairs:
        logger.info(
            "  %s: fast=%s slow=%s size=%.0f%% atr_stop=%.1fx",
            p["symbol"], p.get("fast_ma_window", 50), p.get("slow_ma_window", 200),
            float(p.get("position_size_pct", 0.05)) * 100,
            float(p.get("atr_stop_mult", 4.0)),
        )
    logger.info(
        "Risk limits: %.0f%% daily / %.0f%% kill switch (FTMO account-level)",
        float(config.get("risk", {}).get("daily_loss_limit_pct", 0.03)) * 100,
        float(config.get("risk", {}).get("kill_switch_pct", 0.06)) * 100,
    )

    broker = _make_mt5_broker(config)

    db = Database(config["data"]["db_path"])
    db.create_tables()

    state_manager = StateManager(db, provider=_STATE_PROVIDER)

    mt5_cfg = config["broker"]["mt5"]
    from src.risk.ftmo_compliance import FTMOCompliance, FTMOStateStore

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
    control_bus = ControlBus(db)

    # News gate — primary defense for forex pairs against BoJ/BoE/ECB
    # rate decisions. Same calendar file the equity + BTC bots use; the
    # country expansion to JP/GB/UK/EU events is what makes this useful
    # for forex.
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

    notifier.send_startup(
        f"Forex Trend Bot | {display_mode} | {','.join(symbols)}"
    )

    runner = ForexTrendRunner(
        config=config,
        broker=broker,
        state_manager=state_manager,
        notifier=notifier,
        ftmo_compliance=ftmo_compliance,
        ftmo_store=ftmo_store,
        control_bus=control_bus,
        news_gate=news_gate,
    )

    # Per-pair startup reconciliation. A halt on ONE pair must not take
    # down the entire bot — the other pairs may legitimately hold positions
    # that need monitoring. Disable the dirty pair (mark its position None
    # locally, blocking entries until the operator clears it) but continue
    # starting the runner for healthy pairs. If EVERY pair is halted there
    # is nothing to run, so we exit.
    results = reconcile_forex_startup(runner)
    halted_pairs = []
    healthy_pairs = []
    for sym, (status, msg) in results.items():
        if status == "clear_db":
            logger.warning("Forex startup reconcile [%s]: %s", sym, msg)
            runner._positions[sym] = None
            runner._persist_position(sym)
            healthy_pairs.append(sym)
        elif status == "halt":
            logger.error("Forex startup reconcile [%s] HALT: %s", sym, msg)
            halted_pairs.append((sym, msg))
            # Disable this pair locally so signal checks skip it. Healthy
            # pairs continue to be monitored / traded.
            runner.disable_pair(sym, reason=msg)
        else:
            logger.info("Forex startup reconcile [%s]: OK", sym)
            healthy_pairs.append(sym)

    if halted_pairs:
        for sym, msg in halted_pairs:
            notifier.send_error(
                f"Pair disabled at startup: {msg}",
                context=f"forex_reconcile_halt_{sym}",
            )

    if not healthy_pairs:
        logger.error(
            "Forex startup: ALL pairs halted at reconcile (%d/%d). Nothing to run.",
            len(halted_pairs), len(results),
        )
        sys.exit(1)

    # Optional MT5OrderStream wiring per symbol.  One stream instance per pair
    # because MT5OrderStream is symbol-scoped; persisted to the same
    # order_events table as the equity / BTC bots.
    streams: list = []
    try:
        from src.broker.mt5_stream import MT5OrderStream
        from src.broker.order_stream import OrderEventStore
        order_event_store = OrderEventStore(db)
        for sym in symbols:
            stream = MT5OrderStream(symbol=sym, poll_interval_s=2)
            stream.subscribe(order_event_store.record)
            stream.start()
            streams.append(stream)
            logger.info("Forex MT5OrderStream started (symbol=%s)", sym)
    except Exception as exc:
        logger.warning(
            "Forex MT5OrderStream failed to start: %s — fill audit disabled", exc
        )
        streams = []

    try:
        runner.start()
    except Exception as exc:
        logger.exception("Forex bot fatal error: %s", exc)
        notifier.send_error(str(exc), context="forex_fatal")
        sys.exit(1)
    finally:
        for stream in streams:
            try:
                stream.stop()
            except Exception:
                pass


if __name__ == "__main__":
    main()
