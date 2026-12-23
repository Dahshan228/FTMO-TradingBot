from __future__ import annotations

"""CLI entry point for live trading."""

import argparse
import logging
import os
import sys
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

from src.broker.adapter import BrokerAPIError
from src.broker.calendar_updater import CalendarUpdater, StaticFileProvider
from src.broker.control_bus import ControlBus
from src.broker.discord import DiscordNotifier
from src.broker.live_loop import LiveTradingLoop
from src.broker.metrics import TradeMetrics
from src.broker.news_gate import NewsGate
from src.broker.order_stream import OrderEventStore
from src.broker.state import StateManager
from src.config import load_config
from src.data.database import Database
from src.execution.engine import ExecutionEngine
from src.model.train import load_sizing_stats


def get_active_broker_config(config: dict) -> dict:
    """Return the broker-specific subdict for the currently-selected provider.

    Lets call sites read provider-specific keys without conditional branching.
    """
    provider = config["broker"]["provider"]
    return config["broker"][provider]


def active_symbol(config: dict) -> str:
    return get_active_broker_config(config)["symbol"]


def make_broker(config: dict):
    """Construct the broker adapter for the configured provider."""
    provider = config["broker"]["provider"]
    if provider == "alpaca":
        from src.broker.adapter import AlpacaAdapter
        # AlpacaAdapter reads config["broker"]["base_url"] etc. from a flat
        # broker section — flatten the alpaca sub-dict up into broker.
        flat = {**config, "broker": {**config["broker"], **config["broker"]["alpaca"]}}
        return AlpacaAdapter(flat)
    if provider == "mt5":
        from src.broker.mt5_adapter import MT5Adapter
        return MT5Adapter(config)
    raise ValueError(f"Unknown provider: {provider}")


def make_bar_stream(config: dict, *, api_key: str = "", secret_key: str = ""):
    """Construct the bar stream for the configured provider."""
    provider = config["broker"]["provider"]
    live_cfg = config.get("live", {})
    if not live_cfg.get("websocket", True):
        return None
    if provider == "alpaca":
        from src.broker.stream import AlpacaBarStream
        return AlpacaBarStream(
            api_key=api_key,
            secret_key=secret_key,
            timeframe_minutes=live_cfg.get("bar_interval_minutes", 15),
            feed=live_cfg.get("websocket_feed", "iex"),
        )
    if provider == "mt5":
        from src.broker.mt5_stream import MT5BarStream
        mt5_cfg = config["broker"]["mt5"]
        return MT5BarStream(
            symbol=mt5_cfg["symbol"],
            timeframe=mt5_cfg["timeframe"],
            poll_interval_s=mt5_cfg.get("bar_poll_interval_s", 5),
        )
    raise ValueError(f"Unknown provider: {provider}")


def make_order_stream(config: dict, *, api_key: str = "", secret_key: str = "", paper: bool = True):
    """Construct the order stream for the configured provider."""
    provider = config["broker"]["provider"]
    if provider == "alpaca":
        from src.broker.order_stream import AlpacaOrderStream
        return AlpacaOrderStream(api_key=api_key, secret_key=secret_key, paper=paper)
    if provider == "mt5":
        from src.broker.mt5_stream import MT5OrderStream
        mt5_cfg = config["broker"]["mt5"]
        return MT5OrderStream(
            symbol=mt5_cfg["symbol"],
            poll_interval_s=mt5_cfg.get("order_poll_interval_s", 2),
        )
    raise ValueError(f"Unknown provider: {provider}")


def is_daily_state_stale(
    last_trade_time: datetime | None,
    now: datetime,
    trading_tz: ZoneInfo,
) -> bool:
    """Return True when restored daily state (daily_pnl, circuit breaker,
    stop-loss timestamps) belongs to a prior trading day and must be cleared
    before trading resumes.

    If we have no last_trade_time we assume the state is stale — a fresh
    install has nothing to protect and this lets any garbage zeros be replaced
    with a clean reset.
    """
    if last_trade_time is None:
        return True
    if last_trade_time.tzinfo is None:
        last_date = last_trade_time.date()
    else:
        last_date = last_trade_time.astimezone(trading_tz).date()
    today = now.astimezone(trading_tz).date()
    return last_date < today


def reconcile_startup(
    *,
    saved_pos,
    broker_pos,
    sizing_equity: float | None = None,
    qty_tolerance: int = 0,
    price_tolerance_bps: float = 25.0,
) -> tuple[str, str]:
    """Compare DB-restored position to broker's current position on startup.

    Returns a (status, message) tuple:
        "ok"        → continue with current state
        "clear_db"  → caller should clear DB position (broker is flat)
        "halt"      → caller should exit; caller logs message as error

    Side is always compared. Qty and avg_entry_price are compared when both
    sides hold a position; deltas larger than tolerance mean a partial fill
    or manual share adjustment slipped through and sizing would be wrong.
    Halt rather than silently continue.
    """
    if saved_pos is None and broker_pos is None:
        return "ok", ""
    if saved_pos is None and broker_pos is not None:
        return "halt", (
            f"Broker holds {broker_pos.side} {broker_pos.qty} shares @ "
            f"{broker_pos.avg_entry_price} but DB has no position. "
            "Halting startup. Resolve via the dashboard (close or reconcile) "
            "and restart."
        )
    if saved_pos is not None and broker_pos is None:
        return "clear_db", (
            "DB has position but broker does not — clearing DB position"
        )

    # Both sides hold a position — verify side, qty, and entry price match.
    if saved_pos.side != broker_pos.side:
        return "halt", (
            f"Side mismatch: broker={broker_pos.side} {broker_pos.qty} shares, "
            f"engine={saved_pos.side}. Halting startup — reconcile manually."
        )

    # Preferred path: saved_pos.qty is the exact share count at entry (minus
    # any filled partial closes), updated in lockstep with the broker. It is
    # stable across restarts regardless of MTM, so compare it directly.
    # Legacy DB rows without qty (or engine-only/backtest positions) fall back
    # to the equity-derived formula — which is MTM-sensitive and only
    # approximate, but preserves backwards compat.
    if saved_pos.qty > 0:
        expected_qty = saved_pos.qty
        mismatch_detail = (
            f"engine expected qty={expected_qty} (from saved Position.qty)"
        )
    elif sizing_equity is not None and saved_pos.entry_price > 0:
        expected_qty = int(saved_pos.size * sizing_equity / saved_pos.entry_price)
        mismatch_detail = (
            f"engine expected ≈{expected_qty} (size={saved_pos.size}, "
            f"entry={saved_pos.entry_price}, derived from current equity — "
            f"MTM-sensitive)"
        )
    else:
        expected_qty = None
        mismatch_detail = ""

    if expected_qty is not None and abs(broker_pos.qty - expected_qty) > qty_tolerance:
        return "halt", (
            f"Qty mismatch: broker={broker_pos.qty}, {mismatch_detail}. "
            "Likely partial fill or manual adjustment — halting so Kelly "
            "sizing is not applied to an unknown position."
        )

    if saved_pos.entry_price > 0:
        price_delta_bps = (
            abs(broker_pos.avg_entry_price - saved_pos.entry_price)
            / saved_pos.entry_price
            * 10_000.0
        )
        if price_delta_bps > price_tolerance_bps:
            return "halt", (
                f"Entry price mismatch: broker={broker_pos.avg_entry_price}, "
                f"engine={saved_pos.entry_price} (Δ={price_delta_bps:.1f}bps > "
                f"{price_tolerance_bps}bps tolerance). Halting — verify fills."
            )

    return "ok", f"Reconciled: {broker_pos.side} {broker_pos.qty} shares"


def main() -> None:
    parser = argparse.ArgumentParser(description="FTMO Trading Bot — Live Trading")
    parser.add_argument("--live", action="store_true", help="Run in live mode (default: paper)")
    args = parser.parse_args()

    # RotatingFileHandler caps each bot log at 10 MB × 10 backups (100 MB max).
    # Plain FileHandler appends forever — a bot running for months would
    # eventually consume the disk. Rotation is transparent to callers.
    from logging.handlers import RotatingFileHandler
    _file_handler = RotatingFileHandler(
        "trading.log", maxBytes=10_000_000, backupCount=10, encoding="utf-8",
    )
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
        handlers=[
            logging.StreamHandler(sys.stdout),
            _file_handler,
        ],
    )
    # APScheduler logs every job tick at INFO — heartbeat (10s), control_poll
    # (5s), shutdown_check (5s), drift_check (60min), etc. That floods
    # trading.log so real signal noise disappears. Raise APScheduler to
    # WARNING; the LiveTradingLoop logger keeps INFO for actionable events.
    logging.getLogger("apscheduler.executors.default").setLevel(logging.WARNING)
    logging.getLogger("apscheduler.scheduler").setLevel(logging.WARNING)
    logger = logging.getLogger(__name__)

    config = load_config()

    from src.broker.mode import get_trading_mode

    # CLI --live flag is a shorthand: forces alpaca.mode=live and live URL.
    # Without --live, the mode comes from settings.yaml (provider-aware).
    if args.live:
        config.setdefault("broker", {}).setdefault("alpaca", {})["mode"] = "live"
        config["broker"]["alpaca"]["base_url"] = "https://api.alpaca.markets"

    display_mode, is_real_money = get_trading_mode(config)

    if is_real_money:
        # Without a TTY (CI/CD, supervisor-launched, nohup) input() either
        # hangs forever or raises EOFError on stdin close. Detect the
        # non-interactive case and require an explicit env var instead so the
        # bot can be launched non-interactively but never silently.
        if sys.stdin.isatty():
            confirm = input(
                f"WARNING: Running in {display_mode} with REAL MONEY. Type 'YES' to confirm: "
            )
            if confirm != "YES":
                print("Aborted.")
                sys.exit(1)
        else:
            env_confirm = os.environ.get("SPY_BOT_LIVE_CONFIRMED", "")
            if env_confirm != "YES":
                print(
                    f"ERROR: {display_mode} requires interactive confirmation OR "
                    "SPY_BOT_LIVE_CONFIRMED=YES set in env (non-interactive run)."
                )
                sys.exit(1)
            logger.warning(
                f"{display_mode} confirmed via SPY_BOT_LIVE_CONFIRMED env var (non-TTY)"
            )

    logger.info(f"Starting FTMO Trading Bot: {display_mode}")
    logger.info(f"Symbol: {active_symbol(config)}")
    logger.info(f"Timeframe: {get_active_broker_config(config)['timeframe']}")
    logger.info(
        f"Risk limits: {config['risk']['daily_loss_limit_pct']:.0%} daily / "
        f"{config['risk']['kill_switch_pct']:.0%} kill switch"
    )

    broker = make_broker(config)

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

    # Honor a tuned signal_threshold from the last training run. settings.yaml
    # carries the default; the Optuna search may have found a better cutoff
    # for the currently deployed model. File is written by run_training when
    # --tune is used; missing file keeps the config default.
    threshold_path = Path(
        config.get("model", {}).get("signal_threshold_path",
                                    "models/signal_threshold.json")
    )
    if threshold_path.exists():
        try:
            import json as _json
            with open(threshold_path) as f:
                tuned = _json.load(f)
            if isinstance(tuned, dict) and "signal_threshold" in tuned:
                tuned_val = float(tuned["signal_threshold"])
                config.setdefault("model", {})["signal_threshold"] = tuned_val
                logger.info(f"Loaded tuned signal_threshold: {tuned_val:.3f}")
        except Exception as exc:
            logger.warning(f"Could not parse {threshold_path}: {exc}")

    # Honor tuned execution params from the last training run. File is written
    # by run_training --tune (live-unit values: time_stop_bars in 15-min bars).
    # When present, overrides the corresponding keys in settings.yaml so the
    # live engine uses the rule-set Optuna found best in walk-forward — not
    # the defaults that may have been calibrated for a previous model. Missing
    # file keeps settings.yaml in force.
    exec_path = Path(
        config.get("model", {}).get("execution_path",
                                    "models/production_execution.json")
    )
    if exec_path.exists():
        try:
            import json as _json
            with open(exec_path) as f:
                tuned_exec = _json.load(f)
            if isinstance(tuned_exec, dict) and tuned_exec:
                # Audit H7: explicitly log every key that differs from the
                # settings.yaml value before overwriting. Otherwise the
                # operator looking at YAML sees one number but the runtime
                # uses another (e.g. time_stop_bars 104 in YAML → 208 here).
                yaml_exec = dict(config.get("execution", {}))
                overrides = []
                for k, v in tuned_exec.items():
                    yaml_v = yaml_exec.get(k, "<unset>")
                    if yaml_v != v:
                        overrides.append(f"{k}: yaml={yaml_v} -> tuned={v}")
                if overrides:
                    logger.warning(
                        "production_execution.json OVERRIDES settings.yaml: %s",
                        "; ".join(overrides),
                    )
                config.setdefault("execution", {}).update(tuned_exec)
                logger.info(
                    "Loaded tuned execution params: "
                    + ", ".join(f"{k}={v}" for k, v in tuned_exec.items())
                )
        except Exception as exc:
            logger.warning(f"Could not parse {exec_path}: {exc}")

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

    # Fail-closed surface: when news gating is enabled but the calendar did
    # not parse, all entries will be blocked with reason "calendar_unavailable"
    # until an operator refreshes. Surface this prominently at startup so it
    # doesn't look like a silent no-trade day.
    if news_cfg.get("enabled", False) and not news_gate.is_loaded:
        msg = (
            f"News gating is enabled but calendar failed to load "
            f"({news_gate.load_error}). Entries will be BLOCKED until "
            f"the operator repairs config/economic_calendar.json (see "
            f"StaticFileProvider docstring in src/broker/calendar_updater.py "
            f"for gov source URLs)."
        )
        logger.error(msg)
        notifier.send_error(msg, context="news_gate_startup")
    elif news_cfg.get("enabled", False) and news_gate.is_stale():
        # Loaded but has no events for the next two weeks — likely stale.
        # Alert without halting since a genuinely quiet stretch is possible.
        msg = (
            "News calendar loaded but appears stale: no high-impact events "
            f"within next {news_gate.STALE_HORIZON_DAYS} days. Refresh "
            "config/economic_calendar.json manually from gov sources if you "
            "expect upcoming CPI/FOMC/NFP prints."
        )
        logger.warning(msg)
        notifier.send_error(msg, context="news_gate_stale")

    state_manager = StateManager(db, provider=config["broker"]["provider"])

    ftmo_compliance = None
    if config["broker"]["provider"] == "mt5":
        from src.risk.ftmo_compliance import FTMOCompliance, FTMOStateStore
        mt5_cfg = config["broker"]["mt5"]
        ftmo_store = FTMOStateStore(db, provider="mt5")
        ftmo_compliance = FTMOCompliance.from_store(
            initial_balance=float(mt5_cfg["challenge_initial_balance"]),
            profit_target_pct=float(mt5_cfg.get("profit_target_pct", 0.10)),
            daily_loss_pct=float(mt5_cfg.get("daily_loss_pct", 0.05)),
            store=ftmo_store,
        )
        logger.info(
            f"FTMO compliance loaded: initial_balance={mt5_cfg['challenge_initial_balance']}, "
            f"profit_target={mt5_cfg.get('profit_target_pct', 0.10):.0%}, "
            f"daily_loss={ftmo_compliance.daily_loss_pct:.0%}"
        )

    metrics = TradeMetrics(db)
    control_bus = ControlBus(db)
    order_event_store = OrderEventStore(db)

    saved_pos = state_manager.load_position()
    if saved_pos is not None:
        logger.info(f"Restored position: {saved_pos.side} at {saved_pos.entry_price}")
        engine.position = saved_pos

    cum_pnl, daily_pnl, unrealized_pnl, peak_cum_pnl = state_manager.load_risk_state()
    last_trade_time = state_manager.load_last_trade_time()
    cb_times, cb_until = state_manager.load_circuit_breaker()

    # Daily state (daily_pnl, circuit breaker, stop-loss timestamps) is only
    # valid for the trading day on which it was recorded. On a restart after
    # the next market open, yesterday's losses would otherwise block trading
    # until the scheduler's daily_reset fires. Cumulative P&L (kill switch)
    # is preserved across days by design.
    trading_tz = ZoneInfo(config.get("live", {}).get("timezone", "US/Eastern"))
    stale_daily = is_daily_state_stale(
        last_trade_time, datetime.now(trading_tz), trading_tz
    )
    today_trading = datetime.now(trading_tz).date()
    last_trade_date = (
        last_trade_time.astimezone(trading_tz).date()
        if last_trade_time is not None and last_trade_time.tzinfo is not None
        else (last_trade_time.date() if last_trade_time is not None else None)
    )
    if stale_daily and (daily_pnl != 0.0 or cb_times or cb_until is not None):
        logger.info(
            f"Clearing stale daily state on startup "
            f"(last_trade_date={last_trade_date}, today={today_trading}): "
            f"daily_pnl={daily_pnl:.4f}, cb_events={len(cb_times)}, "
            f"cb_until={cb_until}"
        )
        daily_pnl = 0.0
        cb_times = []
        cb_until = None
        # Preserve unrealized + peak across the daily reset; they're not
        # daily concepts. Stale unrealized is cleared by the next bar's
        # mark-to-market anyway.
        state_manager.save_risk_state(
            cum_pnl,
            0.0,
            unrealized_pnl=unrealized_pnl,
            peak_cumulative_pnl=peak_cum_pnl,
        )
        state_manager.save_circuit_breaker([], None)

    if cum_pnl != 0.0:
        engine._risk_manager._cumulative_pnl = cum_pnl
        logger.info(f"Restored cumulative P&L: {cum_pnl:.4f}")
    if daily_pnl != 0.0:
        engine._risk_manager._daily_pnl = daily_pnl
        logger.info(f"Restored daily P&L: {daily_pnl:.4f}")
    if unrealized_pnl != 0.0:
        engine._risk_manager._unrealized_pnl = unrealized_pnl
        logger.info(f"Restored unrealized P&L: {unrealized_pnl:.4f}")
    # Always restore peak — it may be 0.0 (cold start) or a real value.
    # Without this, a profitable history would silently reset its peak
    # to 0 on restart and the kill switch would become more permissive.
    engine._risk_manager._peak_cumulative_pnl = max(peak_cum_pnl, cum_pnl)
    if peak_cum_pnl != 0.0:
        logger.info(f"Restored peak cumulative P&L: {peak_cum_pnl:.4f}")

    if last_trade_time is not None:
        engine._last_trade_time = last_trade_time
        logger.info(f"Restored last trade time: {last_trade_time}")

    # Restore last_trade_bar so the bar-distance cooldown check remains
    # honored after a restart. Without this, cooldown_bars resets to
    # effectively-infinity post-reboot and only cooldown_minutes guards
    # against rapid re-entry.
    last_trade_bar = state_manager.load_last_trade_bar()
    if last_trade_bar != -999999:
        engine._last_trade_bar = last_trade_bar
        logger.info(f"Restored last trade bar: {last_trade_bar}")

    if cb_times:
        engine._risk_manager._stop_loss_times = cb_times
        logger.info(f"Restored circuit breaker: {len(cb_times)} recent stop-loss exits")
    if cb_until is not None:
        engine._risk_manager._circuit_breaker_until = cb_until
        logger.info(f"Restored circuit breaker cooldown until: {cb_until}")

    (
        restored_paused,
        restored_killed,
        restored_fetch_circuit,
        restored_manual_pause,
    ) = state_manager.load_halt_flags()
    # A daily-loss pause belongs to the day it was set; clear it once the
    # trading date has rolled over. Kill switch, fetch-circuit, and manual
    # pauses are not daily — they persist across restarts until an operator
    # acts. Without the manual_pause guard, an operator-issued pause from
    # yesterday would be wiped by this branch and the bot would auto-resume.
    if (
        restored_paused
        and not restored_killed
        and not restored_fetch_circuit
        and not restored_manual_pause
        and stale_daily
    ):
        logger.info("Clearing stale daily-loss pause on new trading day")
        restored_paused = False
        state_manager.save_halt_flags(
            paused=False,
            killed=False,
            fetch_circuit_tripped=False,
            manual_pause=False,
        )
    if restored_killed:
        logger.warning(
            "Restored kill-switch state from prior session — loop will start "
            "halted. Clear via dashboard and restart to resume trading."
        )
    if restored_fetch_circuit:
        logger.warning(
            "Restored fetch-circuit state from prior session — loop will start "
            "paused. Resume via dashboard once upstream data is verified healthy."
        )
    elif restored_manual_pause:
        logger.info(
            "Restored manual pause from prior session — loop will start paused "
            "until operator resumes."
        )
    elif restored_paused:
        logger.info("Restored pause state from prior session — loop will start paused.")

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

    try:
        broker_pos = broker.get_position(active_symbol(config))
    except BrokerAPIError as exc:
        logger.error(
            f"Startup reconciliation failed: broker.get_position raised {exc}. "
            "Refusing to start — resolve broker connectivity and retry."
        )
        sys.exit(1)
    sizing_equity: float | None = None
    try:
        sizing_equity = float(broker.get_account().equity)
    except Exception as exc:  # noqa: BLE001 — we handle either outcome below.
        # Unknown equity + a live position (either side) means we cannot
        # verify qty matches the Kelly-sized expectation. Trading from that
        # state risks applying Kelly fractions to a mis-sized position, so
        # we halt rather than silently skip the check. Only the
        # both-sides-flat case is safe to continue with no equity reading.
        both_flat = saved_pos is None and broker_pos is None
        if both_flat:
            logger.warning(
                f"Could not fetch account equity: {exc}. Both sides flat — "
                "continuing with no qty reconciliation needed."
            )
        else:
            logger.error(
                f"Startup reconciliation failed: account equity fetch raised {exc} "
                "while a position is open. Refusing to start — qty sizing cannot "
                "be verified without equity. Resolve broker connectivity and retry."
            )
            sys.exit(1)
    _active_bcfg = get_active_broker_config(config)
    reconcile_status, reconcile_message = reconcile_startup(
        saved_pos=saved_pos,
        broker_pos=broker_pos,
        sizing_equity=sizing_equity,
        qty_tolerance=_active_bcfg.get("reconcile_qty_tolerance", 0),
        price_tolerance_bps=_active_bcfg.get("reconcile_price_tolerance_bps", 25.0),
    )
    if reconcile_status == "halt":
        logger.error(reconcile_message)
        sys.exit(1)
    if reconcile_status == "clear_db":
        logger.warning(reconcile_message)
        engine.position = None
        state_manager.save_position(None)
    elif reconcile_status == "ok" and reconcile_message:
        logger.info(reconcile_message)

    model_path = config.get("model", {}).get("path")
    if model_path and not Path(model_path).exists():
        logger.warning(f"Model file not found at {model_path} — signals will return 0.0")
        model_path = None
    elif model_path:
        logger.info(f"Using signal model: {model_path}")
    else:
        logger.warning("No model.path configured — signals will return 0.0")

    live_cfg = config.get("live", {})
    bar_stream = None
    try:
        bar_stream = make_bar_stream(
            config,
            api_key=os.environ.get("ALPACA_API_KEY", ""),
            secret_key=os.environ.get("ALPACA_SECRET_KEY", ""),
        )
        if bar_stream is not None:
            provider = config["broker"]["provider"]
            feed = live_cfg.get("websocket_feed", "iex")
            tf_minutes = live_cfg.get("bar_interval_minutes", 15)
            logger.info(f"Bar streaming enabled (provider={provider}, feed={feed}, {tf_minutes}Min)")
    except (KeyError, EnvironmentError) as e:
        logger.warning(f"Bar streaming disabled: {e}")

    order_stream = None
    try:
        order_stream = make_order_stream(
            config,
            api_key=os.environ.get("ALPACA_API_KEY", ""),
            secret_key=os.environ.get("ALPACA_SECRET_KEY", ""),
            paper=not args.live,
        )
        logger.info("Order/fill stream enabled")
    except (KeyError, EnvironmentError) as e:
        logger.warning(f"Order stream disabled: {e}")

    cal_path = news_cfg.get("calendar_path", "config/economic_calendar.json")
    # StaticFileProvider reads from the hand-maintained calendar file. The
    # weekly refresh is idempotent and exists only to fire the runway alert
    # when forward coverage drops below the configured threshold.
    calendar_updater = CalendarUpdater(StaticFileProvider(cal_path), cal_path)
    logger.info(f"Weekly calendar refresh enabled (gov-direct: {cal_path})")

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
        initial_paused=restored_paused,
        initial_killed=restored_killed,
        initial_fetch_circuit_tripped=restored_fetch_circuit,
        initial_manual_pause=restored_manual_pause,
        ftmo_compliance=ftmo_compliance,
    )

    loop.start()


if __name__ == "__main__":
    main()
