"""Shadow validation framework entry point.

Loads `config/shadow_strategies.yaml`, fetches live bars (MT5 for broker
symbols, yfinance for ETH-USD and other non-broker), advances each
registered strategy one step per bar, persists shadow trades + state.

Run as a long-running process under `scripts/run_forever_shadow.py`.
"""
from __future__ import annotations

import argparse
import json
import logging
import os
import signal
import sys
import time
from datetime import date, timedelta

import pandas as pd

from src.config import load_config
from src.data.database import Database
from src.strategies.shadow import ShadowStrategy, load_strategies
from src.strategies.shadow_runner import ShadowState, evaluate_strategy_step

logger = logging.getLogger(__name__)

POLL_INTERVAL_S = 300  # daily strategies don't need faster

_shutdown = {"flag": False}


def _state_key(name: str) -> str:
    return f"shadow:{name}:position"


def _load_state(db: Database, name: str) -> ShadowState:
    raw = db.get_state(_state_key(name))
    if not raw:
        return ShadowState(in_position=False)
    d = json.loads(raw)
    return ShadowState(**d)


def _save_state(db: Database, name: str, state: ShadowState) -> None:
    db.set_state(_state_key(name), json.dumps(state.__dict__))


def _fetch_bars(strategy: ShadowStrategy, mt5_mod, lookback: int = 365):
    if strategy.bar_source == "yfinance":
        import yfinance as yf
        end = date.today() + timedelta(days=1)
        start = end - timedelta(days=lookback + 30)
        df = yf.Ticker(strategy.symbol).history(
            start=start.isoformat(), end=end.isoformat(),
            interval="1d", auto_adjust=False,
        ).reset_index()
        df.columns = [str(c).lower() for c in df.columns]
        if "date" in df.columns:
            df = df.rename(columns={"date": "timestamp"})
        df["timestamp"] = pd.to_datetime(df["timestamp"]).dt.tz_localize(None)
        return df[["timestamp", "open", "high", "low", "close"]].dropna() \
            .reset_index(drop=True)
    if strategy.bar_source == "mt5":
        if mt5_mod is None:
            raise RuntimeError("MT5 not initialized for mt5-source strategy")
        rates = mt5_mod.copy_rates_from_pos(
            strategy.symbol, mt5_mod.TIMEFRAME_D1, 0, lookback,
        )
        if rates is None or len(rates) == 0:
            return pd.DataFrame(columns=["timestamp", "open", "high", "low", "close"])
        df = pd.DataFrame(rates)
        df["timestamp"] = pd.to_datetime(df["time"], unit="s")
        return df[["timestamp", "open", "high", "low", "close"]].copy()
    raise ValueError(f"unknown bar_source: {strategy.bar_source}")


def _handle_signal(sig, _frame):
    logger.info("shadow_main got signal %s; shutting down.", sig)
    _shutdown["flag"] = True


def _attach_mt5() -> object | None:
    try:
        import MetaTrader5 as mt5
        try:
            from dotenv import load_dotenv
            load_dotenv()
        except ImportError:
            pass
        if not mt5.initialize():
            logger.error("MT5 initialize failed: %s", mt5.last_error())
            return None
        acct = os.environ.get("FTMO_MT5_ACCOUNT")
        pwd = os.environ.get("FTMO_MT5_PASSWORD")
        server = os.environ.get("FTMO_MT5_SERVER")
        if acct and pwd and server:
            if not mt5.login(int(acct), password=pwd, server=server):
                logger.error("MT5 login failed.")
                mt5.shutdown()
                return None
        return mt5
    except Exception as exc:
        logger.warning("MT5 attach failed: %s", exc)
        return None


def main() -> int:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s shadow_main: %(message)s",
    )
    parser = argparse.ArgumentParser(description="Shadow validation runner")
    parser.add_argument("--strategies",
                        default="config/shadow_strategies.yaml")
    parser.add_argument("--once", action="store_true",
                        help="One pass then exit (smoke checks)")
    args = parser.parse_args()

    config = load_config()
    db = Database(config["data"]["db_path"])
    db.create_tables()

    try:
        strategies = load_strategies(args.strategies)
    except FileNotFoundError:
        logger.warning("no shadow strategies file at %s; idling.",
                       args.strategies)
        strategies = []
    if not strategies:
        logger.warning("no shadow strategies configured; idling.")
    logger.info("loaded %d shadow strategies: %s",
                len(strategies), [s.name for s in strategies])

    mt5_mod = None
    needs_mt5 = any(s.bar_source == "mt5" for s in strategies)
    if needs_mt5:
        mt5_mod = _attach_mt5()

    signal.signal(signal.SIGINT, _handle_signal)
    signal.signal(signal.SIGTERM, _handle_signal)
    if sys.platform == "win32":
        try:
            signal.signal(signal.SIGBREAK, _handle_signal)
        except (AttributeError, ValueError):
            pass

    try:
        while not _shutdown["flag"]:
            for strategy in strategies:
                try:
                    bars = _fetch_bars(strategy, mt5_mod)
                except Exception as exc:
                    logger.warning("bar fetch failed for %s: %s",
                                   strategy.name, exc)
                    continue
                if bars.empty:
                    continue
                state = _load_state(db, strategy.name)
                new_state, trade = evaluate_strategy_step(
                    strategy=strategy, bars=bars, state=state, db=db,
                )
                if new_state != state:
                    _save_state(db, strategy.name, new_state)
                if trade is not None:
                    logger.info("shadow trade closed: %s pnl=%.4f reason=%s",
                                trade["strategy_name"], trade["simulated_pnl"],
                                trade["exit_reason"])
            if args.once:
                break
            slept = 0
            while slept < POLL_INTERVAL_S and not _shutdown["flag"]:
                time.sleep(1)
                slept += 1
    finally:
        if mt5_mod is not None:
            try:
                mt5_mod.shutdown()
            except Exception:
                pass
        try:
            db.close()
        except Exception:
            pass
    return 0


if __name__ == "__main__":
    sys.exit(main())
