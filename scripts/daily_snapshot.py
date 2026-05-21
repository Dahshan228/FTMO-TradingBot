"""Daily snapshot of MT5 account state and closed-trade history.

Without this, the only ledger of bot performance lives in the MT5 terminal —
which means we can never reconstruct an equity curve, compute live-vs-backtest
divergence, or audit which strategy made the money. This script bridges that
gap by writing two append-only tables:

- ``daily_snapshots``  one row per day per provider with balance/equity/margin
- ``closed_trades``    one row per closed MT5 position (idempotent on position_id)

Idempotent by design: re-running on the same day overwrites the snapshot row
and skips already-recorded closed trades. Safe to run multiple times.

Run manually:  ``python -m scripts.daily_snapshot``
Run from cron / scheduler: same command. Exit 0 = success, non-zero = failure.
"""
from __future__ import annotations

import argparse
import logging
import sys
from datetime import date, datetime, timedelta, timezone
from typing import Iterable

from src.config import load_config
from src.data.database import Database

logger = logging.getLogger(__name__)


# MT5 deal entry types (mt5.DEAL_ENTRY_*). Re-declared here so this module
# is importable without the MT5 package — tests can run without it.
_DEAL_ENTRY_IN = 0
_DEAL_ENTRY_OUT = 1
_DEAL_ENTRY_INOUT = 2

# MT5 deal types (mt5.DEAL_TYPE_*).
_DEAL_TYPE_BUY = 0
_DEAL_TYPE_SELL = 1
_DEAL_TYPE_BALANCE = 2  # deposits, withdrawals, corrections — not trades


def pull_account_state(mt5_mod) -> dict | None:
    """Snapshot the live account state. Returns None on connection failure."""
    info = mt5_mod.account_info()
    if info is None:
        logger.warning("MT5 account_info() returned None: %s", mt5_mod.last_error())
        return None
    positions = mt5_mod.positions_get() or []
    open_pnl = sum(float(p.profit) + float(p.swap) for p in positions)
    return {
        "balance": float(info.balance),
        "equity": float(info.equity),
        "margin_used": float(info.margin),
        "margin_free": float(info.margin_free),
        "margin_level": float(info.margin_level) if info.margin > 0 else None,
        "open_pnl": open_pnl,
        "open_positions": len(positions),
    }


def pull_closed_trades(mt5_mod, since: datetime, until: datetime | None = None) -> list[dict]:
    """Pull closed positions from MT5 deal history in [since, until).

    Groups deals by position_id, keeps only positions that have both an IN
    deal and at least one OUT deal — i.e. fully or partially closed positions.
    Open positions (IN only) are skipped; they'll appear once they close.
    """
    if until is None:
        until = datetime.now(timezone.utc)
    deals = mt5_mod.history_deals_get(since, until)
    if deals is None:
        logger.warning("history_deals_get returned None: %s", mt5_mod.last_error())
        return []
    # Group by position_id, ignoring balance entries (deposits etc).
    by_position: dict[int, list] = {}
    for d in deals:
        if d.type == _DEAL_TYPE_BALANCE:
            continue
        if not d.position_id:
            continue
        by_position.setdefault(d.position_id, []).append(d)

    rows: list[dict] = []
    for pos_id, ds in by_position.items():
        ins = [d for d in ds if d.entry == _DEAL_ENTRY_IN]
        outs = [d for d in ds if d.entry == _DEAL_ENTRY_OUT]
        if not ins or not outs:
            # Position still open (IN only) or weird data (OUT only) — skip.
            continue
        ins.sort(key=lambda d: d.time)
        outs.sort(key=lambda d: d.time)
        first_in = ins[0]
        last_out = outs[-1]
        # Side from the OPENING deal: BUY=long, SELL=short.
        side = "long" if first_in.type == _DEAL_TYPE_BUY else "short"
        # Volume-weighted average exit price across OUT deals.
        total_out_volume = sum(d.volume for d in outs)
        if total_out_volume <= 0:
            continue
        avg_exit_price = sum(d.price * d.volume for d in outs) / total_out_volume
        profit = sum(d.profit for d in outs)
        commission = sum(d.commission for d in ds)
        swap = sum(d.swap for d in ds)
        net_pnl = profit + commission + swap
        rows.append({
            "position_id": int(pos_id),
            "symbol": first_in.symbol,
            "side": side,
            "open_time": datetime.fromtimestamp(first_in.time, tz=timezone.utc).isoformat(),
            "close_time": datetime.fromtimestamp(last_out.time, tz=timezone.utc).isoformat(),
            "open_price": float(first_in.price),
            "close_price": float(avg_exit_price),
            "volume": float(first_in.volume),
            "profit": float(profit),
            "commission": float(commission),
            "swap": float(swap),
            "net_pnl": float(net_pnl),
        })
    return rows


def write_snapshot(db: Database, snap_date: date, provider: str, state: dict) -> None:
    """Upsert today's account snapshot. Re-runs the same day overwrite."""
    db.conn.execute(
        """
        INSERT INTO daily_snapshots
            (snapshot_date, provider, balance, equity, margin_used, margin_free,
             margin_level, open_pnl, open_positions, captured_at)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        ON CONFLICT(snapshot_date, provider) DO UPDATE SET
            balance = excluded.balance,
            equity = excluded.equity,
            margin_used = excluded.margin_used,
            margin_free = excluded.margin_free,
            margin_level = excluded.margin_level,
            open_pnl = excluded.open_pnl,
            open_positions = excluded.open_positions,
            captured_at = excluded.captured_at
        """,
        (
            snap_date.isoformat(),
            provider,
            state["balance"],
            state["equity"],
            state["margin_used"],
            state["margin_free"],
            state["margin_level"],
            state["open_pnl"],
            state["open_positions"],
            datetime.now(timezone.utc).isoformat(),
        ),
    )
    db.conn.commit()


def write_closed_trades(db: Database, trades: Iterable[dict]) -> int:
    """Insert closed-trade rows, skipping any whose position_id is already there.
    Returns the number of newly inserted rows.
    """
    captured = datetime.now(timezone.utc).isoformat()
    inserted = 0
    for t in trades:
        cur = db.conn.execute(
            """
            INSERT OR IGNORE INTO closed_trades
                (position_id, symbol, side, open_time, close_time, open_price,
                 close_price, volume, profit, commission, swap, net_pnl, captured_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                t["position_id"], t["symbol"], t["side"],
                t["open_time"], t["close_time"],
                t["open_price"], t["close_price"], t["volume"],
                t["profit"], t["commission"], t["swap"], t["net_pnl"],
                captured,
            ),
        )
        if cur.rowcount > 0:
            inserted += 1
    db.conn.commit()
    return inserted


def _slippage_bps(execution_side: str, expected: float, fill: float) -> float:
    """Adverse slippage in bps (positive = worse than expected, negative = favorable).

    Mirrors ``TradeMetrics._slippage_bps`` so reconciled rows use the same
    convention as live-logged rows.
    """
    if expected <= 0:
        return 0.0
    if execution_side == "buy":
        return (fill - expected) / expected * 10_000.0
    return (expected - fill) / expected * 10_000.0


def reconcile_execution_events(
    db: Database,
    trades: Iterable[dict],
    tolerance_seconds: int = 300,
) -> int:
    """Backfill ``execution_events.fill_price`` / ``slippage_bps`` from broker truth.

    The live MT5 adapter sometimes records ``result.price`` (the bot's
    pre-submit reference) as the fill price when ``positions_get`` hasn't
    reflected the new position by the time we query. ``history_deals_get``
    always knows the actual deal price — this matches each closed-trade pair
    to its live-logged entry and exit rows by symbol+side+timestamp and
    overwrites the stale fill with the broker's authoritative price, then
    recomputes ``slippage_bps`` against the original ``expected_price``.

    Returns the number of execution_events rows updated. Idempotent: a second
    run with the same trades finds nothing to update.
    """
    side_for_event = {
        ("long", "entry"): "buy",
        ("long", "exit"): "sell",
        ("short", "entry"): "sell",
        ("short", "exit"): "buy",
    }
    # execution_events is created lazily by TradeMetrics on first bot startup;
    # a fresh DB that has never run the equity bot won't have the table yet.
    has_table = db.conn.execute(
        "SELECT name FROM sqlite_master WHERE type='table' AND name='execution_events'"
    ).fetchone()
    if has_table is None:
        return 0
    updated = 0
    for t in trades:
        symbol = t["symbol"]
        broker_side = t["side"]
        for event_type, broker_price_key, broker_time_key in (
            ("entry", "open_price", "open_time"),
            ("exit", "close_price", "close_time"),
        ):
            exec_side = side_for_event.get((broker_side, event_type))
            if exec_side is None:
                continue
            broker_price = float(t[broker_price_key])
            broker_ts = datetime.fromisoformat(t[broker_time_key])
            if broker_ts.tzinfo is None:
                broker_ts = broker_ts.replace(tzinfo=timezone.utc)

            rows = db.conn.execute(
                "SELECT id, timestamp FROM execution_events "
                "WHERE symbol = ? AND side = ? AND event_type = ?",
                (symbol, exec_side, event_type),
            ).fetchall()
            best_id, best_delta = None, None
            for row_id, ts_str in rows:
                ev_ts = datetime.fromisoformat(ts_str)
                if ev_ts.tzinfo is None:
                    ev_ts = ev_ts.replace(tzinfo=timezone.utc)
                delta = abs((ev_ts - broker_ts).total_seconds())
                if delta > tolerance_seconds:
                    continue
                if best_delta is None or delta < best_delta:
                    best_delta = delta
                    best_id = row_id
            if best_id is None:
                continue
            current = db.conn.execute(
                "SELECT expected_price, fill_price, qty FROM execution_events WHERE id = ?",
                (best_id,),
            ).fetchone()
            expected_price = float(current[0])
            current_fill = float(current[1])
            current_qty = float(current[2])
            broker_qty = float(t["volume"])
            new_slip = _slippage_bps(exec_side, expected_price, broker_price)
            fill_changed = abs(current_fill - broker_price) > 1e-9
            qty_changed = abs(current_qty - broker_qty) > 1e-9
            if not fill_changed and not qty_changed:
                continue
            db.conn.execute(
                "UPDATE execution_events SET fill_price = ?, slippage_bps = ?, qty = ? "
                "WHERE id = ?",
                (broker_price, new_slip, broker_qty, best_id),
            )
            updated += 1
    db.conn.commit()
    return updated


def run(db: Database, mt5_mod, lookback_days: int = 30, provider: str = "mt5") -> dict:
    """Main entry. Returns a summary dict. Caller owns mt5 init/shutdown."""
    state = pull_account_state(mt5_mod)
    if state is None:
        return {"snapshot_written": False, "trades_inserted": 0, "error": "no_account_state"}
    today = date.today()
    write_snapshot(db, today, provider, state)
    since = datetime.now(timezone.utc) - timedelta(days=lookback_days)
    trades = pull_closed_trades(mt5_mod, since)
    inserted = write_closed_trades(db, trades)
    reconciled = reconcile_execution_events(db, trades)
    logger.info(
        "Snapshot %s | balance=%.2f equity=%.2f openPnL=%.2f | %d closed trades inserted | %d execution rows reconciled",
        today.isoformat(), state["balance"], state["equity"], state["open_pnl"],
        inserted, reconciled,
    )
    return {
        "snapshot_written": True,
        "trades_inserted": inserted,
        "trades_seen": len(trades),
        "execution_events_reconciled": reconciled,
        "state": state,
    }


def main() -> int:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    parser = argparse.ArgumentParser(description="Daily MT5 account + closed-trade snapshot")
    parser.add_argument("--lookback-days", type=int, default=30,
                        help="How many days back to scan for closed trades (default: 30)")
    parser.add_argument("--provider", default="mt5",
                        help="Provider tag for the snapshot row (default: mt5)")
    args = parser.parse_args()

    config = load_config()
    db = Database(config["data"]["db_path"])
    db.create_tables()  # ensure new tables exist on legacy DBs

    try:
        import MetaTrader5 as mt5  # noqa: WPS433 - lazy import for non-MT5 envs
    except ImportError:
        logger.error("MetaTrader5 module not installed")
        return 2

    if not mt5.initialize():
        logger.error("MT5 initialize failed: %s", mt5.last_error())
        return 3

    try:
        result = run(db, mt5, lookback_days=args.lookback_days, provider=args.provider)
    finally:
        mt5.shutdown()

    # Chain divergence alerter — never blocks snapshot success
    try:
        from scripts.divergence_alert import main as _da_main
        _da_main()
    except SystemExit as exc:
        if exc.code not in (0, None):
            logger.warning("divergence_alert raised SystemExit(%s)", exc.code)
    except Exception as exc:
        logger.warning("divergence_alert raised: %s (non-fatal)", exc)

    if not result.get("snapshot_written"):
        logger.error("Snapshot run failed: %s", result.get("error"))
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
