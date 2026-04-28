"""Tests for scripts/daily_snapshot.py.

Mocks MT5 with a stub module so the tests run on any host. Verifies
idempotency, deal-grouping correctness, and the open-position skip.
"""
from __future__ import annotations

from datetime import date, datetime, timedelta, timezone
from types import SimpleNamespace

import pytest

from scripts.daily_snapshot import (
    pull_account_state,
    pull_closed_trades,
    run,
    write_closed_trades,
    write_snapshot,
    _DEAL_ENTRY_IN,
    _DEAL_ENTRY_OUT,
    _DEAL_TYPE_BUY,
    _DEAL_TYPE_SELL,
    _DEAL_TYPE_BALANCE,
)
from src.data.database import Database


@pytest.fixture
def db(tmp_path):
    d = Database(str(tmp_path / "test.db"))
    d.create_tables()
    yield d
    d.close()


def _deal(**kwargs):
    """Build a minimal MT5 deal object."""
    base = {
        "ticket": 1,
        "order": 0,
        "time": int(datetime(2026, 4, 15, 10, 0, tzinfo=timezone.utc).timestamp()),
        "type": _DEAL_TYPE_BUY,
        "entry": _DEAL_ENTRY_IN,
        "position_id": 100,
        "symbol": "BTCUSD.sim",
        "volume": 0.1,
        "price": 70000.0,
        "commission": -2.5,
        "swap": 0.0,
        "profit": 0.0,
    }
    base.update(kwargs)
    return SimpleNamespace(**base)


class _FakeMT5:
    def __init__(self, account=None, positions=None, deals=None):
        self._account = account
        self._positions = positions or []
        self._deals = deals
        self._last_error = (0, "ok")

    def account_info(self):
        return self._account

    def positions_get(self):
        return self._positions

    def history_deals_get(self, since, until):
        return self._deals

    def last_error(self):
        return self._last_error


def test_pull_account_state_extracts_fields():
    mt5 = _FakeMT5(
        account=SimpleNamespace(
            balance=100000.0, equity=99950.0, margin=3200.0,
            margin_free=96750.0, margin_level=3123.4,
        ),
        positions=[
            SimpleNamespace(profit=-30.0, swap=-1.0),
            SimpleNamespace(profit=10.0, swap=0.5),
        ],
    )
    state = pull_account_state(mt5)
    assert state["balance"] == 100000.0
    assert state["equity"] == 99950.0
    assert state["margin_used"] == 3200.0
    assert state["margin_level"] == 3123.4
    assert state["open_positions"] == 2
    assert state["open_pnl"] == pytest.approx(-30.0 - 1.0 + 10.0 + 0.5)


def test_pull_account_state_handles_zero_margin():
    """No open positions → margin=0 → margin_level should be None, not /0."""
    mt5 = _FakeMT5(
        account=SimpleNamespace(
            balance=100000.0, equity=100000.0, margin=0.0,
            margin_free=100000.0, margin_level=0.0,
        ),
        positions=[],
    )
    state = pull_account_state(mt5)
    assert state["margin_level"] is None
    assert state["open_pnl"] == 0.0
    assert state["open_positions"] == 0


def test_pull_account_state_returns_none_on_failure():
    mt5 = _FakeMT5(account=None)
    assert pull_account_state(mt5) is None


def test_pull_closed_trades_skips_balance_entries():
    """Initial-balance / deposit entries (type=2) must not appear as trades."""
    deals = [
        _deal(ticket=1, type=_DEAL_TYPE_BALANCE, position_id=0, symbol="",
              profit=100000.0, comment="Initial balance"),
    ]
    mt5 = _FakeMT5(deals=deals)
    rows = pull_closed_trades(mt5, datetime.now(timezone.utc) - timedelta(days=1))
    assert rows == []


def test_pull_closed_trades_skips_open_positions():
    """A position with only an IN deal (still open) must not be emitted."""
    deals = [
        _deal(ticket=1, position_id=100, entry=_DEAL_ENTRY_IN, type=_DEAL_TYPE_BUY),
    ]
    mt5 = _FakeMT5(deals=deals)
    rows = pull_closed_trades(mt5, datetime.now(timezone.utc) - timedelta(days=1))
    assert rows == []


def test_pull_closed_trades_emits_closed_position():
    open_t = int(datetime(2026, 4, 15, 10, 0, tzinfo=timezone.utc).timestamp())
    close_t = int(datetime(2026, 4, 16, 14, 0, tzinfo=timezone.utc).timestamp())
    deals = [
        _deal(ticket=1, position_id=200, entry=_DEAL_ENTRY_IN, type=_DEAL_TYPE_BUY,
              time=open_t, volume=0.1, price=70000.0, commission=-2.5),
        _deal(ticket=2, position_id=200, entry=_DEAL_ENTRY_OUT, type=_DEAL_TYPE_SELL,
              time=close_t, volume=0.1, price=71000.0, commission=-2.5,
              swap=-0.5, profit=100.0),
    ]
    mt5 = _FakeMT5(deals=deals)
    rows = pull_closed_trades(mt5, datetime.now(timezone.utc) - timedelta(days=7))
    assert len(rows) == 1
    r = rows[0]
    assert r["position_id"] == 200
    assert r["side"] == "long"
    assert r["open_price"] == 70000.0
    assert r["close_price"] == 71000.0
    assert r["volume"] == 0.1
    assert r["profit"] == 100.0
    assert r["commission"] == pytest.approx(-5.0)
    assert r["swap"] == pytest.approx(-0.5)
    assert r["net_pnl"] == pytest.approx(100.0 - 5.0 - 0.5)


def test_pull_closed_trades_short_side():
    """Opening deal of type SELL → side = 'short'."""
    deals = [
        _deal(ticket=1, position_id=300, entry=_DEAL_ENTRY_IN, type=_DEAL_TYPE_SELL,
              symbol="USDJPY.sim", volume=0.05, price=159.50),
        _deal(ticket=2, position_id=300, entry=_DEAL_ENTRY_OUT, type=_DEAL_TYPE_BUY,
              symbol="USDJPY.sim", volume=0.05, price=159.20, profit=15.0),
    ]
    mt5 = _FakeMT5(deals=deals)
    rows = pull_closed_trades(mt5, datetime.now(timezone.utc) - timedelta(days=7))
    assert rows[0]["side"] == "short"


def test_pull_closed_trades_aggregates_partial_exits():
    """Two OUT deals at different prices → volume-weighted close_price."""
    deals = [
        _deal(ticket=1, position_id=400, entry=_DEAL_ENTRY_IN, type=_DEAL_TYPE_BUY,
              volume=0.10, price=100.0),
        _deal(ticket=2, position_id=400, entry=_DEAL_ENTRY_OUT, type=_DEAL_TYPE_SELL,
              volume=0.04, price=101.0, profit=4.0),
        _deal(ticket=3, position_id=400, entry=_DEAL_ENTRY_OUT, type=_DEAL_TYPE_SELL,
              volume=0.06, price=102.0, profit=12.0),
    ]
    mt5 = _FakeMT5(deals=deals)
    rows = pull_closed_trades(mt5, datetime.now(timezone.utc) - timedelta(days=7))
    assert len(rows) == 1
    # weighted: (101*0.04 + 102*0.06) / 0.10 = (4.04 + 6.12) / 0.10 = 101.6
    assert rows[0]["close_price"] == pytest.approx(101.6)
    assert rows[0]["profit"] == pytest.approx(16.0)


def test_pull_closed_trades_handles_empty_history():
    mt5 = _FakeMT5(deals=[])
    assert pull_closed_trades(mt5, datetime.now(timezone.utc) - timedelta(days=1)) == []


def test_pull_closed_trades_handles_none_response():
    """history_deals_get can return None on transport error — must not crash."""
    mt5 = _FakeMT5(deals=None)
    assert pull_closed_trades(mt5, datetime.now(timezone.utc) - timedelta(days=1)) == []


def test_write_snapshot_inserts_row(db):
    state = {
        "balance": 100000.0, "equity": 99900.0,
        "margin_used": 3000.0, "margin_free": 96900.0,
        "margin_level": 3330.0, "open_pnl": -100.0, "open_positions": 3,
    }
    write_snapshot(db, date(2026, 4, 28), "mt5", state)
    row = db.conn.execute(
        "SELECT balance, equity, open_positions FROM daily_snapshots "
        "WHERE snapshot_date=? AND provider=?", ("2026-04-28", "mt5"),
    ).fetchone()
    assert row == (100000.0, 99900.0, 3)


def test_write_snapshot_idempotent_overwrites_same_day(db):
    """Re-running on the same day must update, not duplicate."""
    base = {
        "balance": 100000.0, "equity": 99900.0,
        "margin_used": 3000.0, "margin_free": 96900.0,
        "margin_level": 3330.0, "open_pnl": -100.0, "open_positions": 3,
    }
    write_snapshot(db, date(2026, 4, 28), "mt5", base)
    base2 = {**base, "equity": 99950.0, "open_pnl": -50.0}
    write_snapshot(db, date(2026, 4, 28), "mt5", base2)
    rows = db.conn.execute(
        "SELECT equity, open_pnl FROM daily_snapshots WHERE snapshot_date=?",
        ("2026-04-28",),
    ).fetchall()
    assert len(rows) == 1
    assert rows[0] == (99950.0, -50.0)


def test_write_closed_trades_idempotent_on_position_id(db):
    """Re-inserting the same position_id must not create duplicates."""
    trade = {
        "position_id": 12345, "symbol": "BTCUSD.sim", "side": "long",
        "open_time": "2026-04-25T10:00:00+00:00",
        "close_time": "2026-04-26T14:00:00+00:00",
        "open_price": 70000.0, "close_price": 71000.0, "volume": 0.1,
        "profit": 100.0, "commission": -5.0, "swap": -0.5, "net_pnl": 94.5,
    }
    inserted_first = write_closed_trades(db, [trade])
    inserted_second = write_closed_trades(db, [trade])
    assert inserted_first == 1
    assert inserted_second == 0
    count = db.conn.execute("SELECT COUNT(*) FROM closed_trades").fetchone()[0]
    assert count == 1


def test_run_full_flow(db):
    """End-to-end: account state + one closed BTC trade lands in both tables."""
    open_t = int(datetime(2026, 4, 25, 10, 0, tzinfo=timezone.utc).timestamp())
    close_t = int(datetime(2026, 4, 26, 14, 0, tzinfo=timezone.utc).timestamp())
    mt5 = _FakeMT5(
        account=SimpleNamespace(
            balance=100100.0, equity=100100.0, margin=0.0,
            margin_free=100100.0, margin_level=0.0,
        ),
        positions=[],
        deals=[
            _deal(ticket=1, position_id=500, entry=_DEAL_ENTRY_IN,
                  type=_DEAL_TYPE_BUY, time=open_t, volume=0.1, price=70000.0),
            _deal(ticket=2, position_id=500, entry=_DEAL_ENTRY_OUT,
                  type=_DEAL_TYPE_SELL, time=close_t, volume=0.1, price=71000.0,
                  profit=100.0),
        ],
    )
    result = run(db, mt5, lookback_days=7)
    assert result["snapshot_written"] is True
    assert result["trades_inserted"] == 1

    snap = db.conn.execute("SELECT balance FROM daily_snapshots").fetchone()
    assert snap == (100100.0,)
    trades = db.conn.execute(
        "SELECT position_id, symbol, profit FROM closed_trades"
    ).fetchall()
    assert trades == [(500, "BTCUSD.sim", 100.0)]


def test_run_returns_error_on_account_failure(db):
    mt5 = _FakeMT5(account=None)
    result = run(db, mt5)
    assert result["snapshot_written"] is False
    # No snapshot row written
    count = db.conn.execute("SELECT COUNT(*) FROM daily_snapshots").fetchone()[0]
    assert count == 0
