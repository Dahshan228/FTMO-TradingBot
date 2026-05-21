from __future__ import annotations

"""Live-trading performance metrics — slippage, signal distribution, backtest divergence.

Persists every fill and signal score to SQLite so we can compare live behavior
against backtest expectations over time. Fails closed: any logging error is
swallowed so metrics can never block trading.
"""

import logging
import math
import statistics
from dataclasses import dataclass
from datetime import date, datetime, timedelta, timezone

from src.data.database import Database

logger = logging.getLogger(__name__)


@dataclass
class TradeMetrics:
    """Records and aggregates live execution metrics."""

    db: Database

    def __post_init__(self) -> None:
        # Running count of write failures. Swallowing SQLite errors is the
        # safer default (metrics must never block trading), but we still need
        # to surface persistent failure — otherwise rolling Kelly, regime
        # KPIs, and backtest-divergence all silently drift from reality.
        self._write_failures: int = 0
        self._last_write_error: str = ""
        self._ensure_tables()

    @property
    def write_failures(self) -> int:
        """Cumulative count of failed metric writes since construction."""
        return self._write_failures

    @property
    def last_write_error(self) -> str:
        """Last write-failure error message, empty if none."""
        return self._last_write_error

    def _record_failure(self, fn_name: str, exc: Exception) -> None:
        self._write_failures += 1
        self._last_write_error = f"{fn_name}: {type(exc).__name__}: {exc}"
        logger.warning(self._last_write_error)

    def _ensure_tables(self) -> None:
        self.db.conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS execution_events (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                timestamp TEXT NOT NULL,
                symbol TEXT NOT NULL,
                side TEXT NOT NULL,
                event_type TEXT NOT NULL,
                expected_price REAL NOT NULL,
                fill_price REAL NOT NULL,
                qty REAL NOT NULL,
                signal_score REAL,
                slippage_bps REAL NOT NULL,
                pnl_pct REAL,
                reason TEXT
            );

            CREATE INDEX IF NOT EXISTS idx_execution_events_timestamp
                ON execution_events (timestamp);

            CREATE TABLE IF NOT EXISTS signal_log (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                timestamp TEXT NOT NULL,
                score REAL NOT NULL
            );

            CREATE INDEX IF NOT EXISTS idx_signal_log_timestamp
                ON signal_log (timestamp);
            """
        )
        # Add vix_close column if it's missing — older DBs predate the column.
        # This lets regime_kpis() segment exits by VIX bucket without forcing
        # a destructive migration on existing instances.
        cols = {row[1] for row in self.db.conn.execute(
            "PRAGMA table_info(execution_events)"
        ).fetchall()}
        if "vix_close" not in cols:
            self.db.conn.execute(
                "ALTER TABLE execution_events ADD COLUMN vix_close REAL"
            )
        self.db.conn.commit()

    @staticmethod
    def _slippage_bps(side: str, expected: float, fill: float) -> float:
        """Adverse slippage in basis points (positive = worse than expected)."""
        if expected <= 0:
            return 0.0
        if side == "buy":
            return (fill - expected) / expected * 10_000.0
        # side == "sell"
        return (expected - fill) / expected * 10_000.0

    def record_entry(
        self,
        timestamp: datetime,
        symbol: str,
        side: str,
        expected_price: float,
        fill_price: float,
        qty: float,
        signal_score: float,
        reason: str = "signal",
    ) -> None:
        try:
            slip = self._slippage_bps(side, expected_price, fill_price)
            with self.db.write_lock:
                self.db.conn.execute(
                    "INSERT INTO execution_events "
                    "(timestamp, symbol, side, event_type, expected_price, fill_price, qty, "
                    " signal_score, slippage_bps, pnl_pct, reason) "
                    "VALUES (?, ?, ?, 'entry', ?, ?, ?, ?, ?, NULL, ?)",
                    (timestamp.isoformat(), symbol, side, float(expected_price),
                     float(fill_price), float(qty), float(signal_score), float(slip), reason),
                )
                self.db.conn.commit()
        except Exception as e:
            self._record_failure("record_entry", e)

    def record_exit(
        self,
        timestamp: datetime,
        symbol: str,
        side: str,
        expected_price: float,
        fill_price: float,
        qty: float,
        exit_reason: str,
        pnl_pct: float,
        vix_close: float | None = None,
    ) -> None:
        try:
            slip = self._slippage_bps(side, expected_price, fill_price)
            with self.db.write_lock:
                self.db.conn.execute(
                    "INSERT INTO execution_events "
                    "(timestamp, symbol, side, event_type, expected_price, fill_price, qty, "
                    " signal_score, slippage_bps, pnl_pct, reason, vix_close) "
                    "VALUES (?, ?, ?, 'exit', ?, ?, ?, NULL, ?, ?, ?, ?)",
                    (timestamp.isoformat(), symbol, side, float(expected_price),
                     float(fill_price), float(qty), float(slip), float(pnl_pct), exit_reason,
                     float(vix_close) if vix_close is not None else None),
                )
                self.db.conn.commit()
        except Exception as e:
            self._record_failure("record_exit", e)

    def record_signal(self, timestamp: datetime, score: float) -> None:
        try:
            with self.db.write_lock:
                self.db.conn.execute(
                    "INSERT INTO signal_log (timestamp, score) VALUES (?, ?)",
                    (timestamp.isoformat(), float(score)),
                )
                self.db.conn.commit()
        except Exception as e:
            self._record_failure("record_signal", e)

    def daily_summary(self, day: date | None = None) -> dict:
        target = day or date.today()
        start = datetime.combine(target, datetime.min.time()).isoformat()
        end = datetime.combine(target + timedelta(days=1), datetime.min.time()).isoformat()

        rows = self.db.conn.execute(
            "SELECT event_type, slippage_bps, pnl_pct "
            "FROM execution_events WHERE timestamp >= ? AND timestamp < ?",
            (start, end),
        ).fetchall()

        entry_slips = [r[1] for r in rows if r[0] == "entry"]
        exit_slips = [r[1] for r in rows if r[0] == "exit"]
        realized = [r[2] for r in rows if r[0] == "exit" and r[2] is not None]

        return {
            "day": target.isoformat(),
            "num_entries": len(entry_slips),
            "num_exits": len(exit_slips),
            "mean_entry_slippage_bps": statistics.fmean(entry_slips) if entry_slips else 0.0,
            "max_entry_slippage_bps": max(entry_slips) if entry_slips else 0.0,
            "mean_exit_slippage_bps": statistics.fmean(exit_slips) if exit_slips else 0.0,
            "max_exit_slippage_bps": max(exit_slips) if exit_slips else 0.0,
            "total_realized_pnl_pct": sum(realized) if realized else 0.0,
        }

    def weekly_summary(self, end_day: date | None = None) -> dict:
        """Aggregate the trailing 7 calendar days of execution events.

        Used by the weekly Discord summary. Same shape as ``daily_summary``
        but with a 7-day window so per-trade noise smooths out and the
        summary delivers actionable signal-vs-cost stats once per week
        instead of clogging the channel with one-trade-day reports.
        """
        target = end_day or date.today()
        start_dt = datetime.combine(target - timedelta(days=6), datetime.min.time())
        end_dt = datetime.combine(target + timedelta(days=1), datetime.min.time())

        rows = self.db.conn.execute(
            "SELECT event_type, slippage_bps, pnl_pct "
            "FROM execution_events WHERE timestamp >= ? AND timestamp < ?",
            (start_dt.isoformat(), end_dt.isoformat()),
        ).fetchall()

        entry_slips = [r[1] for r in rows if r[0] == "entry"]
        exit_slips = [r[1] for r in rows if r[0] == "exit"]
        realized = [r[2] for r in rows if r[0] == "exit" and r[2] is not None]

        return {
            "week_start": (target - timedelta(days=6)).isoformat(),
            "week_end": target.isoformat(),
            "num_entries": len(entry_slips),
            "num_exits": len(exit_slips),
            "mean_entry_slippage_bps": statistics.fmean(entry_slips) if entry_slips else 0.0,
            "max_entry_slippage_bps": max(entry_slips) if entry_slips else 0.0,
            "mean_exit_slippage_bps": statistics.fmean(exit_slips) if exit_slips else 0.0,
            "max_exit_slippage_bps": max(exit_slips) if exit_slips else 0.0,
            "total_realized_pnl_pct": sum(realized) if realized else 0.0,
        }

    def signal_distribution(self, n_days: int = 30) -> dict:
        cutoff = (datetime.now(timezone.utc) - timedelta(days=n_days)).isoformat()
        rows = self.db.conn.execute(
            "SELECT score FROM signal_log WHERE timestamp >= ?",
            (cutoff,),
        ).fetchall()
        scores = [r[0] for r in rows]

        if not scores:
            return {"n": 0, "mean": 0.0, "std": 0.0, "min": 0.0, "max": 0.0,
                    "p25": 0.0, "p50": 0.0, "p75": 0.0}

        sorted_scores = sorted(scores)
        return {
            "n": len(scores),
            "mean": statistics.fmean(scores),
            "std": statistics.pstdev(scores) if len(scores) > 1 else 0.0,
            "min": sorted_scores[0],
            "max": sorted_scores[-1],
            "p25": _quantile(sorted_scores, 0.25),
            "p50": _quantile(sorted_scores, 0.50),
            "p75": _quantile(sorted_scores, 0.75),
        }

    def stop_attribution(self, n_days: int = 30) -> dict[str, int]:
        """Counts of exit reasons over the trailing window.

        Lets the dashboard surface "trailing dominates" or "time stop is
        dragging" patterns. Empty dict when there have been no exits.
        """
        cutoff = (datetime.now(timezone.utc) - timedelta(days=n_days)).isoformat()
        rows = self.db.conn.execute(
            "SELECT reason, COUNT(*) FROM execution_events "
            "WHERE event_type = 'exit' AND timestamp >= ? "
            "GROUP BY reason",
            (cutoff,),
        ).fetchall()
        return {reason: count for reason, count in rows if reason}

    def regime_kpis(self, n_days: int = 30) -> dict[str, dict]:
        """Per-VIX-bucket expectancy / win-rate / count over the trailing window.

        Buckets: low (VIX<15), med (15-25), high (>25). Lets us see if edge
        concentrates in one regime — a strategy that only works in low vol
        won't survive a regime shift, and the bucketed view is the cheapest
        way to spot it before drawdown does.
        """
        cutoff = (datetime.now(timezone.utc) - timedelta(days=n_days)).isoformat()
        rows = self.db.conn.execute(
            "SELECT vix_close, pnl_pct FROM execution_events "
            "WHERE event_type = 'exit' AND timestamp >= ? "
            "AND vix_close IS NOT NULL AND pnl_pct IS NOT NULL",
            (cutoff,),
        ).fetchall()

        buckets: dict[str, list[float]] = {"low": [], "med": [], "high": []}
        for vix, pnl in rows:
            if vix < 15:
                buckets["low"].append(pnl)
            elif vix <= 25:
                buckets["med"].append(pnl)
            else:
                buckets["high"].append(pnl)

        return {
            name: {
                "n": len(pnls),
                "expectancy": statistics.fmean(pnls) if pnls else 0.0,
                "win_rate": (sum(1 for p in pnls if p > 0) / len(pnls)) if pnls else 0.0,
            }
            for name, pnls in buckets.items()
        }

    def rolling_kelly_stats(
        self, n_trades: int = 60, min_trades: int = 30,
    ) -> dict | None:
        """Compute win_rate / avg_win / avg_loss over the last ``n_trades`` exits.

        Feeds ``ExecutionEngine.update_sizing_stats`` so live Kelly sizing
        tracks realized edge instead of frozen training-time numbers.
        Returns ``None`` when not enough trades have closed yet (< min_trades),
        or when the window would zero out the sizer (no winners or no losers)
        — the caller should preserve the existing stats rather than freezing
        the bot at size=0.

        ``min_trades`` defaults to 30 because resizing Kelly off a 5-trade
        sample is dominated by noise; two big wins after start would push
        avg_win toward unrealistic numbers and lift Kelly to max_position_pct.
        """
        if n_trades <= 0:
            return None
        rows = self.db.conn.execute(
            "SELECT pnl_pct FROM execution_events "
            "WHERE event_type = 'exit' AND pnl_pct IS NOT NULL "
            "ORDER BY timestamp DESC LIMIT ?",
            (int(n_trades),),
        ).fetchall()
        if not rows or len(rows) < int(min_trades):
            return None

        pnls = [float(r[0]) for r in rows]
        winners = [p for p in pnls if p > 0]
        losers = [abs(p) for p in pnls if p <= 0]

        if not winners or not losers:
            return None

        return {
            "n": len(pnls),
            "win_rate": len(winners) / len(pnls),
            "avg_win": sum(winners) / len(winners),
            "avg_loss": sum(losers) / len(losers),
        }

    def backtest_divergence(
        self,
        backtest_mean: float | None = None,
        backtest_std: float | None = None,
        n_days: int = 30,
        baseline_path: str | None = "config/signal_baseline.json",
    ) -> dict:
        """Z-score how far live signal distribution has drifted from backtest.

        If `backtest_mean`/`backtest_std` are not provided, attempts to load them
        from `baseline_path`. Returns zeroed stats if neither source provides them.
        """
        if (backtest_mean is None or backtest_std is None) and baseline_path:
            from src.model.baseline import load_baseline
            baseline = load_baseline(baseline_path)
            if baseline is not None:
                backtest_mean = baseline["mean"] if backtest_mean is None else backtest_mean
                backtest_std = baseline["std"] if backtest_std is None else backtest_std

        bm = backtest_mean if backtest_mean is not None else 0.0
        bs = backtest_std if backtest_std is not None else 0.0
        live = self.signal_distribution(n_days=n_days)

        if live["n"] == 0 or bs <= 0:
            return {
                "live_n": live["n"],
                "live_mean": live["mean"],
                "live_std": live["std"],
                "backtest_mean": bm,
                "backtest_std": bs,
                "mean_z": 0.0,
                "std_ratio": 0.0,
            }
        # mean_z is a true hypothesis-test z-score: (live_mean - baseline_mean)
        # divided by the standard error of the live mean (baseline_std / sqrt(live_n)).
        # This is a proper 1-sample z-test of whether the live distribution mean
        # equals the training baseline mean. A threshold of 3.0 is now a genuine
        # 3-sigma test (type-I error ~0.3%), not a loose standardized difference.
        # With the old formula (dividing by baseline_std, not SE), the same
        # threshold was far too permissive for small live_n values.
        # NOTE: the drift_auto_pause_z threshold in settings.yaml (default 3.0) now
        # has different semantics. Review and consider increasing it if you expect
        # short live windows (n=30) where natural sampling noise can produce |z|>3.
        live_n = live["n"]
        se = bs / math.sqrt(live_n)
        return {
            "live_n": live_n,
            "live_mean": live["mean"],
            "live_std": live["std"],
            "backtest_mean": bm,
            "backtest_std": bs,
            "mean_z": (live["mean"] - bm) / se,
            "std_ratio": live["std"] / bs,
        }


def _quantile(sorted_values: list[float], q: float) -> float:
    if not sorted_values:
        return 0.0
    idx = q * (len(sorted_values) - 1)
    lo = int(idx)
    hi = min(lo + 1, len(sorted_values) - 1)
    frac = idx - lo
    return sorted_values[lo] * (1 - frac) + sorted_values[hi] * frac
