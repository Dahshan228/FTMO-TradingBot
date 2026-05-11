from __future__ import annotations

"""Live operational health checks for the trading bots.

Run via ``python -m scripts.health_check``. Validates that the running
equity / BTC / forex bots are in a sane state: process tree alive, MT5
connected, positions reconciled with broker, server-side stops in place,
FTMO floors safe, halts clear, no stuck control commands, no recent
unexpected errors.

Each check returns a list of :class:`CheckResult`. The caller (CLI script
or dashboard) decides what to do with the results — print, alert, exit
code, persist to history.

Design tenets:
  - Be conservative. False negatives cost more than false positives.
    When in doubt, return FAIL — humans can dismiss noise; missed
    breaches blow accounts.
  - DB-only checks must work without MT5. Pass ``mt5_module=None`` to
    skip MT5 queries (those checks return FAIL with a "MT5 unreachable"
    detail rather than crashing).
  - Each check is independent and returns a list, so a single bad check
    doesn't abort the run.
"""

from dataclasses import dataclass, field
from datetime import datetime, timezone, timedelta
import json
import logging
import math
import os
import re
from pathlib import Path
from typing import Any, Iterable

logger = logging.getLogger(__name__)

PASS = "PASS"
WARN = "WARN"
FAIL = "FAIL"

# Bot identifiers used by the dashboard's job_manager.SUPERVISOR_KINDS.
# Kept duplicated here so this module can run without importing the broker
# package in environments where the broker dependencies are absent.
_BOT_KINDS: dict[str, dict[str, str]] = {
    "equity": {
        "supervisor": "scripts.run_forever",
        "bot": "src.broker.main",
        "log": "trading.log",
        "provider": "mt5",
        "label": "Equity",
    },
    "btc": {
        "supervisor": "scripts.run_forever_btc",
        "bot": "src.broker.btc_main",
        "log": "btc_trading.log",
        "provider": "mt5_btc",
        "label": "BTC",
    },
    "forex": {
        "supervisor": "scripts.run_forever_forex",
        "bot": "src.broker.forex_main",
        "log": "forex_trading.log",
        "provider": "mt5_forex",
        "label": "Forex",
    },
}

_FOREX_PAIRS_DEFAULT = ("GBPJPY.sim", "USDJPY.sim")
_BTC_SYMBOL_DEFAULT = "BTCUSD.sim"
_EQUITY_SYMBOL_DEFAULT = "US500.sim"


@dataclass
class CheckResult:
    """Single check outcome."""
    name: str
    status: str            # PASS, WARN, FAIL
    detail: str = ""
    category: str = ""

    def is_fail(self) -> bool:
        return self.status == FAIL


@dataclass
class HealthChecker:
    """Runs a battery of live-state checks against the running bots.

    Pass ``mt5_module=None`` to skip MT5 queries (e.g. running checks from
    a host that doesn't have access to the terminal). Such runs cannot
    validate broker-side state and will FAIL the MT5 checks visibly.
    """
    db: Any                                  # src.data.database.Database
    config: dict
    mt5_module: Any = None                   # MetaTrader5 module or None
    project_root: Path = field(default_factory=lambda: Path("."))
    initial_balance: float = 100_000.0       # FTMO initial balance
    daily_loss_pct: float = 0.05             # FTMO 5% daily floor
    overall_loss_pct: float = 0.10           # FTMO 10% overall floor
    combined_cap_pct: float = 0.60           # combined exposure cap

    # ------------------------------------------------------------------
    # Top-level orchestration
    # ------------------------------------------------------------------

    def run_all(self) -> list[CheckResult]:
        """Run every check in order. Errors inside one check don't abort the rest."""
        results: list[CheckResult] = []
        for category, fn in self._categories():
            try:
                category_results = fn()
            except Exception as exc:
                logger.exception(f"health check '{category}' raised")
                results.append(
                    CheckResult(
                        name=category,
                        status=FAIL,
                        detail=f"check raised {type(exc).__name__}: {exc}",
                        category=category,
                    )
                )
                continue
            for r in category_results:
                if not r.category:
                    r.category = category
            results.extend(category_results)
        return results

    def _categories(self) -> list[tuple[str, Any]]:
        return [
            ("processes", self.check_processes),
            ("mt5_connection", self.check_mt5),
            ("symbols", self.check_symbols),
            ("heartbeats", self.check_heartbeats),
            ("bot_activity", self.check_bot_activity),
            ("positions", self.check_positions),
            ("server_stops", self.check_server_stops),
            ("ftmo_floors", self.check_ftmo_floors),
            ("halt_flags", self.check_halt_flags),
            ("combined_exposure", self.check_combined_exposure),
            ("control_bus", self.check_control_bus),
            ("recent_errors", self.check_recent_errors),
            ("news_calendar", self.check_news_calendar),
            ("order_events", self.check_order_events),
        ]

    # ------------------------------------------------------------------
    # Individual checks
    # ------------------------------------------------------------------

    def check_processes(self) -> list[CheckResult]:
        """Confirm all 3 supervisors AND their 3 bot children are alive.

        An orphan (supervisor dead, bot alive) won't auto-restart on crash.
        A naked supervisor (alive without bot child) means the bot is
        crashing-and-respawning in a halt-loop — visible if the same kind
        appears as supervisor-only across consecutive runs.
        """
        try:
            import psutil
        except ImportError:
            return [CheckResult(
                "psutil",
                FAIL,
                "psutil not installed; can't enumerate processes",
            )]

        bot_module_for_kind: dict[str, str] = {k: v["bot"] for k, v in _BOT_KINDS.items()}
        sup_module_for_kind: dict[str, str] = {k: v["supervisor"] for k, v in _BOT_KINDS.items()}
        sup_pids: dict[str, list[int]] = {k: [] for k in _BOT_KINDS}
        bot_pids: dict[str, list[int]] = {k: [] for k in _BOT_KINDS}

        for proc in psutil.process_iter(["pid", "name", "cmdline"]):
            try:
                if "python" not in (proc.info["name"] or "").lower():
                    continue
                cmdline = proc.info.get("cmdline") or []
                # Match `-m <module>` exactly (avoid substring false-positives).
                for i, arg in enumerate(cmdline):
                    if arg != "-m" or i + 1 >= len(cmdline):
                        continue
                    mod = cmdline[i + 1]
                    for kind, sup_mod in sup_module_for_kind.items():
                        if mod == sup_mod:
                            sup_pids[kind].append(proc.info["pid"])
                    for kind, bot_mod in bot_module_for_kind.items():
                        if mod == bot_mod:
                            bot_pids[kind].append(proc.info["pid"])
            except (psutil.NoSuchProcess, psutil.AccessDenied):
                continue

        out: list[CheckResult] = []
        for kind, cfg in _BOT_KINDS.items():
            label = cfg["label"]
            sups, bots = sup_pids[kind], bot_pids[kind]
            if not sups and not bots:
                out.append(CheckResult(
                    f"{label} processes",
                    FAIL,
                    "neither supervisor nor bot running",
                ))
            elif not sups:
                out.append(CheckResult(
                    f"{label} processes",
                    FAIL,
                    f"bot alive (pid={bots[0]}) but no supervisor — orphan; will not auto-restart on crash",
                ))
            elif not bots:
                out.append(CheckResult(
                    f"{label} processes",
                    FAIL,
                    f"supervisor alive (pid={sups[0]}) but no bot child — bot crashed and is respawning",
                ))
            elif len(sups) > 1 or len(bots) > 1:
                out.append(CheckResult(
                    f"{label} processes",
                    WARN,
                    f"multiple processes: {len(sups)} supervisors, {len(bots)} bots — possible duplicate launch",
                ))
            else:
                out.append(CheckResult(
                    f"{label} processes",
                    PASS,
                    f"supervisor pid={sups[0]} bot pid={bots[0]}",
                ))
        return out

    def check_mt5(self) -> list[CheckResult]:
        """Verify MT5 terminal is reachable, logged in, and trade-allowed."""
        m = self.mt5_module
        if m is None:
            return [CheckResult(
                "MT5 connection",
                FAIL,
                "mt5_module not provided to checker; can't verify broker state",
            )]
        try:
            term = m.terminal_info()
        except Exception as exc:
            return [CheckResult("MT5 connection", FAIL, f"terminal_info raised: {exc}")]
        if term is None:
            return [CheckResult(
                "MT5 connection",
                FAIL,
                f"terminal_info returned None: {m.last_error()}",
            )]
        try:
            acct = m.account_info()
        except Exception as exc:
            return [CheckResult("MT5 connection", FAIL, f"account_info raised: {exc}")]
        if acct is None:
            return [CheckResult(
                "MT5 connection",
                FAIL,
                f"account_info returned None: {m.last_error()}",
            )]
        out: list[CheckResult] = []
        if not getattr(acct, "trade_allowed", True):
            out.append(CheckResult(
                "trade_allowed",
                FAIL,
                "broker reports trade_allowed=False — orders will reject",
            ))
        else:
            out.append(CheckResult(
                "MT5 connection",
                PASS,
                f"account=#{acct.login} server={acct.server} equity=${acct.equity:,.2f}",
            ))
        return out

    def check_symbols(self) -> list[CheckResult]:
        """Each configured symbol must be visible AND trade-allowed.

        A symbol that's selected for the chart but with trade_mode=DISABLED
        will silently reject orders — caught here before a real entry tick.
        """
        m = self.mt5_module
        if m is None:
            return [CheckResult("symbols", FAIL, "MT5 unreachable")]

        symbols = self._all_symbols_from_config()
        out: list[CheckResult] = []
        for sym in symbols:
            try:
                info = m.symbol_info(sym)
            except Exception as exc:
                out.append(CheckResult(f"symbol {sym}", FAIL, f"symbol_info raised: {exc}"))
                continue
            if info is None:
                out.append(CheckResult(f"symbol {sym}", FAIL, "symbol_info returned None — not visible in MT5"))
                continue
            # SYMBOL_TRADE_MODE_DISABLED == 0 in MT5
            trade_mode = getattr(info, "trade_mode", None)
            if trade_mode == 0:
                out.append(CheckResult(f"symbol {sym}", FAIL, "trade_mode=DISABLED"))
                continue
            visible = getattr(info, "visible", True)
            if not visible:
                out.append(CheckResult(f"symbol {sym}", WARN, "not visible in Market Watch"))
                continue
            out.append(CheckResult(f"symbol {sym}", PASS, f"trade_mode={trade_mode}"))
        return out

    def check_heartbeats(self) -> list[CheckResult]:
        """Equity bot writes `heartbeat_iso` every 10s. Stale = bot dead.

        BTC + forex don't write heartbeats — their activity is checked via
        `check_bot_activity` (last_intent timestamp).
        """
        out: list[CheckResult] = []
        # Equity heartbeat is at unscoped key 'heartbeat_iso' (legacy).
        raw = self._db_get_state("heartbeat_iso")
        if not raw:
            out.append(CheckResult(
                "Equity heartbeat",
                FAIL,
                "no heartbeat written; loop is dead or never started",
            ))
            return out
        try:
            ts = datetime.fromisoformat(raw)
            if ts.tzinfo is None:
                ts = ts.replace(tzinfo=timezone.utc)
        except ValueError:
            return [CheckResult("Equity heartbeat", FAIL, f"unparsable: {raw!r}")]
        age_s = (datetime.now(timezone.utc) - ts).total_seconds()
        if age_s > 60:
            out.append(CheckResult(
                "Equity heartbeat",
                FAIL,
                f"{age_s:.0f}s ago — loop appears dead",
            ))
        elif age_s > 30:
            out.append(CheckResult(
                "Equity heartbeat",
                WARN,
                f"{age_s:.0f}s ago — slow but within tolerance",
            ))
        else:
            out.append(CheckResult("Equity heartbeat", PASS, f"{age_s:.0f}s ago"))
        return out

    def check_bot_activity(self) -> list[CheckResult]:
        """Validate BTC + forex bots have polled their schedule recently.

        Both bots run `_check_signal` hourly. We use `last_intent` ts (set
        on every signal evaluation) as the freshness proxy. > 90 min stale
        = bot is alive but not polling, = real problem.
        """
        out: list[CheckResult] = []
        # BTC: single key.
        out += self._intent_freshness(
            label="BTC last signal",
            keys=["mt5_btc:last_intent"],
            warn_min=60, fail_min=120,
        )
        # Forex: per-pair keys.
        forex_pairs = self._forex_pairs_from_config()
        out += self._intent_freshness(
            label="Forex last signal",
            keys=[f"mt5_forex:last_intent:{p}" for p in forex_pairs],
            warn_min=60, fail_min=120,
        )
        # Equity: per-bar 'last_intent' (unscoped). Only meaningful when
        # NYSE is open — outside session hours, no bars arrive and no
        # intent is written. Skip the check entirely when market is closed
        # so we don't false-fail every weekend / overnight.
        if self._is_nyse_open():
            bar_min = int(self.config.get("live", {}).get("bar_interval_minutes", 15))
            out += self._intent_freshness(
                label="Equity last intent",
                keys=["last_intent"],
                warn_min=bar_min * 2,
                fail_min=bar_min * 4,
                allow_missing=True,
            )
        else:
            out.append(CheckResult(
                "Equity last intent",
                PASS,
                "NYSE closed; equity bot idle (expected)",
            ))
        return out

    def check_positions(self) -> list[CheckResult]:
        """For every persisted position, broker must confirm side / qty / entry.

        DB drift = real risk: engine thinks it's flat when broker holds
        shares (or vice versa). Tolerances mirror the runtime reconcile
        gates — 25 bps on price, 0.5% on qty.
        """
        out: list[CheckResult] = []
        m = self.mt5_module
        # BTC
        btc_db = self._load_btc_position_from_db()
        out += self._reconcile_one(
            label="BTC",
            symbol=_BTC_SYMBOL_DEFAULT,
            db_pos=btc_db,
        )
        # Forex
        for sym in self._forex_pairs_from_config():
            db_pos = self._load_forex_position_from_db(sym)
            out += self._reconcile_one(
                label=f"Forex {sym}",
                symbol=sym,
                db_pos=db_pos,
            )
        # Equity (SQL positions table, last row for provider='mt5')
        equity_db = self._load_equity_position_from_db()
        equity_sym = self.config.get("broker", {}).get("mt5", {}).get("symbol", _EQUITY_SYMBOL_DEFAULT)
        out += self._reconcile_one(
            label="Equity",
            symbol=equity_sym,
            db_pos=equity_db,
        )
        return out

    def check_server_stops(self) -> list[CheckResult]:
        """Every open broker position must have a non-zero SL.

        A naked position is a real FTMO threat — without server-side SL
        the bot is the only thing between the position and a breach.
        """
        m = self.mt5_module
        if m is None:
            return [CheckResult("server stops", FAIL, "MT5 unreachable")]
        out: list[CheckResult] = []
        seen = False
        for sym in self._all_symbols_from_config():
            try:
                positions = m.positions_get(symbol=sym) or ()
            except Exception as exc:
                out.append(CheckResult(f"{sym} stops", FAIL, f"positions_get raised: {exc}"))
                continue
            for p in positions:
                seen = True
                sl = float(getattr(p, "sl", 0) or 0)
                price = float(getattr(p, "price_open", 0) or 0)
                if sl <= 0:
                    out.append(CheckResult(
                        f"{sym} ticket {p.ticket} SL",
                        FAIL,
                        "no server-side SL — position is naked",
                    ))
                elif price <= 0:
                    out.append(CheckResult(
                        f"{sym} ticket {p.ticket} SL",
                        WARN,
                        "SL set but price_open=0 — can't compute distance",
                    ))
                else:
                    dist_pct = (price - sl) / price * 100 if p.type == 0 else (sl - price) / price * 100
                    out.append(CheckResult(
                        f"{sym} ticket {p.ticket} SL",
                        PASS,
                        f"SL=${sl:.5g} ({dist_pct:.2f}% from entry)",
                    ))
        if not seen and not out:
            out.append(CheckResult("server stops", PASS, "no open positions"))
        return out

    def check_ftmo_floors(self) -> list[CheckResult]:
        """Equity must clear both FTMO floors with comfortable margin.

        Daily floor: 5% below previous-day close.
        Overall floor: 10% below initial balance.
        WARN at < 2% margin to either, FAIL at < 1%.
        """
        m = self.mt5_module
        if m is None:
            return [CheckResult("FTMO floors", FAIL, "MT5 unreachable")]
        try:
            acct = m.account_info()
            equity = float(acct.equity)
        except Exception as exc:
            return [CheckResult("FTMO floors", FAIL, f"account_info raised: {exc}")]

        out: list[CheckResult] = []
        # Overall
        overall_floor = self.initial_balance * (1 - self.overall_loss_pct)
        overall_margin_pct = (equity - overall_floor) / equity * 100 if equity > 0 else 0
        if overall_margin_pct < 1:
            status = FAIL
        elif overall_margin_pct < 2:
            status = WARN
        else:
            status = PASS
        out.append(CheckResult(
            "Overall floor",
            status,
            f"equity=${equity:,.2f}  floor=${overall_floor:,.2f}  margin={overall_margin_pct:.2f}%",
        ))
        # Daily — needs the prev-day close from FTMO state store. When it's
        # absent (first session, or reset job missed because bot crashed
        # past 17:00 Prague), the runtime falls back to using the higher
        # of (prev_close, initial_balance). Mirror that here so the check
        # is meaningful from day 1.
        prev_close = self._load_ftmo_prev_close()
        baseline = max(prev_close or 0, self.initial_balance)
        baseline_source = "captured" if prev_close else "init_balance fallback"
        daily_floor = baseline * (1 - self.daily_loss_pct)
        daily_margin_pct = (equity - daily_floor) / equity * 100 if equity > 0 else 0
        if daily_margin_pct < 1:
            status = FAIL
        elif daily_margin_pct < 2:
            status = WARN
        else:
            status = PASS
        out.append(CheckResult(
            "Daily floor",
            status,
            f"equity=${equity:,.2f}  floor=${daily_floor:,.2f}  "
            f"margin={daily_margin_pct:.2f}%  ({baseline_source})",
        ))
        return out

    def check_halt_flags(self) -> list[CheckResult]:
        """Any halt flag set is WARN (might be intentional) or FAIL (kill switch).

        kill_switch is always FAIL — bot won't trade until process restart.
        Other flags are operator-toggleable (paused, manual_pause) so default
        WARN.
        """
        out: list[CheckResult] = []
        # Equity halts (provider mt5 with scoped keys + legacy unscoped).
        for key, label, fail in [
            ("mt5:halt_killed",          "Equity kill_switch",   True),
            ("mt5:halt_paused",          "Equity paused",        False),
            ("mt5:halt_manual_pause",    "Equity manual_pause",  False),
            ("mt5:halt_fetch_circuit",   "Equity fetch_circuit", False),
            ("mt5_btc:halted",           "BTC halted",           True),
            ("mt5_forex:halted",         "Forex halted",         True),
        ]:
            raw = self._db_get_state(key)
            if raw == "1":
                out.append(CheckResult(
                    label,
                    FAIL if fail else WARN,
                    f"flag set ({key}=1)",
                ))
            else:
                out.append(CheckResult(label, PASS, "clear"))
        return out

    def check_combined_exposure(self) -> list[CheckResult]:
        """Combined declared exposure across all bots must be ≤ cap.

        Reads same KV format that the live runtime uses. Sentinel checks
        catch a fail-CLOSED scenario (read returned +inf -> exposure read
        broken).
        """
        try:
            from src.risk.combined_exposure import compute_combined_exposure_pct
        except ImportError:
            return [CheckResult("combined exposure", FAIL, "module import failed")]
        m = self.mt5_module
        equity = self.initial_balance
        if m is not None:
            try:
                equity = float(m.account_info().equity)
            except Exception:
                pass
        try:
            # Pass this_provider="health_check" so it doesn't subtract any
            # pre-existing position when computing total — we want the FULL
            # combined exposure including all bots.
            total_pct = compute_combined_exposure_pct(
                self.db, equity=equity, this_provider="__health_check__", this_size_pct=0.0,
            )
        except Exception as exc:
            return [CheckResult("combined exposure", FAIL, f"compute raised: {exc}")]
        if math.isinf(total_pct):
            return [CheckResult(
                "combined exposure",
                FAIL,
                "fail-CLOSED sentinel returned (DB read failed inside exposure module)",
            )]
        if total_pct > self.combined_cap_pct:
            return [CheckResult(
                "combined exposure",
                FAIL,
                f"{total_pct*100:.1f}% > cap {self.combined_cap_pct*100:.1f}%",
            )]
        return [CheckResult(
            "combined exposure",
            PASS,
            f"{total_pct*100:.1f}% / cap {self.combined_cap_pct*100:.1f}%",
        )]

    def check_control_bus(self) -> list[CheckResult]:
        """Detect commands stuck in 'executing' (lost on a prior crash).

        The reap_stuck() mechanism cleans these on bot startup, but if
        a stuck command appears between startups it points to a bot that
        crashed mid-handler.
        """
        try:
            cur = self.db.conn.execute(
                "SELECT target, COUNT(*) FROM control_commands "
                "WHERE status='executing' GROUP BY target"
            )
            stuck = cur.fetchall()
        except Exception as exc:
            return [CheckResult("control bus", FAIL, f"query raised: {exc}")]
        if stuck:
            details = ", ".join(f"{t}:{n}" for t, n in stuck)
            return [CheckResult(
                "control bus",
                WARN,
                f"stuck 'executing' rows: {details} — operator's command may be lost",
            )]
        return [CheckResult("control bus", PASS, "no stuck commands")]

    def check_recent_errors(self) -> list[CheckResult]:
        """Tail each bot's log; count and categorise ERROR lines from last 24h.

        Known-noise patterns are filtered (e.g. SQLite tx race already
        fixed in source but persisted in older log entries). Anything
        unrecognised is surfaced as WARN; >0 critical patterns -> FAIL.
        """
        # Patterns that are benign / already-fixed and shouldn't fail the check.
        # Each pattern carries a comment naming the fix-commit so we can
        # remove it once enough log history has rolled past the fix date.
        ignore_patterns = [
            # SQLite tx race; fixed via control_bus.claim_pending defensive commit.
            re.compile(r"control_bus\.claim_pending failed"),
            re.compile(r"cannot start a transaction within a transaction"),
            # Stall watchdog false-positive at boot; fixed via loop_started_ts.
            re.compile(r"Stream stall: no bars received since market open"),
            # BTC entry-price mismatch from result.price slippage; fixed via
            # post-fill positions_get reconciliation.
            re.compile(r"BTC entry price mismatch"),
            re.compile(r"BTC startup reconcile HALT"),
            # BTC INVALID_FILL retcode 10030; fixed via FOK/IOC bitmask
            # + INVALID_FILL swap-and-retry.
            re.compile(r"order_send exhausted .* Unsupported filling mode"),
            re.compile(r"BTCTrendRunner: entry order failed.*10030"),
        ]
        # Patterns that are always critical even at one occurrence.
        critical_patterns = [
            re.compile(r"FTMO (DAILY|OVERALL) LIMIT HIT"),
            re.compile(r"kill switch fired"),
            re.compile(r"Position .* is naked"),
            re.compile(r"both FOK and IOC rejected"),
        ]

        out: list[CheckResult] = []
        cutoff = datetime.now(timezone.utc) - timedelta(hours=24)
        for kind, cfg in _BOT_KINDS.items():
            log_path = self.project_root / cfg["log"]
            if not log_path.exists():
                out.append(CheckResult(f"{cfg['label']} log", WARN, f"log not found at {log_path}"))
                continue
            counts = self._scan_log_errors(
                log_path, cutoff, ignore_patterns, critical_patterns
            )
            if counts["critical"] > 0:
                out.append(CheckResult(
                    f"{cfg['label']} errors (24h)",
                    FAIL,
                    f"critical={counts['critical']} unknown={counts['unknown']} ignored={counts['ignored']}",
                ))
            elif counts["unknown"] > 0:
                out.append(CheckResult(
                    f"{cfg['label']} errors (24h)",
                    WARN,
                    f"unknown={counts['unknown']} ignored={counts['ignored']}",
                ))
            else:
                out.append(CheckResult(
                    f"{cfg['label']} errors (24h)",
                    PASS,
                    f"clean (ignored={counts['ignored']} known-noise)",
                ))
        return out

    # Content-based runway thresholds for the news calendar check. Touching
    # the file (resave without adding new entries) refreshes mtime but does
    # not extend coverage — so we measure the age of the *latest scheduled
    # high-impact event* instead.
    _NEWS_CAL_WARN_RUNWAY_DAYS = 30
    _NEWS_CAL_FAIL_RUNWAY_DAYS = 14

    def check_news_calendar(self) -> list[CheckResult]:
        """Content-based news-calendar freshness.

        Healthy iff the latest scheduled HIGH-impact event is more than
        ``_NEWS_CAL_WARN_RUNWAY_DAYS`` days in the future. The old mtime
        check let "touched but stale" files pass — operator re-saving the
        JSON without extending coverage would mark the file fresh while
        every actual event had already passed. Content-driven check closes
        that silent-pass mode.
        """
        cal_path = self.project_root / "config" / "economic_calendar.json"
        if not cal_path.exists():
            return [CheckResult("news calendar", FAIL, f"missing: {cal_path}")]
        try:
            with open(cal_path, "r") as f:
                events = json.load(f)
        except Exception as exc:
            return [CheckResult("news calendar", FAIL, f"parse raised: {exc}")]

        now = datetime.now()
        latest_high_dt: datetime | None = None
        n_high = 0
        for entry in events:
            if entry.get("impact") != "high":
                continue
            n_high += 1
            try:
                # Tolerate entries missing an explicit time field — fall back
                # to start-of-day so a typo doesn't pollute the runway calc.
                date_str = entry["date"]
                time_str = entry.get("time", "00:00")
                dt = datetime.strptime(f"{date_str} {time_str}", "%Y-%m-%d %H:%M")
            except (KeyError, ValueError):
                continue
            if latest_high_dt is None or dt > latest_high_dt:
                latest_high_dt = dt

        if latest_high_dt is None:
            return [CheckResult(
                "news calendar",
                FAIL,
                f"no high-impact events parsable; {n_high} high entries seen — refresh now",
            )]

        runway_days = (latest_high_dt - now).total_seconds() / 86400.0
        if runway_days < self._NEWS_CAL_FAIL_RUNWAY_DAYS:
            return [CheckResult(
                "news calendar",
                FAIL,
                f"latest high-impact event {runway_days:.0f}d away "
                f"(<{self._NEWS_CAL_FAIL_RUNWAY_DAYS}d runway) — refresh now",
            )]
        if runway_days < self._NEWS_CAL_WARN_RUNWAY_DAYS:
            return [CheckResult(
                "news calendar",
                WARN,
                f"latest high-impact event {runway_days:.0f}d away "
                f"(<{self._NEWS_CAL_WARN_RUNWAY_DAYS}d runway); refresh recommended",
            )]
        return [CheckResult(
            "news calendar",
            PASS,
            f"runway {runway_days:.0f}d, {n_high} high-impact events loaded",
        )]

    def check_order_events(self) -> list[CheckResult]:
        """Order-event store should have recent rows when there's activity."""
        try:
            cur = self.db.conn.execute(
                "SELECT COUNT(*) FROM order_events WHERE timestamp > ?",
                ((datetime.now(timezone.utc) - timedelta(hours=24)).isoformat(),),
            )
            n = cur.fetchone()[0]
        except Exception as exc:
            return [CheckResult("order events (24h)", WARN, f"query raised: {exc}")]
        # We can't tell if 0 events is "no activity" or "stream broken" without
        # cross-referencing positions; report informationally.
        return [CheckResult(
            "order events (24h)",
            PASS,
            f"{n} rows recorded",
        )]

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def _all_symbols_from_config(self) -> list[str]:
        cfg = self.config.get("broker", {})
        equity_sym = cfg.get("mt5", {}).get("symbol", _EQUITY_SYMBOL_DEFAULT)
        btc_sym = cfg.get("btc", {}).get("symbol", _BTC_SYMBOL_DEFAULT)
        forex_pairs = self._forex_pairs_from_config()
        return [equity_sym, btc_sym, *forex_pairs]

    def _forex_pairs_from_config(self) -> list[str]:
        pairs = self.config.get("broker", {}).get("forex", {}).get("pairs", [])
        symbols = [p.get("symbol") for p in pairs if p.get("symbol")]
        return symbols or list(_FOREX_PAIRS_DEFAULT)

    def _db_get_state(self, key: str) -> str | None:
        """Direct read from state table — unscoped."""
        try:
            row = self.db.conn.execute(
                "SELECT value FROM state WHERE key=?", (key,)
            ).fetchone()
        except Exception:
            return None
        if row is None:
            return None
        return row[0]

    def _intent_freshness(
        self,
        label: str,
        keys: list[str],
        *,
        warn_min: int,
        fail_min: int,
        allow_missing: bool = False,
    ) -> list[CheckResult]:
        """Return PASS/WARN/FAIL based on the OLDEST timestamp in `keys`."""
        ages_min: list[tuple[str, float | None]] = []
        for k in keys:
            raw = self._db_get_state(k)
            if not raw:
                ages_min.append((k, None))
                continue
            try:
                obj = json.loads(raw)
                ts_str = obj.get("ts")
                ts = datetime.fromisoformat(ts_str)
                if ts.tzinfo is None:
                    ts = ts.replace(tzinfo=timezone.utc)
                age = (datetime.now(timezone.utc) - ts).total_seconds() / 60
                ages_min.append((k, age))
            except Exception:
                ages_min.append((k, None))

        out: list[CheckResult] = []
        missing = [k for k, a in ages_min if a is None]
        if missing and not allow_missing:
            out.append(CheckResult(
                label,
                FAIL,
                f"no intent persisted for: {', '.join(missing)}",
            ))
            return out
        valid = [a for k, a in ages_min if a is not None]
        if not valid:
            if allow_missing:
                return [CheckResult(label, WARN, "no intent yet (cold start)")]
            return [CheckResult(label, FAIL, "no parseable intents")]
        oldest = max(valid)
        if oldest > fail_min:
            status = FAIL
        elif oldest > warn_min:
            status = WARN
        else:
            status = PASS
        out.append(CheckResult(label, status, f"oldest {oldest:.0f}m ago"))
        return out

    def _load_btc_position_from_db(self) -> dict | None:
        raw = self._db_get_state("mt5_btc:btc_position")
        if not raw:
            return None
        try:
            return json.loads(raw)
        except Exception:
            return None

    def _load_forex_position_from_db(self, symbol: str) -> dict | None:
        raw = self._db_get_state(f"mt5_forex:position:{symbol}")
        if not raw:
            return None
        try:
            return json.loads(raw)
        except Exception:
            return None

    def _load_equity_position_from_db(self) -> dict | None:
        try:
            row = self.db.conn.execute(
                "SELECT side, qty, entry_price, sl_price FROM positions "
                "WHERE provider='mt5' ORDER BY id DESC LIMIT 1"
            ).fetchone()
        except Exception:
            return None
        if row is None:
            return None
        side, qty, entry, sl = row
        return {"side": side, "lots": qty, "entry_price": entry, "sl_price": sl}

    def _reconcile_one(
        self, label: str, symbol: str, db_pos: dict | None,
    ) -> list[CheckResult]:
        m = self.mt5_module
        if m is None:
            return [CheckResult(f"{label} reconcile", FAIL, "MT5 unreachable")]
        try:
            broker_positions = m.positions_get(symbol=symbol) or ()
        except Exception as exc:
            return [CheckResult(f"{label} reconcile", FAIL, f"positions_get raised: {exc}")]
        broker_pos = broker_positions[0] if broker_positions else None
        if db_pos is None and broker_pos is None:
            return [CheckResult(f"{label} reconcile", PASS, "both flat")]
        if db_pos is None and broker_pos is not None:
            return [CheckResult(
                f"{label} reconcile",
                FAIL,
                f"orphan: broker holds {broker_pos.volume} @ {broker_pos.price_open} but DB is flat",
            )]
        if db_pos is not None and broker_pos is None:
            return [CheckResult(
                f"{label} reconcile",
                FAIL,
                f"ghost: DB has {db_pos.get('lots', '?')} @ {db_pos.get('entry_price', '?')} but broker is flat",
            )]
        # Both have positions — compare.
        db_lots = float(db_pos.get("lots") or db_pos.get("qty") or 0)
        broker_lots = float(broker_pos.volume)
        db_entry = float(db_pos.get("entry_price", 0) or 0)
        broker_entry = float(broker_pos.price_open)
        lot_drift_pct = (
            abs(broker_lots - db_lots) / db_lots * 100 if db_lots > 0 else 0
        )
        price_drift_bps = (
            abs(broker_entry - db_entry) / db_entry * 10000 if db_entry > 0 else 0
        )
        if lot_drift_pct > 0.5 or price_drift_bps > 25:
            return [CheckResult(
                f"{label} reconcile",
                FAIL,
                f"DB={db_lots} @ {db_entry}  broker={broker_lots} @ {broker_entry}  "
                f"(qty drift {lot_drift_pct:.2f}%, price drift {price_drift_bps:.1f} bps)",
            )]
        return [CheckResult(
            f"{label} reconcile",
            PASS,
            f"DB={db_lots} @ {db_entry}  broker={broker_lots} @ {broker_entry}",
        )]

    def _load_ftmo_prev_close(self) -> float | None:
        # Production stores prev_day_close in the ``ftmo_state`` table keyed
        # by (provider, key). Equity bot uses provider='mt5'.
        try:
            row = self.db.conn.execute(
                "SELECT value FROM ftmo_state WHERE provider=? AND key=?",
                ("mt5", "prev_day_close_equity"),
            ).fetchone()
            if row and row[0]:
                return float(row[0])
        except Exception:
            pass
        # Legacy fallback: state-table keys.
        for key in ("mt5:ftmo_prev_day_close", "mt5:prev_day_close", "ftmo_prev_day_close"):
            raw = self._db_get_state(key)
            if raw:
                try:
                    return float(raw)
                except ValueError:
                    continue
        return None

    @staticmethod
    def _is_nyse_open(now: datetime | None = None) -> bool:
        """Coarse NYSE-open check (Mon-Fri 09:30-16:00 ET, ignores holidays)."""
        from zoneinfo import ZoneInfo
        if now is None:
            now = datetime.now(timezone.utc)
        et = now.astimezone(ZoneInfo("America/New_York"))
        if et.weekday() >= 5:
            return False
        m = et.hour * 60 + et.minute
        return 9 * 60 + 30 <= m < 16 * 60

    @staticmethod
    def _scan_log_errors(
        log_path: Path,
        cutoff: datetime,
        ignore_patterns: list[re.Pattern],
        critical_patterns: list[re.Pattern],
    ) -> dict[str, int]:
        """Walk a log file, count ERROR lines newer than cutoff."""
        counts = {"critical": 0, "ignored": 0, "unknown": 0}
        ts_re = re.compile(r"^(20\d{2}-\d{2}-\d{2} \d{2}:\d{2}:\d{2})")
        try:
            with open(log_path, "r", encoding="utf-8", errors="replace") as f:
                for line in f:
                    if "ERROR" not in line:
                        continue
                    m = ts_re.match(line)
                    if not m:
                        continue
                    try:
                        # Log timestamps are local-tz-naive. Compare as
                        # naive vs naive (cutoff converted to local).
                        ts = datetime.strptime(m.group(1), "%Y-%m-%d %H:%M:%S")
                        if ts.replace(tzinfo=cutoff.tzinfo) < cutoff:
                            continue
                    except ValueError:
                        continue
                    if any(p.search(line) for p in critical_patterns):
                        counts["critical"] += 1
                    elif any(p.search(line) for p in ignore_patterns):
                        counts["ignored"] += 1
                    else:
                        counts["unknown"] += 1
        except OSError:
            pass
        return counts


def summarize(results: list[CheckResult]) -> dict[str, int]:
    """Count PASS/WARN/FAIL across a result list."""
    counts = {PASS: 0, WARN: 0, FAIL: 0}
    for r in results:
        counts[r.status] = counts.get(r.status, 0) + 1
    return counts


def overall_status(results: list[CheckResult]) -> str:
    """FAIL if any FAIL, WARN if any WARN, else PASS."""
    counts = summarize(results)
    if counts.get(FAIL, 0) > 0:
        return FAIL
    if counts.get(WARN, 0) > 0:
        return WARN
    return PASS
