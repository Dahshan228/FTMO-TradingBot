#!/usr/bin/env python
"""Live operational health check for the running bots.

Usage:
    python -m scripts.health_check               # connect to MT5, run all checks
    python -m scripts.health_check --no-mt5      # DB-only checks
    python -m scripts.health_check --json        # machine-readable output
    python -m scripts.health_check --quiet       # only print FAILs and final status

Exit codes:
    0 = all PASS
    1 = at least one FAIL
    2 = at least one WARN, no FAIL

Run this each morning (or on-demand) to validate bot health before NYSE
open. On any FAIL, also sends a Discord alert (if DISCORD_WEBHOOK_URL is
set). Designed to graduate the demo run toward a paid FTMO challenge:
once you can run 7 consecutive daily health checks with all PASS and
no new bugs in code, the bot is ready.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path

# Color codes — fall back to plain on platforms that don't render ANSI
_USE_COLOR = sys.stdout.isatty() and os.environ.get("NO_COLOR") is None
GREEN = "\033[32m" if _USE_COLOR else ""
RED = "\033[31m" if _USE_COLOR else ""
YELLOW = "\033[33m" if _USE_COLOR else ""
BOLD = "\033[1m" if _USE_COLOR else ""
DIM = "\033[2m" if _USE_COLOR else ""
RESET = "\033[0m" if _USE_COLOR else ""

_STATUS_COLOR = {"PASS": GREEN, "WARN": YELLOW, "FAIL": RED}


def _connect_mt5(server_default: str = "OANDA-Demo-1"):
    """Best-effort MT5 attach; returns the module on success, None on failure."""
    try:
        import MetaTrader5 as mt5
    except ImportError:
        print(f"{RED}MetaTrader5 module not installed{RESET}", file=sys.stderr)
        return None

    acct = os.environ.get("FTMO_MT5_ACCOUNT")
    pwd = os.environ.get("FTMO_MT5_PASSWORD")
    server = os.environ.get("FTMO_MT5_SERVER", server_default)
    if not mt5.initialize():
        print(f"{RED}MT5 initialize failed: {mt5.last_error()}{RESET}", file=sys.stderr)
        return None
    if acct and pwd:
        if not mt5.login(int(acct), password=pwd, server=server):
            print(f"{RED}MT5 login failed: {mt5.last_error()}{RESET}", file=sys.stderr)
            return None
    return mt5


def _print_table(results, *, quiet: bool) -> None:
    """Print a categorized table. Quiet mode shows only WARN/FAIL."""
    by_category: dict[str, list] = {}
    for r in results:
        by_category.setdefault(r.category, []).append(r)
    for category, items in by_category.items():
        if quiet and not any(r.status in ("WARN", "FAIL") for r in items):
            continue
        print(f"\n{BOLD}{category}{RESET}")
        for r in items:
            if quiet and r.status == "PASS":
                continue
            color = _STATUS_COLOR.get(r.status, "")
            print(
                f"  {color}{r.status:4s}{RESET}  "
                f"{r.name:36s}  "
                f"{DIM}{r.detail}{RESET}"
            )


def _send_discord(results, *, status: str) -> None:
    """Send a summary Discord alert on FAIL."""
    if status != "FAIL":
        return
    url = os.environ.get("DISCORD_WEBHOOK_URL")
    if not url or url.startswith("https://discord.com/api/webhooks/PLACEHOLDER"):
        return
    fails = [r for r in results if r.status == "FAIL"]
    lines = [
        "**Health Check FAILED**",
        f"_{len(fails)} failing checks at {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M UTC')}_",
        "",
    ]
    for r in fails[:15]:  # cap to avoid 2000-char Discord limit
        lines.append(f"- `{r.category}/{r.name}`: {r.detail}")
    if len(fails) > 15:
        lines.append(f"_(... and {len(fails) - 15} more)_")
    payload = {"content": "\n".join(lines)}
    try:
        import urllib.request
        # Discord/Cloudflare WAF blocks the default Python-urllib User-Agent
        # (Cloudflare error 1010); requests-style UA passes. Without this
        # header, every health-check FAIL alert silently 403s.
        req = urllib.request.Request(
            url, data=json.dumps(payload).encode(),
            headers={
                "Content-Type": "application/json",
                "User-Agent": "FTMO-TradingBot/1.0 (FTMO health check)",
            },
        )
        urllib.request.urlopen(req, timeout=10).read()
    except Exception as exc:
        print(f"{YELLOW}Discord alert failed: {exc}{RESET}", file=sys.stderr)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--no-mt5", action="store_true",
        help="Skip MT5 queries; DB-only checks (faster but less complete)",
    )
    parser.add_argument(
        "--json", action="store_true",
        help="Emit JSON instead of human-readable table",
    )
    parser.add_argument(
        "--quiet", action="store_true",
        help="Only show non-PASS results in the human table",
    )
    parser.add_argument(
        "--no-discord", action="store_true",
        help="Don't send a Discord alert even on FAIL",
    )
    args = parser.parse_args()

    project_root = Path(__file__).resolve().parent.parent
    sys.path.insert(0, str(project_root))

    from src.config import load_config
    from src.data.database import Database
    from src.broker.health import HealthChecker, summarize, overall_status

    config = load_config()
    db_path = config.get("data", {}).get("db_path", "data/trading.db")
    db = Database(db_path)

    mt5_mod = None if args.no_mt5 else _connect_mt5()

    mt5_cfg = config.get("broker", {}).get("mt5", {})
    if "challenge_initial_balance" not in mt5_cfg:
        raise RuntimeError(
            "settings.yaml is missing broker.mt5.challenge_initial_balance — "
            "health_check refuses to run with an unverified FTMO floor."
        )
    risk_cfg = config.get("risk", {})
    if "combined_exposure_cap_pct" not in risk_cfg:
        raise RuntimeError(
            "settings.yaml is missing risk.combined_exposure_cap_pct — "
            "health_check refuses to run with an unverified exposure cap."
        )
    checker = HealthChecker(
        db=db,
        config=config,
        mt5_module=mt5_mod,
        project_root=project_root,
        initial_balance=float(mt5_cfg["challenge_initial_balance"]),
        daily_loss_pct=float(mt5_cfg.get("daily_loss_pct", 0.05)),
        combined_cap_pct=float(risk_cfg["combined_exposure_cap_pct"]),
    )
    results = checker.run_all()
    counts = summarize(results)
    status = overall_status(results)

    if args.json:
        print(json.dumps({
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "status": status,
            "counts": counts,
            "results": [
                {"category": r.category, "name": r.name, "status": r.status, "detail": r.detail}
                for r in results
            ],
        }, indent=2))
    else:
        print(f"{BOLD}=== FTMO Trading Bot Health Check ==={RESET}")
        print(f"Time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        if mt5_mod is None:
            print(f"{YELLOW}MT5: NOT CONNECTED (use without --no-mt5 for full check){RESET}")
        _print_table(results, quiet=args.quiet)
        color = _STATUS_COLOR.get(status, "")
        print(f"\n{BOLD}=== Result ==={RESET}")
        print(
            f"  PASS: {GREEN}{counts.get('PASS', 0)}{RESET}   "
            f"WARN: {YELLOW}{counts.get('WARN', 0)}{RESET}   "
            f"FAIL: {RED}{counts.get('FAIL', 0)}{RESET}"
        )
        print(f"  Status: {color}{BOLD}{status}{RESET}")

    if not args.no_discord:
        _send_discord(results, status=status)

    if mt5_mod is not None:
        try:
            mt5_mod.shutdown()
        except Exception:
            pass

    return {"PASS": 0, "WARN": 2, "FAIL": 1}.get(status, 1)


if __name__ == "__main__":
    sys.exit(main())
