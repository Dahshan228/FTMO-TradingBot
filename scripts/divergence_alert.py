"""Daily divergence-alert wrapper.

Runs `src.risk.divergence_monitor.evaluate`, writes a JSON snapshot to
`data/divergence_snapshots/YYYY-MM-DD.json`, and posts a Discord webhook on
any breach. Idempotent. Chained at the end of `daily_snapshot.py` so a
single operator command runs both.

Manual invocation:
    python -m scripts.divergence_alert [--as-of YYYY-MM-DD] [--no-discord]
"""
from __future__ import annotations

import argparse
import json
import logging
import os
import sys
from dataclasses import asdict
from datetime import date
from pathlib import Path
from typing import Any

import requests

from src.config import load_config
from src.risk.divergence_monitor import (
    DivergenceConfig, DivergenceFinding, evaluate,
)

logger = logging.getLogger(__name__)


def _summarize(findings: list[DivergenceFinding]) -> dict:
    by_sev: dict[str, int] = {"alert": 0, "warn": 0, "ok": 0}
    for f in findings:
        by_sev[f.severity] += 1
    return by_sev


def _post_discord(webhook_url: str, findings: list[DivergenceFinding],
                  as_of: str) -> None:
    breaches = [f for f in findings if f.severity in ("alert", "warn")]
    if not breaches:
        return
    title = f"Divergence alert ({as_of}): {len(breaches)} rule(s) breached"
    lines = [
        f"**{f.severity.upper()}** [{f.rule}/{f.bot}] {f.message}"
        for f in breaches[:10]
    ]
    body = {
        "embeds": [{
            "title": title,
            "description": "\n".join(lines),
            "color": 0xFF8C00 if any(b.severity == "alert" for b in breaches)
                     else 0xFFFF00,
        }]
    }
    try:
        requests.post(webhook_url, json=body, timeout=5)
    except Exception as exc:
        logger.warning("Discord post failed: %s", exc)


def run(*, db_path: str, snapshot_dir: str, as_of: str,
        expected_yearly: dict[str, float],
        thresholds: dict[str, float], initial_equity: float,
        webhook_url: str | None,
        warmup_days: int = 0,
        daily_loss_pct: float = 0.05,
        mt5_mod: Any | None = None) -> list[DivergenceFinding]:
    cfg = DivergenceConfig(
        as_of=as_of,
        expected_yearly=expected_yearly,
        thresholds=thresholds,
        initial_equity=initial_equity,
        warmup_days=warmup_days,
        daily_loss_pct=daily_loss_pct,
    )
    findings = evaluate(db_path, cfg, mt5_mod=mt5_mod)

    Path(snapshot_dir).mkdir(parents=True, exist_ok=True)
    payload = {
        "date": as_of,
        "summary": _summarize(findings),
        "findings": [asdict(f) for f in findings],
    }
    snap_path = Path(snapshot_dir) / f"{as_of}.json"
    snap_path.write_text(json.dumps(payload, indent=2))

    if webhook_url:
        _post_discord(webhook_url, findings, as_of)
    return findings


_DEFAULT_THRESHOLDS = {
    "pnl_pace_min_pct": 50.0, "slippage_max_multiplier": 2.0,
    "swap_max_divergence_pct": 25.0,
    "trade_freq_min_pct": 50.0, "trade_freq_max_pct": 200.0,
    "floor_proximity_pp": 1.0,
}
# Fallback when settings.yaml omits divergence_alert.expected_yearly.
# Keep in sync with settings.yaml (canonical source: per-bot yearly table
# of `python -m scripts.combined_backtest`; refreshed 2026-06-10 with
# inner-kill stop modeling + 0.085%/day BTC swap).
_DEFAULT_EXPECTED_YEARLY = {"equity": 1715.0, "btc": 8868.0, "forex": 855.0}


def run_from_config(*, as_of: str | None = None,
                    use_discord: bool = True) -> dict | None:
    """Load settings.yaml and run one divergence evaluation.

    Shared by the operator CLI (``main``) and the equity bot's scheduled
    daily job so both honour the same ``divergence_alert`` config block and
    the ``enabled`` switch. Returns the severity summary, or ``None`` when
    disabled in settings.
    """
    as_of = as_of or date.today().isoformat()
    config = load_config()
    db_path = config["data"]["db_path"]
    da_cfg = (config.get("divergence_alert") or {})
    if not da_cfg.get("enabled", True):
        logger.info("divergence_alert disabled in settings.yaml; skipping.")
        return None
    snap_dir = da_cfg.get("snapshot_dir", "data/divergence_snapshots")
    initial_equity = float(da_cfg.get("initial_equity",
                                      config.get("initial_equity", 100_000.0)))
    thresholds = da_cfg.get("thresholds", dict(_DEFAULT_THRESHOLDS))
    expected_yearly = da_cfg.get("expected_yearly", dict(_DEFAULT_EXPECTED_YEARLY))
    warmup_days = int(da_cfg.get("warmup_days", 0))
    webhook_url = (os.environ.get("DISCORD_WEBHOOK_URL") if use_discord else None)

    findings = run(
        db_path=db_path, snapshot_dir=snap_dir, as_of=as_of,
        expected_yearly=expected_yearly, thresholds=thresholds,
        initial_equity=initial_equity, webhook_url=webhook_url,
        warmup_days=warmup_days,
        daily_loss_pct=float(
            config.get("broker", {}).get("mt5", {}).get("daily_loss_pct", 0.05)
        ),
    )
    summary = _summarize(findings)
    logger.info("Divergence run %s: %s", as_of, summary)
    return summary


def main() -> int:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    parser = argparse.ArgumentParser(description="Daily divergence alerter")
    parser.add_argument("--as-of", default=None)
    parser.add_argument("--no-discord", action="store_true")
    args = parser.parse_args()

    run_from_config(as_of=args.as_of, use_discord=not args.no_discord)
    return 0


if __name__ == "__main__":
    sys.exit(main())
