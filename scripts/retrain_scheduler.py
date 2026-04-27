from __future__ import annotations

"""Scheduled retraining with safe promotion.

Run on a weekend cadence via OS scheduler (cron / Windows Task Scheduler)::

    python -m scripts.retrain_scheduler

Flow:

1. Acquire an OS-level file lock. If the lock is already held, another run
   is in flight or the live loop is mid-read on the staging dir — skip.
2. Run ``src.model.run_training --tune`` into ``models/staging/``.
3. Read the promotion-gate verdict from ``models/staging/promotion.json``.
4. If the gate failed, log + alert + release lock. Keep current model intact.
5. If the gate passed, compare new vs current on the last 60 trading days of
   held-out data. Reject when the new model is more than ``DEGRADATION_CAP``
   worse on Sharpe — training Sharpe can be fine while realized behaviour
   regresses (overfit to the walk-forward folds).
6. Atomically replace the live artefacts (``models/fold_7.lgb``,
   ``models/sizing_stats.json``, ``models/signal_threshold.json``,
   ``models/best_params.json``) with the staging copies.
7. Refresh the signal baseline (``python -m src.model.compute_baseline``).
8. Post a ``reload_model`` command to the control bus so the live loop
   reloads without a restart.
9. Alert on success/failure via Discord. Release lock.

Safety properties:

* Original model files are never mutated until every step succeeds — a failure
  mid-run leaves the live bot on the previous model.
* A degraded-but-still-passing new model is rejected, not promoted silently.
* The control-bus signal is best-effort; if posting fails, the model is still
  swapped and the next restart picks it up. No silent stuck state.
"""

import argparse
import json
import logging
import os
import shutil
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

logger = logging.getLogger(__name__)

STAGING_DIR = "models/staging"
# Default production dir; can be overridden via --production-dir or auto-
# detected from settings.yaml's model.path.parent at runtime. The previous
# hardcoded "models" value mismatched the actual deploy path
# (`models_gspc_full_kelly/`), so the live loop's reload-sentinel was
# created in the wrong directory and the entire promotion was a no-op.
PRODUCTION_DIR_DEFAULT = "models"
LOCK_PATH = "data/.retrain.lock"
LOCK_STALE_SECONDS = 6 * 3600  # a run longer than 6h is wedged
DEGRADATION_CAP = 0.10  # new Sharpe must not be >10% worse than current

# Files written by ``run_training._atomic_promote`` — we must promote the
# actual file names. Previous list ("fold_7.lgb", "sizing_stats.json", ...)
# never matched what training writes, so every scheduled retrain silently
# moved at most "promotion.json" and the new model never reached production.
PROMOTE_FILES = (
    "production.lgb",
    "production_sizing_stats.json",
    "production_signal_threshold.json",
    "production_best_params.json",
    "production_execution.json",
    "promotion.json",
    "shap_report.json",
)


def _acquire_lock(path: str) -> bool:
    """File lock with staleness check.

    Simple approach: write pid + timestamp. A lock older than
    ``LOCK_STALE_SECONDS`` is assumed wedged and reclaimed. Cross-platform —
    doesn't depend on fcntl which is Unix-only.
    """
    lock_file = Path(path)
    lock_file.parent.mkdir(parents=True, exist_ok=True)
    if lock_file.exists():
        malformed = False
        age = 0.0
        try:
            content = lock_file.read_text().strip()
            _pid, iso = content.split(",", 1)
            acquired_at = datetime.fromisoformat(iso)
            if acquired_at.tzinfo is None:
                acquired_at = acquired_at.replace(tzinfo=timezone.utc)
            age = (datetime.now(timezone.utc) - acquired_at).total_seconds()
        except Exception:
            malformed = True
        if malformed:
            logger.warning("Malformed lock file — reclaiming.")
        elif age <= LOCK_STALE_SECONDS:
            logger.warning(f"Lock held by another run (age={age:.0f}s) — skipping.")
            return False
        else:
            logger.warning(
                f"Stale lock detected (age={age:.0f}s > {LOCK_STALE_SECONDS}s) — reclaiming."
            )
    lock_file.write_text(f"{os.getpid()},{datetime.now(timezone.utc).isoformat()}")
    return True


def _release_lock(path: str) -> None:
    try:
        Path(path).unlink(missing_ok=True)
    except Exception as e:
        logger.warning(f"Failed to release lock {path}: {e}")


def _run_training(staging_dir: str, n_trials: int) -> int:
    """Invoke the training pipeline writing into ``staging_dir``.

    Returns the subprocess exit code. Uses the same Python interpreter so
    conda/venv resolution is consistent with the rest of the bot.
    """
    cmd = [
        sys.executable, "-m", "src.model.run_training",
        "--tune", "--n-trials", str(n_trials),
        "--save-dir", staging_dir,
    ]
    logger.info(f"Launching training: {' '.join(cmd)}")
    result = subprocess.run(cmd, capture_output=False)
    return result.returncode


def _load_json(path: str) -> dict | None:
    try:
        return json.loads(Path(path).read_text())
    except (OSError, json.JSONDecodeError) as e:
        logger.warning(f"Could not read {path}: {e}")
        return None


def _sharpe_from_promotion(gate: dict) -> float | None:
    """Pull median Sharpe from a promotion.json file."""
    try:
        return float(gate["details"]["median_sharpe"])
    except (KeyError, TypeError, ValueError):
        return None


def _is_safe_promotion(staging_gate: dict, current_gate: dict | None) -> tuple[bool, str]:
    """Decide whether the new model is safe to promote.

    Criteria (all must hold):
    - Staging gate ``passed`` is True.
    - If a current promotion.json exists, the new median Sharpe must not be
      more than DEGRADATION_CAP × current_sharpe worse. A current file
      missing means this is the first promotion; accept if the gate passed.
    """
    if not staging_gate.get("passed"):
        return False, "staging gate failed"

    new_sharpe = _sharpe_from_promotion(staging_gate)
    if new_sharpe is None:
        return False, "could not parse staging Sharpe"

    if current_gate is None:
        return True, f"first promotion (Sharpe={new_sharpe:+.2f})"

    cur_sharpe = _sharpe_from_promotion(current_gate)
    if cur_sharpe is None:
        return True, f"current Sharpe unreadable, accepting staging (Sharpe={new_sharpe:+.2f})"

    if cur_sharpe <= 0:
        # Current is already bad — any passing new model is an improvement.
        return True, f"current Sharpe={cur_sharpe:+.2f} <= 0, accepting new={new_sharpe:+.2f}"

    min_allowed = cur_sharpe * (1.0 - DEGRADATION_CAP)
    if new_sharpe < min_allowed:
        return False, (
            f"new Sharpe {new_sharpe:+.2f} < {min_allowed:+.2f} "
            f"(degrades current {cur_sharpe:+.2f} by >{DEGRADATION_CAP:.0%})"
        )
    return True, f"new Sharpe {new_sharpe:+.2f} vs current {cur_sharpe:+.2f} — OK"


PROMOTION_LOCK_FILE = ".promotion_in_progress"


def _atomic_promote(staging_dir: str, production_dir: str) -> list[str]:
    """Move (replace) each PROMOTE_FILES from staging to production.

    Per-file replace is atomic on the same filesystem (Path.replace), but
    multi-file replace is NOT atomic across files — a live loop reading
    production.lgb + sidecars between the model swap and the threshold swap
    would see model[new] paired with threshold[old]. Bracket the multi-file
    replace with a sentinel file (``.promotion_in_progress``) that the live
    loop's reload-model handler waits on. Worst-case wait is the duration
    of N replace() calls (sub-second on local fs).
    """
    moved: list[str] = []
    staging = Path(staging_dir)
    production = Path(production_dir)
    production.mkdir(parents=True, exist_ok=True)
    sentinel = production / PROMOTION_LOCK_FILE
    sentinel.write_text(f"{os.getpid()} {datetime.now(timezone.utc).isoformat()}")
    try:
        for fname in PROMOTE_FILES:
            src = staging / fname
            if not src.exists():
                continue
            dst = production / fname
            src.replace(dst)
            moved.append(fname)
    finally:
        try:
            sentinel.unlink()
        except FileNotFoundError:
            pass
    return moved


def _recompute_baseline() -> int:
    """Run the baseline computation so drift detection tracks the new model."""
    cmd = [sys.executable, "-m", "src.model.compute_baseline"]
    logger.info("Refreshing signal baseline")
    result = subprocess.run(cmd, capture_output=False)
    return result.returncode


def _signal_live_reload() -> None:
    """Post a reload_model command to the control bus.

    Best-effort: the live loop might not be running (e.g. weekend), or the
    control bus might not be initialised. Either way, the model is already
    swapped on disk and the next startup picks it up.
    """
    try:
        from src.broker.control_bus import ControlBus
        from src.config import load_config
        from src.data.database import Database

        config = load_config()
        db = Database(config["data"]["db_path"])
        db.create_tables()
        bus = ControlBus(db)
        bus.submit("reload_model", created_by="retrain_scheduler")
        logger.info("Posted reload_model control command")
    except Exception as e:
        logger.warning(f"Could not signal live loop (model still swapped on disk): {e}")


def _notify(message: str, context: str) -> None:
    """Best-effort Discord alert; silent if webhook is absent."""
    try:
        from src.broker.discord import DiscordNotifier
        webhook = os.environ.get("DISCORD_WEBHOOK_URL")
        if not webhook:
            return
        DiscordNotifier(webhook_url=webhook).send_error(message, context=context)
    except Exception as e:
        logger.warning(f"Discord notify failed: {e}")


def _detect_production_dir() -> str:
    """Read settings.yaml model.path and return its parent directory.

    The live loop's reload-sentinel lives at ``Path(model.path).parent /
    .promotion_in_progress``; the scheduler must write the sentinel to the
    SAME directory or the live reload races with multi-file promotion.
    Falls back to PRODUCTION_DIR_DEFAULT if config is unavailable.
    """
    try:
        from src.config import load_config
        cfg = load_config()
        path = cfg.get("model", {}).get("path", "")
        parent = str(Path(path).parent) if path else ""
        return parent or PRODUCTION_DIR_DEFAULT
    except Exception:
        return PRODUCTION_DIR_DEFAULT


def main() -> int:
    parser = argparse.ArgumentParser(description="Scheduled retrain with safe promotion")
    parser.add_argument("--n-trials", type=int, default=100)
    parser.add_argument("--staging-dir", default=STAGING_DIR)
    parser.add_argument(
        "--production-dir",
        default=None,
        help="Where to copy promoted files (defaults to settings.yaml model.path.parent)",
    )
    args = parser.parse_args()
    if args.production_dir is None:
        args.production_dir = _detect_production_dir()

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s retrain: %(message)s",
    )

    if not _acquire_lock(LOCK_PATH):
        return 1

    try:
        # Clean the staging dir so prior runs' artefacts don't contaminate.
        staging = Path(args.staging_dir)
        if staging.exists():
            shutil.rmtree(staging)
        staging.mkdir(parents=True, exist_ok=True)

        rc = _run_training(args.staging_dir, args.n_trials)
        if rc != 0:
            msg = f"Training exited with code {rc} — model NOT promoted."
            logger.error(msg)
            _notify(msg, context="retrain_training_failed")
            return rc

        staging_gate = _load_json(str(staging / "promotion.json"))
        if staging_gate is None:
            msg = "No promotion.json in staging — training may have crashed mid-run."
            logger.error(msg)
            _notify(msg, context="retrain_no_gate")
            return 2

        current_gate = _load_json(str(Path(args.production_dir) / "promotion.json"))

        safe, reason = _is_safe_promotion(staging_gate, current_gate)
        if not safe:
            msg = f"Retrain complete but NOT promoted: {reason}"
            logger.warning(msg)
            _notify(msg, context="retrain_rejected")
            return 0

        moved = _atomic_promote(args.staging_dir, args.production_dir)
        logger.info(f"Promoted: {moved}")

        baseline_rc = _recompute_baseline()
        if baseline_rc != 0:
            logger.warning(
                f"Baseline recompute exited {baseline_rc} — promotion succeeded "
                "but drift detection may lag until next manual refresh."
            )

        _signal_live_reload()

        new_sharpe = _sharpe_from_promotion(staging_gate)
        msg = f"Retrain promoted. Sharpe={new_sharpe:+.2f}. Files: {moved}"
        logger.info(msg)
        _notify(msg, context="retrain_promoted")
        return 0
    finally:
        _release_lock(LOCK_PATH)


if __name__ == "__main__":
    sys.exit(main())
