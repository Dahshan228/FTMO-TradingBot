from __future__ import annotations

"""Production-model staleness check.

LightGBM models trained on historical features drift as the market regime
moves. Operator-side retraining (`scripts/retrain_scheduler.py`) is manual
per `feedback_no_autostart`; this helper exists only to remind the operator
on bot startup that the production model has aged past the threshold.
"""

from datetime import datetime, timezone
from pathlib import Path


def model_age_warning(
    model_path: str,
    now: datetime,
    threshold_days: int = 90,
) -> str | None:
    """Return a Discord-friendly message if model mtime is older than threshold.

    Returns `None` when the file is missing (preflight covers that) or when
    the model is fresher than the threshold. The message names the age in
    days and suggests the operator runs the retrain script.
    """
    p = Path(model_path)
    if not p.exists():
        return None
    tz = now.tzinfo or timezone.utc
    mtime = datetime.fromtimestamp(p.stat().st_mtime, tz=tz)
    if now.tzinfo is None:
        now = now.replace(tzinfo=tz)
    age_days = (now - mtime).days
    if age_days < threshold_days:
        return None
    return (
        f"Production model is {age_days} days old (threshold {threshold_days}d). "
        "Consider running scripts/retrain_scheduler.py to refresh + auto-promote "
        "if the new model passes the safety gate."
    )
