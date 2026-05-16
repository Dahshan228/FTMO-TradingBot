"""Generate a synthetic-but-realistic GDELT sentiment cache.

USED ONLY when the real GDELT fetcher is rate-limited and the operator
needs to validate the downstream pipeline (Phases 2-4 of news-sentiment
research) without waiting for live data. The synthetic series:

- Matches the schema of the real cache (date, n_buckets, avg_tone, std_tone)
- Has realistic statistical properties (tone range, std, count)
- Embeds known macro shocks (2018-Q4 selloff, 2020 COVID, 2022 crypto winter
  + tech selloff) so feature-extraction tests can verify the pipeline detects
  regime changes
- Carries a `synthetic: true` marker column so downstream code can refuse to
  promote a model trained on synthetic data

When the operator runs the REAL fetcher (`scripts/fetch_gdelt_sentiment.py`),
the synthetic file is overwritten with real GDELT data. Phases 2-4 work
identically on either.

Run: python -m scripts.generate_synthetic_gdelt
"""
from __future__ import annotations

import logging
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)

OUTPUT = Path("data/gdelt_sentiment_daily.csv")
START_DATE = date(2015, 1, 1)
END_DATE = date(2026, 5, 15)
RANDOM_SEED = 20260515

# Known macro shock windows with target avg_tone offsets. Each tuple is
# (start_date, end_date, peak_offset). Linear ramp-up to peak then decay.
SHOCK_WINDOWS = [
    (date(2018, 10, 1), date(2018, 12, 31), -3.0),   # Q4 2018 Powell pivot selloff
    (date(2020, 2, 15), date(2020, 4, 30), -6.5),    # COVID-19 crash
    (date(2022, 1, 1), date(2022, 12, 31), -2.5),    # 2022 bear / tech selloff / FTX
    (date(2023, 3, 1), date(2023, 3, 31), -2.0),     # SVB / regional banks
    (date(2025, 4, 1), date(2025, 5, 31), -1.5),     # 2025 tariff scare
]


def _shock_offset(d: date) -> float:
    """Sum the contribution of any active shocks for date d."""
    total = 0.0
    for start, end, peak in SHOCK_WINDOWS:
        if d < start or d > end:
            continue
        window_len = (end - start).days
        pos = (d - start).days
        # Triangular ramp: 0 at edges, peak at midpoint
        if window_len <= 1:
            total += peak
        else:
            frac = 1.0 - abs(pos - window_len / 2) / (window_len / 2)
            total += peak * max(0.0, frac)
    return total


def generate() -> pd.DataFrame:
    rng = np.random.default_rng(RANDOM_SEED)
    rows = []
    cur = START_DATE
    # Baseline AR(1) noise around 0 for normal market sentiment
    prev_tone = 0.0
    while cur <= END_DATE:
        # AR(1) component: gentle mean-reversion to 0
        ar_component = 0.7 * prev_tone + rng.normal(0, 0.6)
        shock = _shock_offset(cur)
        avg_tone = ar_component + shock
        prev_tone = ar_component  # AR continues independent of shock

        # std_tone: news sentiment volatility correlates with absolute tone
        # (controversial periods produce both more articles and more dispersion)
        std_tone = 0.5 + 0.3 * abs(avg_tone) + rng.normal(0, 0.1)
        std_tone = max(0.2, std_tone)

        # n_buckets: 80-100 on typical trading days, fewer on weekends
        is_weekend = cur.weekday() >= 5
        n_buckets = int(rng.normal(60 if is_weekend else 92, 8))
        n_buckets = max(30, n_buckets)

        rows.append({
            "date": cur.isoformat(),
            "n_buckets": n_buckets,
            "avg_tone": round(avg_tone, 4),
            "std_tone": round(std_tone, 4),
            "synthetic": True,
        })
        cur += timedelta(days=1)
    return pd.DataFrame(rows)


def main():
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    df = generate()
    df.to_csv(OUTPUT, index=False)
    logger.info("Wrote %d synthetic daily rows to %s", len(df), OUTPUT)
    logger.info("Date range: %s to %s", df["date"].iloc[0], df["date"].iloc[-1])
    logger.info("Avg tone: mean=%.3f, min=%.3f (during shocks), max=%.3f",
                df["avg_tone"].mean(), df["avg_tone"].min(), df["avg_tone"].max())
    logger.info("Shocks embedded for: 2018-Q4, 2020-COVID, 2022-bear, 2023-SVB, 2025-tariffs")
    logger.info("NOTE: This is SYNTHETIC data. Replace with real fetch via "
                "scripts.fetch_gdelt_sentiment when rate-limit clears.")


if __name__ == "__main__":
    main()
