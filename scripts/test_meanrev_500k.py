"""Re-run mean-reversion deep analysis at $500K capital.

The mean-reversion strategy was previously rejected at $100K
($373-700/yr live -- too small for a 4th bot). Question: does
it cross the $5K+/yr deployment threshold at $500K, and become
compelling at $10K+/yr?

Run: python -m scripts.test_meanrev_500k
"""
from __future__ import annotations

import scripts.mean_rev_deep as mrd

DEPLOYMENT_THRESHOLD_USD = 5_000
COMPELLING_THRESHOLD_USD = 10_000


def main(initial_equity: float = 500_000.0) -> None:
    mrd.INITIAL_EQUITY = initial_equity

    print("=" * 100)
    print(f"MEAN-REV RE-EVALUATION at INITIAL_EQUITY = ${initial_equity:,.0f}")
    print(f"  Deployment threshold (4th bot worth running): ${DEPLOYMENT_THRESHOLD_USD:,}/yr live")
    print(f"  Compelling threshold:                          ${COMPELLING_THRESHOLD_USD:,}/yr live")
    print("=" * 100)

    mrd.test_single_with_swap()
    mrd.test_multi_symbol_portfolio()
    mrd.test_walk_forward(symbol="^NDX")
    mrd.test_walk_forward(symbol="^GSPC")
    mrd.test_pyramiding()


if __name__ == "__main__":
    main()
