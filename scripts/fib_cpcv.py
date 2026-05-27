"""CPCV / PBO for the Fib-retracement config selection on BTC daily.

Your scripts.cpcv_validation is wired for the LightGBM equity model, so this
implements the Bailey & Lopez de Prado CSCV (Combinatorially Symmetric Cross
Validation) directly for this rule strategy. It answers: when we pick the
best Fib config in-sample, how often does that choice land in the BOTTOM half
out-of-sample? That fraction is the Probability of Backtest Overfitting (PBO).

Method: build a performance matrix M[config, block] of per-block Sharpe over S
contiguous blocks, then over every way of splitting the blocks into equal
train/test halves, take the train-best config and see where it ranks on the
test half. PBO = P(test performance below the test median).

Run: python -m scripts.fib_cpcv
"""
from __future__ import annotations

import itertools

import numpy as np

from scripts.fib_backtest import (
    load_btc_daily, run_fib, PIVOT_KS, RATIOS, TOLS,
)

N_BLOCKS = 10  # split into S blocks; test half = S/2 blocks


def main() -> None:
    print("=" * 92)
    print("CPCV / PBO — Fib config selection (BTC daily)")
    print("=" * 92)
    bars = load_btc_daily()
    n = len(bars)
    configs = list(itertools.product(PIVOT_KS, RATIOS, TOLS))
    bounds = np.linspace(0, n, N_BLOCKS + 1, dtype=int)
    blocks = [(bounds[i], bounds[i + 1]) for i in range(N_BLOCKS)]
    print(f"  {n} bars  |  {len(configs)} configs  |  {N_BLOCKS} blocks "
          f"(~{n // N_BLOCKS} bars each)")

    # Performance matrix M[config_idx, block_idx] = per-block Sharpe.
    M = np.zeros((len(configs), N_BLOCKS))
    for ci, (k, ratio, tol) in enumerate(configs):
        for bi, (s, e) in enumerate(blocks):
            r = run_fib(bars.iloc[s:e].reset_index(drop=True), k, ratio, tol)
            M[ci, bi] = r["sharpe"]

    # CSCV: every split of blocks into equal train/test halves.
    half = N_BLOCKS // 2
    all_idx = set(range(N_BLOCKS))
    below_median = 0
    is_also_oos_best = 0
    oos_ranks = []
    splits = list(itertools.combinations(range(N_BLOCKS), half))
    for test_idx in splits:
        test_idx = list(test_idx)
        train_idx = list(all_idx - set(test_idx))
        train_perf = M[:, train_idx].mean(axis=1)
        test_perf = M[:, test_idx].mean(axis=1)
        best = int(np.argmax(train_perf))
        med = float(np.median(test_perf))
        if test_perf[best] < med:
            below_median += 1
        if best == int(np.argmax(test_perf)):
            is_also_oos_best += 1
        # relative OOS rank of the IS-best (0=worst .. 1=best)
        rank = float((test_perf < test_perf[best]).sum()) / (len(configs) - 1)
        oos_ranks.append(rank)

    pbo = below_median / len(splits)
    print(f"\n  Splits evaluated: {len(splits)}")
    print(f"  PBO (P[IS-best lands below OOS median]): {pbo:.3f}")
    print(f"  Mean OOS rank of IS-best config: {np.mean(oos_ranks):.2f} "
          f"(1.0 = best, 0.5 = coin-flip)")
    print(f"  IS-best is also OOS-best in {is_also_oos_best}/{len(splits)} splits")

    print("\n" + "=" * 92)
    print("INTERPRETATION")
    print("=" * 92)
    if pbo < 0.4:
        verdict = "LOW overfitting — config selection generalizes"
    elif pbo < 0.5:
        verdict = "CAUTION — borderline overfitting"
    else:
        verdict = "HIGH overfitting — in-sample selection is mostly luck"
    print(f"  PBO {pbo:.3f} -> {verdict}")
    print(f"  (For reference, your equity LightGBM model's PBO is 0.588.)")
    print("=" * 92)


if __name__ == "__main__":
    main()
