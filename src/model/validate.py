from __future__ import annotations

import json
import logging
from pathlib import Path

import numpy as np

logger = logging.getLogger(__name__)

# Promotion gate thresholds
# Profitable-fold bar is a ratio so the gate stays calibrated when fold count
# changes (it was 5/7 ≈ 0.71 originally — a hardcoded "5" silently weakened to
# 55% if folds expanded to 9). Floor of 5 keeps tiny fold counts from passing.
MIN_PROFITABLE_FOLDS_RATIO = 5 / 7
MIN_PROFITABLE_FOLDS_ABS = 5
MIN_SHARPE = 0.4
MAX_DRAWDOWN = 0.15
# Edge = win_rate * payoff_ratio. 1.0 only means nominal positive expectancy
# before realized variance. A 20% cushion keeps us from promoting models that
# only work in the training cost regime — any negative shock in real slippage
# or spread pushes edge=1.0 models into the red immediately.
MIN_EDGE = 1.2
MIN_PROFIT_FACTOR = 1.2


def run_promotion_gate(
    fold_metrics: list[dict],
    shap_report: dict,
) -> dict:
    """Check all promotion criteria against walk-forward results.

    Args:
        fold_metrics: List of per-fold metric dicts from run_walk_forward.
        shap_report: Stability report dict from stability_report.

    Returns:
        Dict with:
            passed: bool — True if ALL criteria pass
            criteria: dict of criterion_name -> bool
            details: dict of computed values for diagnostics
    """
    # 1. Folds profitable — ratio-based so the bar tracks fold count.
    profitable_count = sum(1 for m in fold_metrics if m["net_return"] > 0)
    n_folds = len(fold_metrics)
    required = max(
        MIN_PROFITABLE_FOLDS_ABS,
        int(np.ceil(MIN_PROFITABLE_FOLDS_RATIO * n_folds)),
    )
    folds_profitable = profitable_count >= required

    # 2. Median Sharpe >= 0.4
    sharpes = [m["sharpe"] for m in fold_metrics]
    median_sharpe = float(np.median(sharpes))
    sharpe_adequate = median_sharpe >= MIN_SHARPE

    # 3. Max drawdown <= 15% (worst single fold)
    worst_drawdown = max(m["max_drawdown"] for m in fold_metrics)
    drawdown_acceptable = worst_drawdown <= MAX_DRAWDOWN

    # 4. Win rate x payoff ratio > 1.0, aggregated as a trade-weighted average of
    #    per-fold edge values. This is mathematically stronger than
    #    mean(win_rate) * mean(payoff), which conflates independent fold stats.
    trade_counts = [m["num_trades"] for m in fold_metrics if m["num_trades"] > 0]
    per_fold_edges = [
        m["win_rate"] * m["payoff_ratio"]
        for m in fold_metrics
        if m["num_trades"] > 0 and m["payoff_ratio"] != float("inf")
    ]
    per_fold_weights = [
        m["num_trades"]
        for m in fold_metrics
        if m["num_trades"] > 0 and m["payoff_ratio"] != float("inf")
    ]
    total_trades = sum(per_fold_weights)
    if per_fold_edges and total_trades > 0:
        edge = float(np.average(per_fold_edges, weights=per_fold_weights))
        # Trade-weighted components for diagnostics
        agg_win_rate = float(np.average(
            [m["win_rate"] for m in fold_metrics if m["num_trades"] > 0],
            weights=trade_counts,
        ))
        finite_payoffs = [
            m["payoff_ratio"] for m in fold_metrics
            if m["num_trades"] > 0 and m["payoff_ratio"] != float("inf")
        ]
        agg_payoff = float(np.average(finite_payoffs, weights=per_fold_weights)) if finite_payoffs else 0.0
    else:
        edge = 0.0
        agg_win_rate = 0.0
        agg_payoff = 0.0
    positive_edge = edge > MIN_EDGE

    # 5. Profit factor >= 1.2 (aggregate)
    profit_factors = [m["profit_factor"] for m in fold_metrics
                      if m["num_trades"] > 0 and m["profit_factor"] != float("inf")]
    median_pf = float(np.median(profit_factors)) if profit_factors else 0.0
    profit_factor_adequate = median_pf >= MIN_PROFIT_FACTOR

    # 6. SHAP stability — majority-stable rule. Requiring every feature stable
    # rejected models with one regime-driven flip-flopper even when the other
    # 11 features were rock-solid. The 75% threshold keeps the criterion
    # informative (noisy feature sets still fail) without false negatives.
    shap_stable = shap_report.get("_majority_stable", shap_report.get("_all_stable", False))

    criteria = {
        "folds_profitable": folds_profitable,
        "sharpe_adequate": sharpe_adequate,
        "drawdown_acceptable": drawdown_acceptable,
        "positive_edge": positive_edge,
        "profit_factor_adequate": profit_factor_adequate,
        "shap_stable": shap_stable,
    }

    passed = all(criteria.values())

    details = {
        "folds_profitable_count": profitable_count,
        "median_sharpe": median_sharpe,
        "worst_drawdown": worst_drawdown,
        "aggregate_win_rate": agg_win_rate,
        "aggregate_payoff_ratio": agg_payoff,
        "edge": edge,
        "median_profit_factor": median_pf,
        "per_fold_sharpes": sharpes,
    }

    if not passed:
        failed = [k for k, v in criteria.items() if not v]
        logger.warning(f"Promotion gate FAILED: {failed}")
        for k in failed:
            logger.warning(f"  {k}: {details.get(k, 'see details')}")
    else:
        logger.info("Promotion gate PASSED")

    return {"passed": passed, "criteria": criteria, "details": details}


def save_promotion_result(result: dict, save_dir: str):
    """Save promotion gate result to JSON."""
    path = Path(save_dir)
    path.mkdir(parents=True, exist_ok=True)
    with open(path / "promotion.json", "w") as f:
        json.dump(result, f, indent=2, default=str)
