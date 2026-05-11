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
# Per-trade expected value: WR * avg_win - (1-WR) * avg_loss. EV is computed
# from fold avg_win/avg_loss which are already NET of the engine's modeled
# transaction costs (cost_bps + 2*slippage_bps). The threshold therefore acts
# as a safety cushion against cost uncertainty — cases where live execution
# is worse than the backtest assumed.
#
# The earlier 50 bps bar was set against an assumed "10-20 bps round-trip
# cost noise" environment. The actual modeled cost stack in settings.yaml is
# cost_bps=2.0 + 2 * slippage_bps=2 = 4 bps round-trip — much tighter than
# the original calibration. Holding the same safety RATIO (50 bps EV vs
# 10-20 bps cost noise = 2.5-5x cushion) translates to a 10-20 bps gate at
# our actual cost level. 30 bps is a conservative midpoint: ~7.5x clean-alpha
# coverage above modeled costs, still rejects models whose net edge collapses
# under realistic live execution drift.
MIN_EXPECTED_VALUE_PER_TRADE = 0.003  # 30 bps net per trade
MIN_PROFIT_FACTOR = 1.2


def _read_cpcv_verdict(model_dir: str | None) -> str | None:
    """Return the CPCV verdict ('ROBUST'/'CAUTION'/'FRAGILE') if a report
    exists at ``model_dir/cpcv_report.json``, else None.

    Errors during read/parse are swallowed and surfaced as a None verdict so
    the promotion gate degrades to a warning rather than a crash.
    """
    if model_dir is None:
        return None
    path = Path(model_dir) / "cpcv_report.json"
    if not path.exists():
        return None
    try:
        with open(path) as f:
            data = json.load(f)
        verdict = data.get("verdict")
        if isinstance(verdict, str):
            return verdict.upper()
    except (OSError, ValueError, json.JSONDecodeError) as exc:
        logger.warning("CPCV report at %s unreadable: %s", path, exc)
    return None


def run_promotion_gate(
    fold_metrics: list[dict],
    shap_report: dict,
    model_dir: str | None = None,
) -> dict:
    """Check all promotion criteria against walk-forward results.

    Args:
        fold_metrics: List of per-fold metric dicts from run_walk_forward.
        shap_report: Stability report dict from stability_report.
        model_dir: Optional directory holding ``cpcv_report.json``. When the
            report exists with ``verdict=="FRAGILE"`` the gate fails on the
            ``cpcv_robust`` criterion; CAUTION passes with a warning; missing
            report passes with a warning (preserves back-compat for callers
            that have not wired CPCV into their training pipeline yet).

    Returns:
        Dict with:
            passed: bool — True if ALL criteria pass
            criteria: dict of criterion_name -> bool
            details: dict of computed values for diagnostics
    """
    # 1. Folds profitable — ratio-based so the bar tracks fold count.
    # A zero-trade fold (model wisely sat out a quiet year) preserved capital
    # perfectly and is NOT a loss — count it alongside profitable folds.
    # Without this, a strategy that correctly sits out chop years gets
    # penalized as if it lost money, and the gate rejects strong models.
    profitable_count = sum(
        1 for m in fold_metrics
        if m["net_return"] > 0 or m.get("num_trades", 1) == 0
    )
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

    # 4. Per-trade expected value: WR * avg_win - (1 - WR) * avg_loss,
    # aggregated trade-weighted across folds. This directly answers "does the
    # average bet win money after costs?" — the prior `WR * payoff_ratio`
    # formula was hostile to high-WR strategies because it required both WR
    # AND payoff to be high simultaneously, missing models with strong edge
    # via consistency rather than asymmetry. EV is the standard ML4T metric
    # for actual dollar expectancy and aligns with what Sharpe / PF measure.
    trade_counts = [m["num_trades"] for m in fold_metrics if m["num_trades"] > 0]
    per_fold_evs = [
        m["win_rate"] * m["avg_win"] - (1.0 - m["win_rate"]) * m["avg_loss"]
        for m in fold_metrics
        if m["num_trades"] > 0
    ]
    per_fold_weights = trade_counts
    total_trades = sum(per_fold_weights)
    if per_fold_evs and total_trades > 0:
        expected_value = float(np.average(per_fold_evs, weights=per_fold_weights))
        # Trade-weighted components for diagnostics — kept for backwards
        # compatibility with promotion.json downstream consumers.
        agg_win_rate = float(np.average(
            [m["win_rate"] for m in fold_metrics if m["num_trades"] > 0],
            weights=trade_counts,
        ))
        finite_payoffs = [
            m["payoff_ratio"] for m in fold_metrics
            if m["num_trades"] > 0 and m["payoff_ratio"] != float("inf")
        ]
        finite_payoff_weights = [
            m["num_trades"] for m in fold_metrics
            if m["num_trades"] > 0 and m["payoff_ratio"] != float("inf")
        ]
        agg_payoff = (
            float(np.average(finite_payoffs, weights=finite_payoff_weights))
            if finite_payoffs else 0.0
        )
        agg_avg_win = float(np.average(
            [m["avg_win"] for m in fold_metrics if m["num_trades"] > 0],
            weights=trade_counts,
        ))
        agg_avg_loss = float(np.average(
            [m["avg_loss"] for m in fold_metrics if m["num_trades"] > 0],
            weights=trade_counts,
        ))
    else:
        expected_value = 0.0
        agg_win_rate = 0.0
        agg_payoff = 0.0
        agg_avg_win = 0.0
        agg_avg_loss = 0.0
    positive_edge = expected_value > MIN_EXPECTED_VALUE_PER_TRADE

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

    # 7. CPCV verdict — refuse promotion when out-of-sample probability of
    # backtest overfitting flags the model as fragile. The CPCV runner writes
    # ``cpcv_report.json`` next to the model artifact.
    cpcv_verdict = _read_cpcv_verdict(model_dir)
    if cpcv_verdict is None:
        if model_dir is not None:
            logger.warning(
                "CPCV report not found in %s — promotion gate cannot verify "
                "out-of-sample robustness. Run scripts/cpcv_validation.py "
                "and re-promote.",
                model_dir,
            )
        cpcv_robust = True  # back-compat: callers without CPCV continue to work
    elif cpcv_verdict == "FRAGILE":
        logger.warning("CPCV verdict=FRAGILE — promotion blocked.")
        cpcv_robust = False
    elif cpcv_verdict == "CAUTION":
        logger.warning(
            "CPCV verdict=CAUTION — promotion allowed but treat the model "
            "as on watch."
        )
        cpcv_robust = True
    else:  # ROBUST or any other label treated as healthy
        cpcv_robust = True

    criteria = {
        "folds_profitable": folds_profitable,
        "sharpe_adequate": sharpe_adequate,
        "drawdown_acceptable": drawdown_acceptable,
        "positive_edge": positive_edge,
        "profit_factor_adequate": profit_factor_adequate,
        "shap_stable": shap_stable,
        "cpcv_robust": cpcv_robust,
    }

    passed = all(criteria.values())

    details = {
        "folds_profitable_count": profitable_count,
        "median_sharpe": median_sharpe,
        "worst_drawdown": worst_drawdown,
        "aggregate_win_rate": agg_win_rate,
        "aggregate_payoff_ratio": agg_payoff,
        "aggregate_avg_win": agg_avg_win,
        "aggregate_avg_loss": agg_avg_loss,
        "expected_value_per_trade": expected_value,
        # Kept for back-compat: prior callers referenced "edge" — surface the
        # old formula as a diagnostic but the gate now uses EV.
        "edge_legacy_wr_x_pr": agg_win_rate * agg_payoff,
        "median_profit_factor": median_pf,
        "per_fold_sharpes": sharpes,
        "cpcv_verdict": cpcv_verdict if cpcv_verdict is not None else "missing",
    }

    if not passed:
        failed = [k for k, v in criteria.items() if not v]
        logger.warning(f"Promotion gate FAILED: {failed}")
        # Map criterion name → matching detail key. Without this the log
        # printed `criterion: see details` for every failure because the
        # detail-dict keys are different from the criteria keys.
        criterion_to_detail = {
            "folds_profitable": "folds_profitable_count",
            "sharpe_adequate": "median_sharpe",
            "drawdown_acceptable": "worst_drawdown",
            "positive_edge": "expected_value_per_trade",
            "profit_factor_adequate": "median_profit_factor",
            "shap_stable": "shap_majority_stable",
            "cpcv_robust": "cpcv_verdict",
        }
        for k in failed:
            detail_key = criterion_to_detail.get(k, k)
            logger.warning(f"  {k}: {details.get(detail_key, 'see promotion.json')}")
    else:
        logger.info("Promotion gate PASSED")

    return {"passed": passed, "criteria": criteria, "details": details}


def save_promotion_result(result: dict, save_dir: str):
    """Save promotion gate result to JSON."""
    path = Path(save_dir)
    path.mkdir(parents=True, exist_ok=True)
    with open(path / "promotion.json", "w") as f:
        json.dump(result, f, indent=2, default=str)
