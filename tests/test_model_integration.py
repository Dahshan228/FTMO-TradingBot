import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

from src.features.engine import compute_features
from src.features.labels import generate_labels
from src.model.train import run_walk_forward
from src.model.shap_audit import compute_fold_shap, stability_report
from src.model.validate import run_promotion_gate


class TestModelIntegration:
    """Test full pipeline: features -> train -> SHAP -> gate."""

    def _make_multi_ticker_bars(self):
        """Create synthetic multi-ticker bars spanning 2006-2025."""
        np.random.seed(42)
        dates = pd.bdate_range("2006-01-03", "2025-12-31")
        n = len(dates)
        tickers = {
            "SPY": 150, "^VIX": 20, "^VIX9D": 18, "^VIX3M": 22,
            "TLT": 90, "HYG": 80, "LQD": 110, "DXY=F": 95,
            # Required by compute_features — without them all rows have NaN
            # in vvix_*/skew_* columns and the dropna filter empties the set.
            "^VVIX": 90, "^SKEW": 130,
        }
        bars = {}
        for ticker, base in tickers.items():
            close = base + np.cumsum(np.random.randn(n) * 0.5)
            close = np.maximum(close, 1.0)
            bars[ticker] = pd.DataFrame({
                "timestamp": dates,
                "ticker": ticker,
                "open": close - np.random.rand(n) * 0.5,
                "high": close + np.random.rand(n),
                "low": close - np.random.rand(n),
                "close": close,
                "volume": np.random.randint(1_000_000, 100_000_000, n),
                "vwap": close,
            })
        return bars

    def test_full_pipeline_runs(self):
        """Features -> labels -> walk-forward -> SHAP -> gate — no crash."""
        bars = self._make_multi_ticker_bars()
        features_df = compute_features(bars)
        spy_bars = bars["SPY"]

        labels = generate_labels(spy_bars, lookahead=4, flat_zone_bps=10)
        prices = spy_bars["close"].reset_index(drop=True)

        # Align lengths
        n = min(len(features_df), len(labels), len(prices))
        features_df = features_df.iloc[:n].reset_index(drop=True)
        labels = labels.iloc[:n].reset_index(drop=True)
        prices = prices.iloc[:n].reset_index(drop=True)

        # Drop NaN rows from feature warmup
        valid = features_df.drop(columns=["timestamp"]).notna().all(axis=1) & labels.notna()
        features_df = features_df.loc[valid].reset_index(drop=True)
        labels = labels.loc[valid].reset_index(drop=True)
        prices = prices.loc[valid].reset_index(drop=True)

        with tempfile.TemporaryDirectory() as tmpdir:
            result = run_walk_forward(
                features_df, labels, prices,
                save_dir=tmpdir,
                cost_bps=10,
            )

            assert len(result["fold_metrics"]) > 0
            assert len(result["fold_models"]) > 0

            # SHAP audit on first fold
            fold_model = result["fold_models"][0]
            feature_cols = [c for c in features_df.columns if c != "timestamp"]
            X_sample = features_df[feature_cols].iloc[:50]
            shap_vals = compute_fold_shap(fold_model, X_sample)
            assert len(shap_vals) == len(feature_cols)

            # Promotion gate (may pass or fail — we just check it runs)
            shap_rpt = stability_report([shap_vals])
            gate = run_promotion_gate(result["fold_metrics"], shap_rpt)
            assert "passed" in gate
            assert "criteria" in gate

            # Check saved files
            assert (Path(tmpdir) / "fold_1.lgb").exists()
            assert (Path(tmpdir) / "fold_metrics.json").exists()
