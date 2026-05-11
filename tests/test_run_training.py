"""Tests for ``src.model.run_training`` helpers.

Focus areas:
    * Regime series construction must yield IDENTICAL labels at calendar
      date T whether computed on the full price history or on a filtered
      subset (after slicing the full version to T). The bug being guarded
      against: computing SMA200-based regime on a dropna-filtered slice
      restarts the rolling window from row 0 of the filtered data, so the
      first 200 rows of training would disagree with the live engine's
      regime labels for the same calendar dates.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.model.run_training import (
    _build_regime_series,
    _build_regime_series_with_mask,
)


def _make_ohlc(n: int = 400, seed: int = 0) -> pd.DataFrame:
    """Synthesise an OHLC frame with a vix_close column.

    400 rows comfortably exceeds the SMA200 lead-in so both "full" and
    "filtered" code paths can build a meaningful regime series.
    """
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2020-01-02", periods=n)
    # Use a deterministic random walk so SMA200 is non-degenerate but
    # reproducible.
    rets = rng.standard_normal(n) * 0.01
    close = 100.0 * np.cumprod(1.0 + rets)
    high = close * 1.005
    low = close * 0.995
    open_ = close * 1.0
    vix = 20.0 + rng.standard_normal(n) * 3.0  # mostly chop / trend, occasional crisis
    return pd.DataFrame({
        "timestamp": dates,
        "open": open_,
        "high": high,
        "low": low,
        "close": close,
        "volume": np.full(n, 1_000_000),
        "vix_close": vix,
    })


class TestRegimeSeriesFilterInvariance:
    """Regime labels at calendar date T must be identical whether the series
    is computed on the full history or on a filtered slice (after slicing
    the full version to T)."""

    def test_filtered_regime_matches_full_regime_at_kept_dates(self):
        """The walk-forward path currently does:
            valid = labels.notna() & ...
            ohlc_df = ohlc_df.loc[valid].reset_index(drop=True)
            regime_series = _build_regime_series(ohlc_df)   # WRONG

        After dropna, the kept ohlc rows no longer hold the original
        SMA200 lead-in, so the first 200 kept rows return NaN-SMA classify
        defaults — disagreeing with the live engine's labels for the SAME
        calendar dates. The fix: compute regimes on the FULL ohlc_df first,
        then slice with the same ``valid`` mask. This test asserts that the
        two computations produce identical labels at the kept dates."""
        ohlc_full = _make_ohlc(n=400)
        # Simulate the run_training pipeline's dropna: pretend the first 50
        # rows have NaN labels and get filtered out. Index 50..399 survive.
        valid = pd.Series([False] * 50 + [True] * 350)

        # CORRECT path: compute on the full series, then slice.
        regime_full = _build_regime_series(ohlc_full)
        regime_full_sliced = regime_full.loc[valid].reset_index(drop=True)

        # WRONG path (the current bug): filter first, then compute.
        ohlc_filtered = ohlc_full.loc[valid].reset_index(drop=True)
        regime_after_filter = _build_regime_series(ohlc_filtered)

        # The correct path's first sliced label corresponds to calendar
        # date ohlc_full[50] — which is already 50 rows into history. The
        # full SMA200 had ~150 more rows of lead-in but still hasn't crossed
        # the 200 floor yet, so the first ~150 kept rows from the correct
        # path are still SMA-NaN. The DIVERGENCE this test cares about is
        # what happens AFTER the SMA200 has had time to settle in the full
        # series. Compare rows where the FULL series SMA200 was non-NaN.
        # Those rows should agree between the two methods iff the correct
        # path was used. By design they disagree under the bug because the
        # filtered version restarts SMA200 from filtered row 0.
        full_close = ohlc_full["close"].astype(float).to_numpy()
        sma_full = pd.Series(full_close).rolling(200, min_periods=200).mean()
        sma_settled_full_idx = sma_full.dropna().index  # full-history indices with valid SMA
        valid_idx = np.where(valid.to_numpy())[0]
        # Project full-history indices into filtered-row positions.
        kept_filtered_positions = []
        kept_full_positions = []
        for filt_pos, full_idx in enumerate(valid_idx):
            if full_idx in sma_settled_full_idx:
                kept_filtered_positions.append(filt_pos)
                kept_full_positions.append(full_idx)

        # We need at least one calendar date where the full-history SMA is
        # settled — otherwise the test isn't exercising the bug.
        assert len(kept_filtered_positions) > 50, (
            "Test setup must yield enough SMA-settled rows in the filtered "
            "window to exercise the divergence."
        )

        # The CORRECT path's labels at those positions must match the
        # full-data classification (by construction — we just sliced).
        correct_labels = regime_full_sliced.iloc[kept_filtered_positions].tolist()
        full_labels = regime_full.iloc[kept_full_positions].tolist()
        assert correct_labels == full_labels, (
            "Slicing regime_full to filtered indices must match full-data "
            "regime labels at the same calendar dates."
        )

        # At least SOME kept positions must disagree under the buggy path,
        # otherwise the test isn't exercising the bug. We assert the buggy
        # path disagrees at the EARLY kept positions where the filtered
        # SMA200 hasn't accumulated 200 rows yet but the full-data one has.
        early_filtered_positions = [p for p in kept_filtered_positions if p < 100]
        if early_filtered_positions:
            buggy_labels = regime_after_filter.iloc[early_filtered_positions].tolist()
            correct_at_early = regime_full_sliced.iloc[early_filtered_positions].tolist()
            assert buggy_labels != correct_at_early, (
                "Test data did not exercise the bug: buggy and correct paths "
                "agreed at early kept positions. Adjust fixture so the "
                "filtered SMA200 lead-in differs from the full one."
            )

    def test_regime_series_length_matches_input(self):
        """Sanity: regime series length always equals ohlc length so the
        slicing step in the corrected pipeline is well-defined."""
        ohlc = _make_ohlc(n=300)
        regime = _build_regime_series(ohlc)
        assert len(regime) == len(ohlc)

    def test_regime_series_with_mask_uses_full_history_sma(self):
        """``_build_regime_series_with_mask`` is the production helper that
        avoids the dropna-restarts-SMA200 bug. Given full OHLC + a valid
        mask, it must return regime labels at the kept indices that match
        a regime series built on the FULL ohlc and then sliced — NOT the
        regime series built on the filtered ohlc."""
        ohlc_full = _make_ohlc(n=400)
        # Drop the first 50 rows in the mask: those would be SMA-NaN even
        # in the full history, but rows 50..199 differ between the two
        # approaches because the filtered series' SMA200 hasn't accumulated
        # 200 rows yet while the full series' SMA200 starts being meaningful
        # at row 200 globally.
        valid_mask = pd.Series([False] * 50 + [True] * 350)

        result = _build_regime_series_with_mask(ohlc_full, valid_mask)
        expected = _build_regime_series(ohlc_full).loc[valid_mask].reset_index(drop=True)

        assert len(result) == int(valid_mask.sum()), (
            "with_mask result length must equal the number of True entries"
        )
        # Pandas comparison — labels are strings; ensure exact match per row.
        assert result.tolist() == expected.tolist(), (
            "_build_regime_series_with_mask must return the full-data "
            "regime series sliced by the valid mask, NOT a re-computation "
            "on filtered data."
        )

    def test_regime_series_with_mask_differs_from_filter_then_compute(self):
        """Explicit divergence check: the WRONG pattern (filter first, then
        compute) MUST diverge from the correct pattern for at least one
        kept calendar date, otherwise the helper isn't actually fixing
        anything."""
        ohlc_full = _make_ohlc(n=400)
        # Drop the first 50 rows — early kept rows are where the bug bites:
        # full-history SMA200 has settled by row 200 of the full series,
        # but filtered SMA200 needs 200 rows of filtered data to settle.
        valid_mask = pd.Series([False] * 50 + [True] * 350)

        correct = _build_regime_series_with_mask(ohlc_full, valid_mask)

        # Buggy pattern: filter ohlc first, THEN compute regimes.
        ohlc_filtered = ohlc_full.loc[valid_mask].reset_index(drop=True)
        buggy = _build_regime_series(ohlc_filtered)

        # The two MUST disagree somewhere; otherwise the bug isn't being
        # exercised.
        assert correct.tolist() != buggy.tolist(), (
            "Bug not exercised: filter-then-compute produced the same "
            "regime series as compute-then-slice. Adjust fixture data."
        )
