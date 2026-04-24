from __future__ import annotations

"""Tests for src/model/baseline.py — backtest signal baseline persistence."""

import json
from datetime import datetime
from pathlib import Path

import pytest

from src.model.baseline import (
    compute_baseline,
    load_baseline,
    save_baseline,
)


class TestComputeBaseline:
    def test_returns_mean_std_n(self):
        scores = [0.1, 0.2, -0.1, 0.0, 0.3, -0.2, 0.15, 0.05]
        baseline = compute_baseline(scores, model_path="models/fold_7.lgb")
        assert baseline["n"] == 8
        assert -0.5 < baseline["mean"] < 0.5
        assert baseline["std"] > 0
        assert baseline["model_path"] == "models/fold_7.lgb"
        assert "computed_at" in baseline

    def test_empty_scores_raises(self):
        with pytest.raises(ValueError):
            compute_baseline([], model_path="x.lgb")

    def test_single_score_has_zero_std(self):
        baseline = compute_baseline([0.42], model_path="x.lgb")
        assert baseline["mean"] == 0.42
        assert baseline["std"] == 0.0

    def test_train_end_year_stored(self):
        """train_end_year is persisted in the baseline dict for OOS leakage verification."""
        baseline = compute_baseline([0.1, 0.2, 0.3], model_path="m.lgb", train_end_year=2022)
        assert baseline["train_end_year"] == 2022

    def test_train_end_year_none_by_default(self):
        """train_end_year defaults to None when not supplied."""
        baseline = compute_baseline([0.1, 0.2, 0.3], model_path="m.lgb")
        assert baseline["train_end_year"] is None


class TestSaveLoadBaseline:
    def test_round_trip(self, tmp_path):
        path = tmp_path / "baseline.json"
        original = compute_baseline([0.1, 0.2, 0.3], model_path="m.lgb")
        save_baseline(path, original)
        assert path.exists()
        loaded = load_baseline(path)
        assert loaded["n"] == original["n"]
        assert loaded["mean"] == pytest.approx(original["mean"])
        assert loaded["std"] == pytest.approx(original["std"])

    def test_round_trip_preserves_train_end_year(self, tmp_path):
        """train_end_year must survive save/load so future runs can verify the cutoff."""
        path = tmp_path / "baseline_with_year.json"
        original = compute_baseline([0.1, 0.2, 0.3], model_path="m.lgb", train_end_year=2023)
        save_baseline(path, original)
        loaded = load_baseline(path)
        assert loaded["train_end_year"] == 2023

    def test_load_missing_returns_none(self, tmp_path):
        assert load_baseline(tmp_path / "nope.json") is None

    def test_load_invalid_json_returns_none(self, tmp_path):
        bad = tmp_path / "bad.json"
        bad.write_text("not json")
        assert load_baseline(bad) is None
