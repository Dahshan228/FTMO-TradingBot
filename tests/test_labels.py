import pandas as pd
import numpy as np
import pytest


@pytest.fixture
def spy_bars_for_labels():
    """SPY bars with known future returns for testing labels."""
    np.random.seed(42)
    n = 30
    dates = pd.bdate_range("2024-01-02", periods=n)
    # Craft close prices where we know the direction:
    # Bars 0-9: trending up (+0.5% per bar)
    # Bars 10-19: flat (±0.02%)
    # Bars 20-29: trending down (-0.5% per bar)
    close = np.zeros(n)
    close[0] = 470.0
    for i in range(1, 10):
        close[i] = close[i - 1] * 1.005
    for i in range(10, 20):
        close[i] = close[i - 1] * (1 + np.random.uniform(-0.0002, 0.0002))
    for i in range(20, 30):
        close[i] = close[i - 1] * 0.995

    return pd.DataFrame({
        "timestamp": dates,
        "close": close,
    })


def test_generate_labels_returns_series(spy_bars_for_labels):
    from src.features.labels import generate_labels
    labels = generate_labels(spy_bars_for_labels, lookahead=4, flat_zone_bps=10)
    assert isinstance(labels, pd.Series)
    assert labels.name == "label"


def test_labels_are_valid_classes(spy_bars_for_labels):
    from src.features.labels import generate_labels
    labels = generate_labels(spy_bars_for_labels, lookahead=4, flat_zone_bps=10)
    valid_labels = {"UP", "DOWN", "FLAT"}
    non_null = labels.dropna()
    assert set(non_null.unique()).issubset(valid_labels)


def test_last_lookahead_bars_are_nan(spy_bars_for_labels):
    from src.features.labels import generate_labels
    lookahead = 4
    labels = generate_labels(spy_bars_for_labels, lookahead=lookahead, flat_zone_bps=10)
    assert labels.iloc[-lookahead:].isna().all()


def test_trending_up_labels_as_up(spy_bars_for_labels):
    from src.features.labels import generate_labels
    labels = generate_labels(spy_bars_for_labels, lookahead=4, flat_zone_bps=10)
    up_labels = labels.iloc[:5]
    assert (up_labels == "UP").all(), f"Expected UP, got: {up_labels.tolist()}"


def test_trending_down_labels_as_down(spy_bars_for_labels):
    from src.features.labels import generate_labels
    labels = generate_labels(spy_bars_for_labels, lookahead=4, flat_zone_bps=10)
    down_labels = labels.iloc[20:25]
    assert (down_labels == "DOWN").all(), f"Expected DOWN, got: {down_labels.tolist()}"


def test_flat_zone_produces_flat_labels():
    """Constant prices should produce FLAT labels."""
    from src.features.labels import generate_labels
    n = 20
    dates = pd.bdate_range("2024-01-02", periods=n)
    df = pd.DataFrame({
        "timestamp": dates,
        "close": [470.0] * n,
    })
    labels = generate_labels(df, lookahead=4, flat_zone_bps=10)
    non_null = labels.dropna()
    assert (non_null == "FLAT").all()
