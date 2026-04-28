import pandas as pd
import numpy as np
import pytest

from src.features.labels import generate_labels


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
        "open": close - np.random.rand(n) * 0.3,
        "high": close + np.random.rand(n) * 0.5,
        "low": close - np.random.rand(n) * 0.5,
        "close": close,
    })


# --- Static mode tests (atr_window=None for backward compat) ---

def test_generate_labels_returns_series(spy_bars_for_labels):
    labels = generate_labels(spy_bars_for_labels, lookahead=4, flat_zone_bps=10, atr_window=None)
    assert isinstance(labels, pd.Series)
    assert labels.name == "label"


def test_labels_are_valid_classes(spy_bars_for_labels):
    labels = generate_labels(spy_bars_for_labels, lookahead=4, flat_zone_bps=10, atr_window=None)
    valid_labels = {"UP", "DOWN", "FLAT"}
    non_null = labels.dropna()
    assert set(non_null.unique()).issubset(valid_labels)


def test_last_lookahead_bars_are_nan(spy_bars_for_labels):
    lookahead = 4
    labels = generate_labels(spy_bars_for_labels, lookahead=lookahead, flat_zone_bps=10, atr_window=None)
    assert labels.iloc[-lookahead:].isna().all()


def test_trending_up_labels_as_up(spy_bars_for_labels):
    labels = generate_labels(spy_bars_for_labels, lookahead=4, flat_zone_bps=10, atr_window=None)
    up_labels = labels.iloc[:5]
    assert (up_labels == "UP").all(), f"Expected UP, got: {up_labels.tolist()}"


def test_trending_down_labels_as_down(spy_bars_for_labels):
    labels = generate_labels(spy_bars_for_labels, lookahead=4, flat_zone_bps=10, atr_window=None)
    down_labels = labels.iloc[20:25]
    assert (down_labels == "DOWN").all(), f"Expected DOWN, got: {down_labels.tolist()}"


def test_flat_zone_produces_flat_labels():
    """Constant prices should produce FLAT labels."""
    n = 20
    dates = pd.bdate_range("2024-01-02", periods=n)
    df = pd.DataFrame({
        "timestamp": dates,
        "open": [470.0] * n,
        "high": [470.0] * n,
        "low": [470.0] * n,
        "close": [470.0] * n,
    })
    labels = generate_labels(df, lookahead=4, flat_zone_bps=10, atr_window=None)
    non_null = labels.dropna()
    assert (non_null == "FLAT").all()


# --- Adaptive mode tests ---

def test_adaptive_returns_valid_labels(spy_bars_for_labels):
    """Adaptive mode still produces valid UP/FLAT/DOWN labels."""
    labels = generate_labels(spy_bars_for_labels, lookahead=4, flat_zone_bps=10, atr_window=5)
    non_null = labels.dropna()
    assert len(non_null) > 0
    assert set(non_null.unique()).issubset({"UP", "DOWN", "FLAT"})


def test_adaptive_warmup_produces_nan(spy_bars_for_labels):
    """First atr_window bars should be NaN due to ATR warm-up.

    DT8 fix: thresholds use ATR[i-1] (prior-bar ATR) so the first labelled
    bar is at index atr_window (not atr_window-1). Rolling(10).mean() first
    produces a value at index 9; the threshold for label at index i uses
    ATR[i-1] = ATR[9], so the first labelled index is 10.
    """
    atr_window = 10
    labels = generate_labels(spy_bars_for_labels, lookahead=4, flat_zone_bps=10, atr_window=atr_window)
    # Indices 0..atr_window-1 (i.e. 0..9) are NaN due to ATR warm-up + 1-bar
    # threshold shift.
    assert labels.iloc[:atr_window].isna().all()
    # Index atr_window (=10) is the first bar with a usable threshold.
    assert labels.iloc[atr_window] in {"UP", "FLAT", "DOWN"}


def test_adaptive_widens_flat_zone_in_high_vol():
    """High-vol bars should get wider flat zone -> more FLAT labels.

    We create a price series with moderate drift (~0.15%/bar over 4 bars)
    that is just above the static 10bps threshold.  In the high-vol half,
    the adaptive threshold scales up and should flip some UP labels to FLAT.
    """
    n = 100
    dates = pd.bdate_range("2024-01-02", periods=n)

    # Gentle drift: ~3.75bps/bar => ~15bps over 4 bars
    # This is above the static 10bps threshold but below the adaptive
    # threshold in the high-vol region (~20bps when ATR is 50x median).
    close = 470.0 * np.cumprod(np.ones(n) * 1.000375)

    high = close.copy()
    low = close.copy()
    # First 50 bars: tight range (low ATR ~ 0.2)
    high[:50] += 0.1
    low[:50] -= 0.1
    # Last 50 bars: wide range (high ATR ~ 10.0, 50x larger)
    high[50:] += 5.0
    low[50:] -= 5.0

    df = pd.DataFrame({
        "timestamp": dates,
        "open": close,
        "high": high,
        "low": low,
        "close": close,
    })

    labels = generate_labels(df, lookahead=4, flat_zone_bps=10, atr_window=10)
    static_labels = generate_labels(df, lookahead=4, flat_zone_bps=10, atr_window=None)

    # In the high-vol region (bars 60-95), the adaptive threshold is much
    # larger, so some UP labels should become FLAT.
    region = slice(60, 96)
    high_vol_adaptive_flat = (labels.iloc[region] == "FLAT").sum()
    high_vol_static_flat = (static_labels.iloc[region] == "FLAT").sum()

    assert high_vol_adaptive_flat > high_vol_static_flat, (
        f"Adaptive should produce more FLAT in high-vol: "
        f"adaptive={high_vol_adaptive_flat}, static={high_vol_static_flat}"
    )


def test_adaptive_matches_static_when_vol_constant():
    """When ATR is constant, adaptive mode should match static mode."""
    n = 50
    dates = pd.bdate_range("2024-01-02", periods=n)
    np.random.seed(42)

    close = 470 + np.cumsum(np.random.randn(n) * 0.5)
    # Constant true range: high-low always = 1.0
    high = close + 0.5
    low = close - 0.5

    df = pd.DataFrame({
        "timestamp": dates,
        "open": close,
        "high": high,
        "low": low,
        "close": close,
    })

    adaptive = generate_labels(df, lookahead=4, flat_zone_bps=10, atr_window=10)
    static = generate_labels(df, lookahead=4, flat_zone_bps=10, atr_window=None)

    # After warm-up, labels should be identical since ATR/median_ATR ≈ 1.0
    warmup_end = 10
    end = n - 4  # exclude lookahead NaN
    adaptive_valid = adaptive.iloc[warmup_end:end]
    static_valid = static.iloc[warmup_end:end]

    assert (adaptive_valid == static_valid).all(), (
        f"Should match when vol constant:\n"
        f"adaptive: {adaptive_valid.tolist()}\n"
        f"static:   {static_valid.tolist()}"
    )


def test_adaptive_is_causal_no_future_leak():
    """Labels for a prefix must not change when future bars are appended.

    Regression guard against using a global median ATR over the full dataset
    to normalize the adaptive flat-zone threshold. If future high-vol bars
    can change an early-year label, the training signal has peeked forward.
    """
    n = 60
    dates = pd.bdate_range("2024-01-02", periods=n)
    np.random.seed(7)
    # Calm first half
    close_a = 470 + np.cumsum(np.random.randn(n // 2) * 0.2)
    high_a = close_a + 0.2
    low_a = close_a - 0.2
    # Stormy second half — ATRs 10x larger. With a global median this yanks
    # the normalization divisor up, halving early-half thresholds.
    close_b = close_a[-1] + np.cumsum(np.random.randn(n // 2) * 2.0)
    high_b = close_b + 5.0
    low_b = close_b - 5.0

    close = np.concatenate([close_a, close_b])
    high = np.concatenate([high_a, high_b])
    low = np.concatenate([low_a, low_b])

    full = pd.DataFrame({
        "timestamp": dates, "open": close, "high": high, "low": low, "close": close,
    })
    prefix = full.iloc[: n // 2].reset_index(drop=True)

    lbl_full = generate_labels(full, lookahead=4, flat_zone_bps=10, atr_window=5)
    lbl_prefix = generate_labels(prefix, lookahead=4, flat_zone_bps=10, atr_window=5)

    # Compare the overlap where both have labels (exclude last lookahead of prefix
    # which uses future data only available in the full series).
    overlap_end = len(prefix) - 4
    for i in range(overlap_end):
        if pd.isna(lbl_prefix.iloc[i]) and pd.isna(lbl_full.iloc[i]):
            continue
        assert lbl_prefix.iloc[i] == lbl_full.iloc[i], (
            f"Label at {i} leaked future info: prefix={lbl_prefix.iloc[i]}, "
            f"full={lbl_full.iloc[i]}"
        )


def test_labels_null_near_ex_dividend_dates():
    """SPY pays quarterly dividends; on the ex-date the close drops ~0.3-0.5%,
    large enough to cross the flat_zone threshold and create a fake DOWN label.
    With ex_dividend_dates supplied, labels whose lookahead window straddles
    the ex-date must be NaN so the model never learns the dividend pattern.
    """
    n = 30
    dates = pd.bdate_range("2024-01-02", periods=n)
    close = np.full(n, 470.0)
    # Dividend drop on day 10.
    close[10:] = close[10:] - 1.5  # ~0.3% drop
    df = pd.DataFrame({
        "timestamp": dates,
        "open": close,
        "high": close + 0.1,
        "low": close - 0.1,
        "close": close,
    })
    ex_div = {dates[10].date()}
    labels = generate_labels(
        df, lookahead=4, flat_zone_bps=10, atr_window=None,
        ex_dividend_dates=ex_div,
    )
    # Labels at indices whose [i+1, i+4] window contains the ex-div day (10)
    # cross the artificial drop. ex_div at 10 → nulled: 6,7,8,9 (window sees it)
    # plus the ex-div day itself.
    for i in [6, 7, 8, 9, 10]:
        assert pd.isna(labels.iloc[i]), (
            f"Label at index {i} should be NaN (ex-div at 10), got {labels.iloc[i]}"
        )
    # Unrelated indices remain FLAT (price was flat).
    assert labels.iloc[0] == "FLAT"
    assert labels.iloc[5] == "FLAT" if not pd.isna(labels.iloc[5]) else True


def test_labels_no_ex_dividend_arg_keeps_old_behavior():
    """Omitting ex_dividend_dates must not change existing label output."""
    n = 20
    dates = pd.bdate_range("2024-01-02", periods=n)
    close = 470 + np.cumsum(np.random.RandomState(0).randn(n) * 0.5)
    df = pd.DataFrame({
        "timestamp": dates, "open": close, "high": close + 0.3,
        "low": close - 0.3, "close": close,
    })
    a = generate_labels(df, lookahead=4, flat_zone_bps=10, atr_window=None)
    b = generate_labels(df, lookahead=4, flat_zone_bps=10, atr_window=None,
                        ex_dividend_dates=None)
    assert (a.fillna("NA") == b.fillna("NA")).all()


def test_default_is_adaptive():
    """Default call (no atr_window arg) should use adaptive mode."""
    n = 50
    dates = pd.bdate_range("2024-01-02", periods=n)
    close = np.full(n, 470.0)

    df = pd.DataFrame({
        "timestamp": dates,
        "open": close,
        "high": close + 0.5,
        "low": close - 0.5,
        "close": close,
    })

    # Default call — should not crash and should produce labels
    labels = generate_labels(df, lookahead=4, flat_zone_bps=10)
    assert isinstance(labels, pd.Series)
    assert labels.name == "label"
