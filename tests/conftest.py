import tempfile
from pathlib import Path

import pandas as pd
import numpy as np
import pytest


@pytest.fixture
def sample_bars():
    """20 rows of realistic SPY daily bars."""
    np.random.seed(42)
    dates = pd.bdate_range("2024-01-02", periods=20)
    close = 470 + np.cumsum(np.random.randn(20) * 2)
    return pd.DataFrame({
        "timestamp": dates,
        "ticker": "SPY",
        "open": close - np.random.rand(20),
        "high": close + np.random.rand(20) * 2,
        "low": close - np.random.rand(20) * 2,
        "close": close,
        "volume": np.random.randint(50_000_000, 100_000_000, 20),
        "vwap": close + np.random.randn(20) * 0.1,
    })


@pytest.fixture
def tmp_db():
    """Temporary SQLite database path."""
    with tempfile.TemporaryDirectory() as d:
        yield str(Path(d) / "test.db")
