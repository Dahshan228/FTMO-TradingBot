import numpy as np
import pandas as pd


def generate_labels(
    bars: pd.DataFrame,
    lookahead: int = 4,
    flat_zone_bps: float = 10,
) -> pd.Series:
    """Generate UP/FLAT/DOWN labels based on forward-looking returns.

    Args:
        bars: DataFrame with 'close' column.
        lookahead: Number of bars to look ahead for return calculation.
        flat_zone_bps: Basis points threshold for FLAT classification.
                       Returns within ±flat_zone_bps are labeled FLAT.

    Returns:
        Series of labels ("UP", "FLAT", "DOWN") with NaN for last `lookahead` rows.
    """
    close = bars["close"].values
    n = len(close)
    labels = pd.Series([np.nan] * n, dtype=object, name="label")

    threshold = flat_zone_bps / 10_000  # Convert bps to decimal

    for i in range(n - lookahead):
        future_return = (close[i + lookahead] - close[i]) / close[i]

        if future_return > threshold:
            labels.iloc[i] = "UP"
        elif future_return < -threshold:
            labels.iloc[i] = "DOWN"
        else:
            labels.iloc[i] = "FLAT"

    return labels
