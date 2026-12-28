
"""Scoring methods for stock selection."""

import numpy as np
import pandas as pd
from pandas.api.types import is_numeric_dtype


def calculate_momentum_scores(
    prices: pd.DataFrame,
    period: int = 20,
) -> pd.DataFrame:
    """
    Calculate price momentum scores for stocks.

    The score is the percentage price change over the specified
    number of trading periods.

    Formulation
    -----------
    Score[t] = ((Close[t] / Close[t-period]) - 1) * 100

    Parameters
    ----------
    prices : pd.DataFrame
        Adjusted closing prices. Each column represents a stock
        and each row represents a trading date.

    period : int, default=20
        Number of trading periods used to calculate momentum.

    Returns
    -------
    pd.DataFrame
        Momentum scores in percentage units, with the same
        index and columns as the input DataFrame.

    Notes
    -----
    - Missing and non-finite prices are excluded.
    - Zero and negative prices are treated as invalid.
    - No forward or backward filling is performed.
    - The input DataFrame is not modified.
    """

    if not isinstance(prices, pd.DataFrame):
        raise TypeError("prices must be a pandas DataFrame.")

    if isinstance(period, bool) or not isinstance(period, int):
        raise TypeError("period must be an integer.")

    if period <= 0:
        raise ValueError("period must be greater than zero.")

    if not prices.index.is_unique:
        raise ValueError("prices index must be unique.")

    if not prices.columns.is_unique:
        raise ValueError("prices columns must be unique.")

    if not prices.index.is_monotonic_increasing:
        raise ValueError("prices index must be sorted in ascending order.")

    for column in prices.columns:
        if not is_numeric_dtype(prices[column].dtype):
            raise TypeError(
                f"Price column '{column}' must have numeric dtype."
            )

    # Convert prices to floating-point values.
    numeric_prices = prices.astype(float)

    # Exclude non-finite, zero, and negative prices.
    valid_prices = numeric_prices.where(
        np.isfinite(numeric_prices) & (numeric_prices > 0)
    )

    # Calculate percentage change without filling missing values.
    scores = valid_prices.pct_change(
        periods=period,
        fill_method=None,
    ) * 100

    scores.index = prices.index
    scores.columns = prices.columns
    scores.index.name = prices.index.name
    scores.columns.name = prices.columns.name

    return scores
