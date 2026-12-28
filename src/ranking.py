
"""Ranking of stock entry signals."""

import numpy as np
import pandas as pd
from pandas.api.types import is_bool_dtype, is_numeric_dtype


def rank_signals(
    signals: pd.DataFrame,
    scores: pd.DataFrame,
    top_n: int = 3,
) -> pd.DataFrame:
    """
    Select the top-ranked stocks among those with entry signals.

    Ranking is performed independently for each date. Higher scores
    receive higher priority.

    Parameters
    ----------
    signals : pd.DataFrame
        Boolean entry signals. Rows represent dates and columns
        represent stock symbols.

    scores : pd.DataFrame
        Numeric ranking scores with the same index and columns
        as signals. Higher values indicate higher priority.

    top_n : int, default=3
        Maximum number of stocks to select per date.

    Returns
    -------
    pd.DataFrame
        Boolean DataFrame indicating selected stocks. Its index
        and columns are identical to those of signals.

    Notes
    -----
    - Stocks without an entry signal are not ranked.
    - NaN and infinite scores are excluded.
    - Ties are resolved by the original column order.
    """

    # Validate input types
    if not isinstance(signals, pd.DataFrame):
        raise TypeError("signals must be a pandas DataFrame.")

    if not isinstance(scores, pd.DataFrame):
        raise TypeError("scores must be a pandas DataFrame.")

    # Validate top_n
    if isinstance(top_n, bool) or not isinstance(top_n, int):
        raise TypeError("top_n must be an integer.")

    if top_n <= 0:
        raise ValueError("top_n must be greater than zero.")

    # Validate DataFrame dimensions and labels
    if not signals.index.is_unique:
        raise ValueError("signals index must be unique.")

    if not signals.columns.is_unique:
        raise ValueError("signals columns must be unique.")

    if not scores.index.is_unique:
        raise ValueError("scores index must be unique.")

    if not scores.columns.is_unique:
        raise ValueError("scores columns must be unique.")

    if not signals.index.equals(scores.index):
        raise ValueError("signals and scores must have identical indexes.")

    if not signals.columns.equals(scores.columns):
        raise ValueError("signals and scores must have identical columns.")

    # Validate signal columns
    for column in signals.columns:
        if not is_bool_dtype(signals[column].dtype):
            raise TypeError(
                f"Signal column '{column}' must have boolean dtype."
            )

    # Validate score columns
    for column in scores.columns:
        if not is_numeric_dtype(scores[column].dtype):
            raise TypeError(
                f"Score column '{column}' must have numeric dtype."
            )

    # Treat missing signals as False
    valid_signals = signals.fillna(False).astype(bool)

    # Convert scores to floating-point values
    numeric_scores = scores.astype(float)

    # Exclude NaN and infinite scores
    finite_scores = numeric_scores.where(
        np.isfinite(numeric_scores)
    )

    # Only rank stocks with valid entry signals and valid scores
    eligible_scores = finite_scores.where(valid_signals)

    # Rank independently for each date
    # method="first" resolves ties based on column order
    ranks = eligible_scores.rank(
        axis=1,
        method="first",
        ascending=False,
    )

    # Select the top N stocks
    selected = ranks.le(top_n).fillna(False).astype(bool)

    selected.index = signals.index
    selected.columns = signals.columns
    selected.index.name = signals.index.name
    selected.columns.name = signals.columns.name

    return selected
