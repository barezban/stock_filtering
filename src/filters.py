
"""Technical filters for identifying stock entry signals."""

import numpy as np
import pandas as pd

from src.indicators import (
    calculate_rsi,
    calculate_macd,
    calculate_stochastic,
)

from src import utils

def _validate_threshold(threshold, name="threshold"):
    """Validate an oscillator threshold."""

    if (
        not isinstance(threshold, (int, float))
        or isinstance(threshold, bool)
        or not np.isfinite(threshold)
        or not 0 <= threshold <= 100
    ):
        raise ValueError(
            f"{name} must be a number between 0 and 100."
        )


def _validate_condition(condition, allowed):
    """Validate a filter condition."""

    if condition not in allowed:
        raise ValueError(
            f"Invalid condition '{condition}'. "
            f"Allowed values: {sorted(allowed)}"
        )


def _make_signal(condition, index):
    """Create a Boolean signal Series with a consistent structure."""

    return (
        condition
        .fillna(False)
        .astype(bool)
        .rename("signal")
        .reindex(index, fill_value=False)
    )

def rsi_filter(
    data,
    length=14,
    rolling_window: int=5,
    column="close",
):
    """
    Generate entry signals based on RSI.

    Description
    -----------
    Identifies stocks with RSI above a specified threshold.
    Optionally requires RSI to be rising.

    Formulation
    -----------
    RSI > threshold

    If rising=True:
        RSI[t] > RSI[t-1]

    Parameters
    ----------
    data : pd.DataFrame
        Historical stock price data.
    length : int, default 14
        RSI calculation period.
    rolling_window : float, default 50
        Minimum RSI threshold.
    column : str, default "close"
        Price column used for RSI calculation.

    Returns
    -------
    pd.Series
        Boolean entry signals.
    """

    _validate_threshold(rolling_window)

    # if not isinstance(rising, bool):
    #     raise TypeError("rising must be a boolean.")

    rsi = calculate_rsi(
        data,
        length=length,
        column=column,
    )

    rsi_change = rsi.diff(1)
    rolling_slope = utils.rolling_slope(rsi, rolling_window)
    rolling_min = rsi.rolling(window=rolling_window).min()
    rolling_max = rsi.rolling(window=rolling_window).max()
    rolling_range = rolling_max - rolling_min

    signal = rsi <= 80
    signal &= rsi_change > 1.0
    signal &= rolling_slope > 0.0
    signal &= rolling_range >= 15

    return _make_signal(signal, data.index)


def macd_filter(
    data,
    fast=12,
    slow=26,
    signal=9,
    column="close",
):
    """
    Generate entry signals based on MACD.

    Description
    -----------
    Identifies bullish MACD conditions.

    Conditions
    ----------
    crossover:
        MACD crosses above Signal.

    above:
        MACD is above Signal.

    below:
        MACD is below Signal.

    Parameters
    ----------
    data : pd.DataFrame
        Historical stock price data.
    fast : int, default 12
        Fast EMA period.
    slow : int, default 26
        Slow EMA period.
    signal : int, default 9
        Signal EMA period.
    condition : str, default "crossover"
        MACD condition to evaluate.
    column : str, default "close"
        Price column used for calculation.

    Returns
    -------
    pd.Series
        Boolean entry signals.
    """

    # _validate_condition(
    #     condition,
    #     {"crossover", "above", "below"},
    # )

    macd = calculate_macd(
        data,
        fast=fast,
        slow=slow,
        signal=signal,
        column=column,
    )

    macd_line = macd["macd"]
    signal_line = macd["signal"]
    histogram = macd["histogram"]

    macd_line_change = macd_line.diff(1)
    signal_line_change = signal_line.diff(1)

    bull_cross = utils.cross_above(macd_line, signal_line)
    bars_since_bull_cross = utils.bars_since_event(bull_cross)

    bear_cross = utils.cross_below(macd_line, signal_line)
    bars_since_bear_cross = utils.bars_since_event(bear_cross)

    macd_line_rolling_slope = utils.rolling_slope(macd_line, 5)
    signal_line_rolling_slope = utils.rolling_slope(signal_line, 5)

    signal = bars_since_bull_cross < bars_since_bear_cross

    signal &= macd_line_rolling_slope > 0
    signal &= macd_line_change > 0

    signal &= signal_line_rolling_slope > 0
    signal &= signal_line_change > 0

    # signal &= histogram.rolling(window=5).min() > 0
    # signal &= histogram.diff().rolling(window=5).min() > 0

    return _make_signal(signal, data.index)


def stochastic_filter(
    data,
    k=14,
    d=3,
    smooth_k=3,
    condition="crossover",
    threshold=None,
):
    """
    Generate entry signals based on Stochastic Oscillator.

    Description
    -----------
    Identifies bullish Stochastic conditions.

    Conditions
    ----------
    crossover:
        K crosses above D.

    above:
        K is above D.

    below:
        K is below D.

    An optional threshold can restrict signals to cases where
    the current K value is below or equal to that threshold.

    Parameters
    ----------
    data : pd.DataFrame
        Historical stock price data.
    k : int, default 14
        Highest high / lowest low lookback period.
    d : int, default 3
        D line smoothing period.
    smooth_k : int, default 3
        K line smoothing period.
    condition : str, default "crossover"
        Stochastic condition to evaluate.
    threshold : float, optional
        Maximum allowed K value for a signal.

    Returns
    -------
    pd.Series
        Boolean entry signals.
    """

    _validate_condition(
        condition,
        {"crossover", "above", "below"},
    )

    if threshold is not None:
        _validate_threshold(threshold)

    stochastic = calculate_stochastic(
        data,
        k=k,
        d=d,
        smooth_k=smooth_k,
    )

    k_line = stochastic["k"]
    d_line = stochastic["d"]

    k_line_change = k_line.diff(1)
    d_line_change = d_line.diff(1)

    # signal = k_line > d_line
    # signal &= d_line_change > 0
    signal = k_line > 70
    # signal &= k_line_change >= 0

    return _make_signal(signal, data.index)


def combine_filters(*signals, operator="and"):
    """
    Combine multiple filter signals.

    Description
    -----------
    Combines Boolean signals using logical AND or OR.

    Parameters
    ----------
    *signals : pd.Series
        Boolean signals generated by filters.
    operator : str, default "and"
        Logical operator: "and" or "or".

    Returns
    -------
    pd.Series
        Combined Boolean signals.
    """

    _validate_condition(operator, {"and", "or"})

    if not signals:
        raise ValueError("At least one signal is required.")

    for i, signal in enumerate(signals):
        if not isinstance(signal, pd.Series):
            raise TypeError(
                f"Signal {i} must be a pandas Series."
            )

        if not signal.index.is_unique:
            raise ValueError(
                f"Signal {i} contains duplicate index values."
            )

        if not pd.api.types.is_bool_dtype(signal.dtype):
            raise TypeError(
                f"Signal {i} must have Boolean dtype."
            )

    reference_index = signals[0].index

    for i, signal in enumerate(signals[1:], start=1):
        if not signal.index.equals(reference_index):
            raise ValueError(
                f"Signal {i} has a different index."
            )

    result = signals[0].fillna(False).astype(bool)

    for signal in signals[1:]:
        signal = signal.fillna(False).astype(bool)

        if operator == "and":
            result = result & signal
        else:
            result = result | signal

    return _make_signal(result, reference_index)
