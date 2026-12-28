
"""Technical indicators for historical stock price data."""

import numpy as np
import pandas as pd


def _validate_input(data, required_columns):
    """
    Validate the input DataFrame.

    Parameters
    ----------
    data : pd.DataFrame
        Historical stock price data.
    required_columns : list[str]
        Required columns for indicator calculation.

    Raises
    ------
    TypeError
        If input is not a pandas DataFrame.
    ValueError
        If required columns are missing or input data is invalid.
    """

    if not isinstance(data, pd.DataFrame):
        raise TypeError("Input data must be a pandas DataFrame.")

    if data.empty:
        raise ValueError("Input DataFrame is empty.")

    missing_columns = set(required_columns) - set(data.columns)

    if missing_columns:
        raise ValueError(
            f"Missing required columns: {sorted(missing_columns)}"
        )

    if not data.index.is_unique:
        raise ValueError("DataFrame index contains duplicate values.")

    for column in required_columns:
        if not pd.api.types.is_numeric_dtype(data[column]):
            raise TypeError(
                f"Column '{column}' must contain numeric values."
            )

        if np.isinf(data[column].dropna()).any():
            raise ValueError(
                f"Column '{column}' contains infinite values."
            )


def calculate_rsi(data, length=14, column="close"):
    """
    Calculate Relative Strength Index (RSI) using Wilder's smoothing.

    Description
    -----------
    RSI measures the magnitude of recent price changes to evaluate
    overbought and oversold conditions.

    Formulation
    -----------
    Change = Close.diff()

    Gain = max(Change, 0)
    Loss = max(-Change, 0)

    Initial average gain/loss:
        SMA of the first `length` gains/losses.

    Subsequent average gain/loss:
        Wilder's smoothing.

    RSI = 100 - 100 / (1 + Average Gain / Average Loss)

    Parameters
    ----------
    data : pd.DataFrame
        Historical stock price data.
    length : int, default 14
        RSI calculation period.
    column : str, default "close"
        Price column used for calculation.

    Returns
    -------
    pd.Series
        RSI values indexed like the input DataFrame.
    """

    if not isinstance(length, int) or isinstance(length, bool) or length < 1:
        raise ValueError("length must be a positive integer.")

    _validate_input(data, [column])

    close = data[column].astype(float)

    if close.isna().any():
        raise ValueError(
            f"Column '{column}' contains missing values."
        )

    delta = close.diff()

    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)

    # Initialize average gain and loss using SMA.
    avg_gain = gain.rolling(
        window=length,
        min_periods=length,
    ).mean()

    avg_loss = loss.rolling(
        window=length,
        min_periods=length,
    ).mean()

    # Apply Wilder's smoothing after initialization.
    avg_gain = avg_gain.copy()
    avg_loss = avg_loss.copy()

    for i in range(length + 1, len(data)):
        avg_gain.iloc[i] = (
            avg_gain.iloc[i - 1] * (length - 1)
            + gain.iloc[i]
        ) / length

        avg_loss.iloc[i] = (
            avg_loss.iloc[i - 1] * (length - 1)
            + loss.iloc[i]
        ) / length

    # Calculate RSI with explicit handling of zero gains/losses.
    rsi = pd.Series(
        np.nan,
        index=data.index,
        dtype=float,
        name="rsi",
    )

    valid = avg_gain.notna() & avg_loss.notna()

    both_zero = valid & (avg_gain == 0) & (avg_loss == 0)
    no_loss = valid & (avg_loss == 0) & (avg_gain > 0)
    no_gain = valid & (avg_gain == 0) & (avg_loss > 0)
    normal = valid & (avg_gain > 0) & (avg_loss > 0)

    rsi.loc[both_zero] = 50.0
    rsi.loc[no_loss] = 100.0
    rsi.loc[no_gain] = 0.0

    rs = avg_gain.loc[normal] / avg_loss.loc[normal]

    rsi.loc[normal] = 100 - (100 / (1 + rs))

    return rsi


def calculate_macd(
    data,
    fast=12,
    slow=26,
    signal=9,
    column="close",
):
    """
    Calculate Moving Average Convergence Divergence (MACD).

    Description
    -----------
    MACD measures the relationship between two exponential
    moving averages of price.

    Formulation
    -----------
    MACD = EMA(fast) - EMA(slow)

    Signal = EMA(MACD, signal)

    Histogram = MACD - Signal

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
    column : str, default "close"
        Price column used for calculation.

    Returns
    -------
    pd.DataFrame
        DataFrame containing macd, signal and histogram.
    """

    periods = {
        "fast": fast,
        "slow": slow,
        "signal": signal,
    }

    for name, period in periods.items():
        if (
            not isinstance(period, int)
            or isinstance(period, bool)
            or period < 1
        ):
            raise ValueError(
                f"{name} must be a positive integer."
            )

    if fast >= slow:
        raise ValueError("fast period must be smaller than slow period.")

    _validate_input(data, [column])

    close = data[column].astype(float)

    if close.isna().any():
        raise ValueError(
            f"Column '{column}' contains missing values."
        )

    fast_ema = close.ewm(
        span=fast,
        adjust=False,
        min_periods=fast,
    ).mean()

    slow_ema = close.ewm(
        span=slow,
        adjust=False,
        min_periods=slow,
    ).mean()

    macd_line = fast_ema - slow_ema

    signal_line = macd_line.ewm(
        span=signal,
        adjust=False,
        min_periods=signal,
    ).mean()

    histogram = macd_line - signal_line

    return pd.DataFrame(
        {
            "macd": macd_line,
            "signal": signal_line,
            "histogram": histogram,
        },
        index=data.index,
    )


def calculate_stochastic(
    data,
    k=14,
    d=3,
    smooth_k=3,
):
    """
    Calculate Stochastic Oscillator.

    Description
    -----------
    Stochastic compares the closing price with the price range
    over a specified period.

    Formulation
    -----------
    Raw K = 100 * (Close - Lowest Low) /
                  (Highest High - Lowest Low)

    K = SMA(Raw K, smooth_k)

    D = SMA(K, d)

    Parameters
    ----------
    data : pd.DataFrame
        Historical stock price data.
    k : int, default 14
        Lookback period for highest high and lowest low.
    d : int, default 3
        Smoothing period for the D line.
    smooth_k : int, default 3
        Smoothing period for the K line.

    Returns
    -------
    pd.DataFrame
        DataFrame containing k and d values.
    """

    periods = {
        "k": k,
        "d": d,
        "smooth_k": smooth_k,
    }

    for name, period in periods.items():
        if (
            not isinstance(period, int)
            or isinstance(period, bool)
            or period < 1
        ):
            raise ValueError(
                f"{name} must be a positive integer."
            )

    _validate_input(data, ["high", "low", "close"])

    high = data["high"].astype(float)
    low = data["low"].astype(float)
    close = data["close"].astype(float)

    if data[["high", "low", "close"]].isna().any().any():
        raise ValueError(
            "High, low and close columns must not contain missing values."
        )

    if (high < low).any():
        raise ValueError("High prices cannot be lower than low prices.")

    if ((close > high) | (close < low)).any():
        raise ValueError(
            "Close prices must be between high and low prices."
        )

    highest_high = high.rolling(
        window=k,
        min_periods=k,
    ).max()

    lowest_low = low.rolling(
        window=k,
        min_periods=k,
    ).min()

    price_range = highest_high - lowest_low

    raw_k = (
        100 * (close - lowest_low) / price_range
    ).where(price_range != 0)

    k_line = raw_k.rolling(
        window=smooth_k,
        min_periods=smooth_k,
    ).mean()

    d_line = k_line.rolling(
        window=d,
        min_periods=d,
    ).mean()

    return pd.DataFrame(
        {
            "k": k_line,
            "d": d_line,
        },
        index=data.index,
    )
