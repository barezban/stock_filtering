
import numpy as np
import pandas as pd
import pytest

from src.indicators import (
    calculate_rsi,
    calculate_macd,
    calculate_stochastic,
)


# ==================================================
# Fixtures
# ==================================================

@pytest.fixture
def sample_data():
    """Create sample OHLCV data for indicator testing."""

    np.random.seed(42)

    size = 100

    close = 100 + np.cumsum(
        np.random.normal(0, 2, size)
    )

    high = close + np.random.uniform(1, 3, size)
    low = close - np.random.uniform(1, 3, size)

    return pd.DataFrame(
        {
            "open": close + np.random.normal(0, 0.5, size),
            "high": high,
            "low": low,
            "close": close,
            "volume": np.random.randint(1000, 10000, size),
        },
        index=pd.date_range(
            "2025-01-01",
            periods=size,
            freq="D",
        ),
    )


# ==================================================
# RSI Tests
# ==================================================

def test_rsi_output(sample_data):
    """Test RSI output type, name and index."""

    result = calculate_rsi(sample_data)

    assert isinstance(result, pd.Series)
    assert result.name == "rsi"
    assert result.index.equals(sample_data.index)


def test_rsi_range(sample_data):
    """Test RSI values are within 0 and 100."""

    result = calculate_rsi(sample_data)

    valid = result.dropna()

    assert (valid >= 0).all()
    assert (valid <= 100).all()


def test_rsi_initial_nan(sample_data):
    """Test RSI warm-up period."""

    length = 14

    result = calculate_rsi(
        sample_data,
        length=length,
    )

    assert result.iloc[:length].isna().all()
    assert result.iloc[length:].notna().all()


def test_rsi_flat_prices():
    """Test RSI when prices remain constant."""

    data = pd.DataFrame({
        "close": [100.0] * 30,
    })

    result = calculate_rsi(data)

    assert (result.dropna() == 50).all()


def test_rsi_only_gains():
    """Test RSI when all price changes are positive."""

    data = pd.DataFrame({
        "close": np.arange(100, 130, dtype=float),
    })

    result = calculate_rsi(data)

    assert (result.dropna() == 100).all()


def test_rsi_only_losses():
    """Test RSI when all price changes are negative."""

    data = pd.DataFrame({
        "close": np.arange(130, 100, -1, dtype=float),
    })

    result = calculate_rsi(data)

    assert (result.dropna() == 0).all()


def test_rsi_wilder_calculation():
    """Test RSI against an independent Wilder calculation."""

    close = pd.Series(
        [10, 12, 11, 13, 12, 14, 13, 15, 14, 16, 15],
        dtype=float,
    )

    length = 3

    data = pd.DataFrame({"close": close})

    result = calculate_rsi(data, length=length)

    delta = close.diff()

    gains = delta.clip(lower=0).to_numpy()
    losses = (-delta.clip(upper=0)).to_numpy()

    avg_gain = np.mean(gains[1:length + 1])
    avg_loss = np.mean(losses[1:length + 1])

    expected = []

    for i in range(length, len(close)):
        if i > length:
            avg_gain = (
                avg_gain * (length - 1) + gains[i]
            ) / length

            avg_loss = (
                avg_loss * (length - 1) + losses[i]
            ) / length

        if avg_gain == 0 and avg_loss == 0:
            value = 50.0
        elif avg_loss == 0:
            value = 100.0
        elif avg_gain == 0:
            value = 0.0
        else:
            value = 100 - 100 / (
                1 + avg_gain / avg_loss
            )

        expected.append(value)

    np.testing.assert_allclose(
        result.iloc[length:].to_numpy(),
        expected,
        rtol=1e-10,
    )


def test_rsi_invalid_length(sample_data):
    """Test invalid RSI periods."""

    for length in [0, -1, 1.5, True]:
        with pytest.raises(ValueError):
            calculate_rsi(sample_data, length=length)


# ==================================================
# MACD Tests
# ==================================================

def test_macd_output(sample_data):
    """Test MACD output structure."""

    result = calculate_macd(sample_data)

    assert isinstance(result, pd.DataFrame)

    assert list(result.columns) == [
        "macd",
        "signal",
        "histogram",
    ]

    assert result.index.equals(sample_data.index)


def test_macd_histogram_calculation(sample_data):
    """Test histogram equals MACD minus Signal."""

    result = calculate_macd(sample_data)

    valid = result.dropna()

    np.testing.assert_allclose(
        valid["histogram"],
        valid["macd"] - valid["signal"],
    )


def test_macd_warmup(sample_data):
    """Test MACD initial NaN values."""

    fast = 12
    slow = 26
    signal = 9

    result = calculate_macd(
        sample_data,
        fast=fast,
        slow=slow,
        signal=signal,
    )

    # First valid MACD value is at position slow - 1.
    assert result["macd"].iloc[:slow - 1].isna().all()

    # First valid Signal and Histogram values:
    first_signal = slow + signal - 2

    assert result["signal"].iloc[:first_signal].isna().all()
    assert result["signal"].iloc[first_signal:].notna().all()


def test_macd_calculation(sample_data):
    """Test MACD against independently calculated EMAs."""

    close = sample_data["close"]

    fast_ema = close.ewm(
        span=12,
        adjust=False,
        min_periods=12,
    ).mean()

    slow_ema = close.ewm(
        span=26,
        adjust=False,
        min_periods=26,
    ).mean()

    expected_macd = fast_ema - slow_ema

    result = calculate_macd(sample_data)

    pd.testing.assert_series_equal(
        result["macd"],
        expected_macd.rename("macd"),
    )


def test_macd_invalid_parameters(sample_data):
    """Test invalid MACD parameters."""

    invalid_parameters = [
        {"fast": 0},
        {"slow": 0},
        {"signal": 0},
        {"fast": 26, "slow": 26},
        {"fast": 30, "slow": 26},
        {"fast": 1.5},
        {"signal": True},
    ]

    for parameters in invalid_parameters:
        with pytest.raises(ValueError):
            calculate_macd(sample_data, **parameters)


# ==================================================
# Stochastic Tests
# ==================================================

def test_stochastic_output(sample_data):
    """Test Stochastic output structure."""

    result = calculate_stochastic(sample_data)

    assert isinstance(result, pd.DataFrame)

    assert list(result.columns) == ["k", "d"]

    assert result.index.equals(sample_data.index)


def test_stochastic_range(sample_data):
    """Test Stochastic values are within 0 and 100."""

    result = calculate_stochastic(sample_data)

    for column in ["k", "d"]:
        valid = result[column].dropna()

        assert (valid >= 0).all()
        assert (valid <= 100).all()


def test_stochastic_warmup(sample_data):
    """Test Stochastic initial NaN values."""

    k = 14
    smooth_k = 3
    d = 3

    result = calculate_stochastic(
        sample_data,
        k=k,
        smooth_k=smooth_k,
        d=d,
    )

    first_k = k + smooth_k - 2
    first_d = first_k + d - 1

    assert result["k"].iloc[:first_k].isna().all()
    assert result["k"].iloc[first_k:].notna().all()

    assert result["d"].iloc[:first_d].isna().all()
    assert result["d"].iloc[first_d:].notna().all()


def test_stochastic_calculation(sample_data):
    """Test Stochastic calculations independently."""

    high = sample_data["high"]
    low = sample_data["low"]
    close = sample_data["close"]

    highest_high = high.rolling(14).max()
    lowest_low = low.rolling(14).min()

    raw_k = (
        100 * (close - lowest_low)
        / (highest_high - lowest_low)
    )

    expected_k = raw_k.rolling(3).mean()
    expected_d = expected_k.rolling(3).mean()

    result = calculate_stochastic(sample_data)

    pd.testing.assert_series_equal(
        result["k"],
        expected_k.rename("k"),
    )

    pd.testing.assert_series_equal(
        result["d"],
        expected_d.rename("d"),
    )


def test_stochastic_flat_range():
    """Test Stochastic when high and low are equal."""

    data = pd.DataFrame({
        "high": [100.0] * 30,
        "low": [100.0] * 30,
        "close": [100.0] * 30,
    })

    result = calculate_stochastic(data)

    assert result.isna().all().all()


def test_stochastic_invalid_parameters(sample_data):
    """Test invalid Stochastic parameters."""

    invalid_parameters = [
        {"k": 0},
        {"d": 0},
        {"smooth_k": 0},
        {"k": -1},
        {"d": 1.5},
        {"smooth_k": True},
    ]

    for parameters in invalid_parameters:
        with pytest.raises(ValueError):
            calculate_stochastic(sample_data, **parameters)


def test_stochastic_invalid_price_range(sample_data):
    """Test invalid OHLC price relationships."""

    data = sample_data.copy()

    data.iloc[10, data.columns.get_loc("high")] = 1

    with pytest.raises(ValueError, match="High prices"):
        calculate_stochastic(data)


# ==================================================
# Common Validation Tests
# ==================================================

@pytest.mark.parametrize(
    "indicator",
    [
        calculate_rsi,
        calculate_macd,
        calculate_stochastic,
    ],
)
def test_indicator_does_not_modify_input(
    sample_data,
    indicator,
):
    """Test that indicators do not modify input DataFrame."""

    original = sample_data.copy(deep=True)

    indicator(sample_data)

    pd.testing.assert_frame_equal(
        sample_data,
        original,
    )


@pytest.mark.parametrize(
    "indicator",
    [
        calculate_rsi,
        calculate_macd,
        calculate_stochastic,
    ],
)
def test_indicator_preserves_index(
    sample_data,
    indicator,
):
    """Test that indicator output preserves the input index."""

    result = indicator(sample_data)

    assert result.index.equals(sample_data.index)


@pytest.mark.parametrize(
    "indicator",
    [
        calculate_rsi,
        calculate_macd,
        calculate_stochastic,
    ],
)
def test_indicator_empty_data(indicator):
    """Test handling empty DataFrames."""

    with pytest.raises(ValueError, match="empty"):
        indicator(pd.DataFrame())


def test_rsi_missing_column():
    """Test RSI with missing input column."""

    data = pd.DataFrame({
        "open": [100, 101, 102],
    })

    with pytest.raises(ValueError, match="Missing required columns"):
        calculate_rsi(data)


def test_macd_missing_values(sample_data):
    """Test MACD with missing closing prices."""

    data = sample_data.copy()
    data.loc[data.index[10], "close"] = np.nan

    with pytest.raises(ValueError, match="missing values"):
        calculate_macd(data)


def test_stochastic_missing_values(sample_data):
    """Test Stochastic with missing prices."""

    data = sample_data.copy()
    data.loc[data.index[10], "low"] = np.nan

    with pytest.raises(ValueError, match="missing values"):
        calculate_stochastic(data)


def test_indicator_non_numeric_input():
    """Test rejection of non-numeric price columns."""

    data = pd.DataFrame({
        "close": ["100", "101", "102"],
    })

    with pytest.raises(TypeError):
        calculate_rsi(data)
