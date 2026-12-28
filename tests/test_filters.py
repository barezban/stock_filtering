
import numpy as np
import pandas as pd
import pytest

from src.filters import (
    rsi_filter,
    macd_filter,
    stochastic_filter,
    combine_filters,
)


@pytest.fixture
def sample_data():
    """Create sample OHLC data."""

    np.random.seed(42)

    size = 200

    close = 100 + np.cumsum(
        np.random.normal(0, 2, size)
    )

    high = close + np.random.uniform(1, 3, size)
    low = close - np.random.uniform(1, 3, size)

    return pd.DataFrame(
        {
            "open": close,
            "high": high,
            "low": low,
            "close": close,
        },
        index=pd.date_range(
            "2025-01-01",
            periods=size,
            freq="D",
        ),
    )


# ==================================================
# RSI Filter Tests
# ==================================================

def test_rsi_filter_output(sample_data):
    """Test RSI filter output structure."""

    result = rsi_filter(sample_data)

    assert isinstance(result, pd.Series)
    assert result.dtype == bool
    assert result.name == "signal"
    assert result.index.equals(sample_data.index)


def test_rsi_filter_above_threshold():
    """Test RSI filter with continuously rising prices."""

    data = pd.DataFrame({
        "close": np.arange(100, 150, dtype=float),
    })

    result = rsi_filter(
        data,
        length=14,
        threshold=50,
        rising=False,
    )

    assert result.iloc[:14].eq(False).all()
    assert result.iloc[14:].all()


def test_rsi_filter_rising():
    """Test RSI rising condition."""

    data = pd.DataFrame({
        "close": [
            100, 101, 100, 102, 101,
            103, 102, 105, 104, 108,
            107, 112, 111, 117, 116,
            123, 122, 130, 129, 138,
            137, 147, 146, 157, 156,
            168, 167, 179, 178, 191,
        ],
    })

    rsi = rsi_filter(
        data,
        length=5,
        threshold=0,
        rising=False,
    )

    rising = rsi_filter(
        data,
        length=5,
        threshold=0,
        rising=True,
    )

    assert (rising <= rsi).all()
    assert rising.any()


def test_rsi_filter_invalid_threshold(sample_data):
    """Test invalid RSI thresholds."""

    for threshold in [-1, 101, np.inf, "50", True]:
        with pytest.raises(ValueError):
            rsi_filter(
                sample_data,
                threshold=threshold,
            )


def test_rsi_filter_invalid_rising(sample_data):
    """Test invalid rising parameter."""

    with pytest.raises(TypeError):
        rsi_filter(sample_data, rising=1)


# ==================================================
# MACD Filter Tests
# ==================================================

def test_macd_filter_output(sample_data):
    """Test MACD filter output structure."""

    result = macd_filter(sample_data)

    assert isinstance(result, pd.Series)
    assert result.dtype == bool
    assert result.name == "signal"
    assert result.index.equals(sample_data.index)


def test_macd_crossover():
    """Test detection of bullish MACD crossovers."""

    # Prices first decline and then rise.
    close = np.concatenate([
        np.linspace(150, 90, 60),
        np.linspace(90, 180, 100),
    ])

    data = pd.DataFrame({"close": close})

    result = macd_filter(
        data,
        fast=5,
        slow=15,
        signal=5,
        condition="crossover",
    )

    assert result.any()


def test_macd_above_condition():
    """Test MACD above Signal condition."""

    close = np.linspace(100, 200, 100)

    data = pd.DataFrame({"close": close})

    result = macd_filter(
        data,
        fast=5,
        slow=15,
        signal=5,
        condition="above",
    )

    assert result.any()


def test_macd_below_condition():
    """Test MACD below Signal condition."""

    close = np.linspace(200, 100, 100)

    data = pd.DataFrame({"close": close})

    result = macd_filter(
        data,
        fast=5,
        slow=15,
        signal=5,
        condition="below",
    )

    assert result.any()


def test_macd_invalid_condition(sample_data):
    """Test invalid MACD condition."""

    with pytest.raises(ValueError):
        macd_filter(
            sample_data,
            condition="invalid",
        )


# ==================================================
# Stochastic Filter Tests
# ==================================================

def test_stochastic_filter_output(sample_data):
    """Test Stochastic filter output structure."""

    result = stochastic_filter(sample_data)

    assert isinstance(result, pd.Series)
    assert result.dtype == bool
    assert result.name == "signal"
    assert result.index.equals(sample_data.index)


def test_stochastic_crossover():
    """Test Stochastic bullish crossover detection."""

    # Oscillating prices create multiple stochastic crossings.
    close = (
        100
        + 15 * np.sin(np.arange(150) * 0.25)
    )

    data = pd.DataFrame({
        "close": close,
        "high": close + 2,
        "low": close - 2,
    })

    result = stochastic_filter(
        data,
        k=14,
        d=3,
        smooth_k=3,
        condition="crossover",
    )

    assert result.any()


def test_stochastic_threshold():
    """Test Stochastic threshold restriction."""

    close = (
        100
        + 15 * np.sin(np.arange(150) * 0.25)
    )

    data = pd.DataFrame({
        "close": close,
        "high": close + 2,
        "low": close - 2,
    })

    unrestricted = stochastic_filter(data)

    restricted = stochastic_filter(
        data,
        threshold=50,
    )

    assert (restricted <= unrestricted).all()


def test_stochastic_above_below():
    """Test Stochastic above and below conditions."""

    close = (
        100
        + 15 * np.sin(np.arange(150) * 0.25)
    )

    data = pd.DataFrame({
        "close": close,
        "high": close + 2,
        "low": close - 2,
    })

    above = stochastic_filter(
        data,
        condition="above",
    )

    below = stochastic_filter(
        data,
        condition="below",
    )

    assert above.any()
    assert below.any()

    assert not (above & below).any()


def test_stochastic_invalid_threshold(sample_data):
    """Test invalid Stochastic thresholds."""

    for threshold in [-1, 101, np.inf, "50", True]:
        with pytest.raises(ValueError):
            stochastic_filter(
                sample_data,
                threshold=threshold,
            )


# ==================================================
# Combined Filters Tests
# ==================================================

@pytest.fixture
def sample_signals():
    """Create sample Boolean signals."""

    index = pd.date_range(
        "2025-01-01",
        periods=5,
        freq="D",
    )

    first = pd.Series(
        [True, True, False, False, True],
        index=index,
    )

    second = pd.Series(
        [True, False, True, False, True],
        index=index,
    )

    third = pd.Series(
        [False, True, True, False, False],
        index=index,
    )

    return first, second, third


def test_combine_filters_and(sample_signals):
    """Test AND combination."""

    first, second, third = sample_signals

    result = combine_filters(
        first,
        second,
        third,
        operator="and",
    )

    expected = pd.Series(
        [False, False, False, False, False],
        index=first.index,
        name="signal",
    )

    pd.testing.assert_series_equal(result, expected)


def test_combine_filters_or(sample_signals):
    """Test OR combination."""

    first, second, third = sample_signals

    result = combine_filters(
        first,
        second,
        third,
        operator="or",
    )

    expected = pd.Series(
        [True, True, True, False, True],
        index=first.index,
        name="signal",
    )

    pd.testing.assert_series_equal(result, expected)


def test_combine_filters_single_signal(sample_signals):
    """Test combining a single signal."""

    first, _, _ = sample_signals

    result = combine_filters(first)

    expected = first.rename("signal")

    pd.testing.assert_series_equal(result, expected)


def test_combine_filters_empty():
    """Test combining without signals."""

    with pytest.raises(ValueError):
        combine_filters()


def test_combine_filters_invalid_operator(sample_signals):
    """Test invalid logical operator."""

    first, second, _ = sample_signals

    with pytest.raises(ValueError):
        combine_filters(
            first,
            second,
            operator="xor",
        )


def test_combine_filters_different_indexes(sample_signals):
    """Test combining signals with different indexes."""

    first, second, _ = sample_signals

    second.index = second.index + pd.Timedelta(days=1)

    with pytest.raises(ValueError, match="different index"):
        combine_filters(first, second)


def test_combine_filters_non_boolean(sample_signals):
    """Test rejection of non-Boolean signals."""

    first, _, _ = sample_signals

    invalid = first.astype(int)

    with pytest.raises(TypeError):
        combine_filters(first, invalid)


def test_combine_filters_nan(sample_signals):
    """Test NaN values are treated as False."""

    first, _, _ = sample_signals

    first = first.astype("boolean")
    first.iloc[0] = pd.NA

    result = combine_filters(first)

    assert result.iloc[0] == False
    assert result.dtype == bool


# ==================================================
# Common Filter Tests
# ==================================================

@pytest.mark.parametrize(
    "filter_function",
    [
        rsi_filter,
        macd_filter,
        stochastic_filter,
    ],
)
def test_filter_does_not_modify_input(
    sample_data,
    filter_function,
):
    """Test filters do not modify input data."""

    original = sample_data.copy(deep=True)

    filter_function(sample_data)

    pd.testing.assert_frame_equal(
        sample_data,
        original,
    )


@pytest.mark.parametrize(
    "filter_function",
    [
        rsi_filter,
        macd_filter,
        stochastic_filter,
    ],
)
def test_filter_output_contains_no_nan(
    sample_data,
    filter_function,
):
    """Test filter outputs contain only Boolean values."""

    result = filter_function(sample_data)

    assert result.notna().all()
    assert result.dtype == bool
