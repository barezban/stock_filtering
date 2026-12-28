
import numpy as np
import pandas as pd
import pytest

from src.scoring import calculate_momentum_scores


def test_calculate_momentum_scores():
    prices = pd.DataFrame(
        {
            "A": [100] * 20 + [110],
            "B": [100] * 20 + [90],
        }
    )

    result = calculate_momentum_scores(prices)

    assert result.iloc[-1]["A"] == pytest.approx(10.0)
    assert result.iloc[-1]["B"] == pytest.approx(-10.0)


def test_scores_are_nan_during_warmup():
    prices = pd.DataFrame(
        {"A": [100, 105, 110, 115, 120]}
    )

    result = calculate_momentum_scores(
        prices,
        period=3,
    )

    assert result["A"].iloc[:3].isna().all()
    assert result["A"].iloc[3] == pytest.approx(15.0)
    assert result["A"].iloc[4] == pytest.approx(
        (120 / 105 - 1) * 100
    )


def test_custom_period():
    prices = pd.DataFrame(
        {"A": [100, 110, 120, 130]}
    )

    result = calculate_momentum_scores(
        prices,
        period=2,
    )

    assert result["A"].iloc[2] == pytest.approx(20.0)
    assert result["A"].iloc[3] == pytest.approx(
        (130 / 110 - 1) * 100
    )


def test_missing_prices_are_not_filled():
    prices = pd.DataFrame(
        {
            "A": [100] * 20 + [np.nan],
        }
    )

    result = calculate_momentum_scores(prices)

    assert pd.isna(result.iloc[-1]["A"])


def test_invalid_prices_are_excluded():
    prices = pd.DataFrame(
        {
            "A": [100] * 20 + [0],
            "B": [100] * 20 + [-10],
            "C": [100] * 20 + [np.inf],
        }
    )

    result = calculate_momentum_scores(prices)

    assert result.iloc[-1].isna().all()


def test_non_numeric_column():
    prices = pd.DataFrame(
        {
            "A": [100, 110, 120],
            "B": ["100", "110", "120"],
        }
    )

    with pytest.raises(TypeError):
        calculate_momentum_scores(prices, period=1)


def test_invalid_period():
    prices = pd.DataFrame({"A": [100, 110, 120]})

    with pytest.raises(ValueError):
        calculate_momentum_scores(prices, period=0)

    with pytest.raises(ValueError):
        calculate_momentum_scores(prices, period=-1)

    with pytest.raises(TypeError):
        calculate_momentum_scores(prices, period=1.5)


def test_duplicate_index():
    prices = pd.DataFrame(
        {"A": [100, 110, 120]},
        index=[1, 1, 2],
    )

    with pytest.raises(ValueError):
        calculate_momentum_scores(prices, period=1)


def test_unsorted_index():
    prices = pd.DataFrame(
        {"A": [100, 110, 120]},
        index=[3, 1, 2],
    )

    with pytest.raises(ValueError):
        calculate_momentum_scores(prices, period=1)


def test_input_is_not_modified():
    prices = pd.DataFrame(
        {
            "A": [100] * 20 + [110],
            "B": [100] * 20 + [90],
        }
    )

    original = prices.copy(deep=True)

    calculate_momentum_scores(prices)

    pd.testing.assert_frame_equal(prices, original)


def test_output_preserves_index_and_columns():
    index = pd.date_range("2025-01-01", periods=25)
    prices = pd.DataFrame(
        {"A": range(100, 125), "B": range(200, 225)},
        index=index,
    )

    result = calculate_momentum_scores(prices)

    assert result.index.equals(prices.index)
    assert result.columns.equals(prices.columns)
