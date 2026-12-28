
import numpy as np
import pandas as pd
import pytest

from src.ranking import rank_signals


@pytest.fixture
def sample_signals():
    return pd.DataFrame(
        {
            "A": [True, True, False],
            "B": [True, True, True],
            "C": [False, True, True],
            "D": [True, False, True],
        },
        index=pd.date_range("2025-01-01", periods=3),
    )


@pytest.fixture
def sample_scores():
    return pd.DataFrame(
        {
            "A": [80, 90, 70],
            "B": [95, 75, 85],
            "C": [70, 95, 90],
            "D": [85, 80, 95],
        },
        index=pd.date_range("2025-01-01", periods=3),
    )


def test_select_top_n(sample_signals, sample_scores):
    result = rank_signals(
        sample_signals,
        sample_scores,
        top_n=2,
    )

    expected = pd.DataFrame(
        {
            "A": [False, True, False],
            "B": [True, False, False],
            "C": [False, True, True],
            "D": [True, False, True],
        },
        index=sample_signals.index,
    )

    pd.testing.assert_frame_equal(result, expected)


def test_default_top_n_is_three():
    signals = pd.DataFrame(
        [[True, True, True, True]],
        columns=["A", "B", "C", "D"],
    )

    scores = pd.DataFrame(
        [[10, 40, 30, 20]],
        columns=["A", "B", "C", "D"],
    )

    result = rank_signals(signals, scores)

    expected = pd.DataFrame(
        [[False, True, True, True]],
        columns=["A", "B", "C", "D"],
    )

    pd.testing.assert_frame_equal(result, expected)


def test_stocks_without_signal_are_not_selected():
    signals = pd.DataFrame(
        [[True, False, True]],
        columns=["A", "B", "C"],
    )

    scores = pd.DataFrame(
        [[10, 100, 20]],
        columns=["A", "B", "C"],
    )

    result = rank_signals(signals, scores, top_n=3)

    assert result.iloc[0].tolist() == [True, False, True]


def test_nan_scores_are_excluded():
    signals = pd.DataFrame(
        [[True, True, True]],
        columns=["A", "B", "C"],
    )

    scores = pd.DataFrame(
        [[90, np.nan, 80]],
        columns=["A", "B", "C"],
    )

    result = rank_signals(signals, scores, top_n=3)

    assert result.iloc[0].tolist() == [True, False, True]


def test_infinite_scores_are_excluded():
    signals = pd.DataFrame(
        [[True, True, True]],
        columns=["A", "B", "C"],
    )

    scores = pd.DataFrame(
        [[90, np.inf, 80]],
        columns=["A", "B", "C"],
    )

    result = rank_signals(signals, scores, top_n=3)

    assert result.iloc[0].tolist() == [True, False, True]


def test_ties_are_resolved_by_column_order():
    signals = pd.DataFrame(
        [[True, True, True]],
        columns=["A", "B", "C"],
    )

    scores = pd.DataFrame(
        [[100, 100, 90]],
        columns=["A", "B", "C"],
    )

    result = rank_signals(signals, scores, top_n=1)

    assert result.iloc[0].tolist() == [True, False, False]


def test_no_signal_returns_all_false():
    signals = pd.DataFrame(
        [[False, False, False]],
        columns=["A", "B", "C"],
    )

    scores = pd.DataFrame(
        [[100, 90, 80]],
        columns=["A", "B", "C"],
    )

    result = rank_signals(signals, scores)

    assert not result.to_numpy().any()


def test_nullable_boolean_signals():
    signals = pd.DataFrame(
        {
            "A": pd.Series([True, pd.NA], dtype="boolean"),
            "B": pd.Series([True, True], dtype="boolean"),
        }
    )

    scores = pd.DataFrame(
        {
            "A": [100, 100],
            "B": [90, 90],
        }
    )

    result = rank_signals(signals, scores, top_n=2)

    assert result.iloc[0].tolist() == [True, True]
    assert result.iloc[1].tolist() == [False, True]


def test_invalid_top_n():
    signals = pd.DataFrame([[True]], columns=["A"])
    scores = pd.DataFrame([[100]], columns=["A"])

    with pytest.raises(ValueError):
        rank_signals(signals, scores, top_n=0)

    with pytest.raises(TypeError):
        rank_signals(signals, scores, top_n=1.5)


def test_mismatched_indexes():
    signals = pd.DataFrame(
        [[True]],
        index=[1],
        columns=["A"],
    )

    scores = pd.DataFrame(
        [[100]],
        index=[2],
        columns=["A"],
    )

    with pytest.raises(ValueError):
        rank_signals(signals, scores)


def test_mismatched_columns():
    signals = pd.DataFrame(
        [[True]],
        columns=["A"],
    )

    scores = pd.DataFrame(
        [[100]],
        columns=["B"],
    )

    with pytest.raises(ValueError):
        rank_signals(signals, scores)


def test_input_dataframes_are_not_modified(
    sample_signals,
    sample_scores,
):
    signals_before = sample_signals.copy(deep=True)
    scores_before = sample_scores.copy(deep=True)

    rank_signals(sample_signals, sample_scores)

    pd.testing.assert_frame_equal(
        sample_signals,
        signals_before,
    )

    pd.testing.assert_frame_equal(
        sample_scores,
        scores_before,
    )


def test_output_preserves_index_and_columns(
    sample_signals,
    sample_scores,
):
    result = rank_signals(sample_signals, sample_scores)

    assert result.index.equals(sample_signals.index)
    assert result.columns.equals(sample_signals.columns)
    assert all(
        pd.api.types.is_bool_dtype(dtype)
        for dtype in result.dtypes
    )
    assert not result.isna().any().any()


def test_selected_count_does_not_exceed_top_n(
    sample_signals,
    sample_scores,
):
    top_n = 2

    result = rank_signals(
        sample_signals,
        sample_scores,
        top_n=top_n,
    )

    assert (result.sum(axis=1) <= top_n).all()
