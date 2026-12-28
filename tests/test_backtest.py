
import numpy as np
import pandas as pd
import pytest

from src.backtest import backtest


def make_prices(
    dates,
    open_prices=None,
    high_prices=None,
    low_prices=None,
    close_prices=None,
):
    """Create an OHLC DataFrame for tests."""

    size = len(dates)

    if open_prices is None:
        open_prices = [100.0] * size

    if high_prices is None:
        high_prices = [101.0] * size

    if low_prices is None:
        low_prices = [99.0] * size

    if close_prices is None:
        close_prices = [100.0] * size

    return pd.DataFrame(
        {
            "open": open_prices,
            "high": high_prices,
            "low": low_prices,
            "close": close_prices,
        },
        index=dates,
    )


def test_entry_on_next_day_open():
    dates = pd.date_range("2025-01-01", periods=5)

    prices = make_prices(
        dates,
        open_prices=[100, 105, 110, 115, 120],
        high_prices=[101, 106, 111, 116, 121],
        low_prices=[99, 104, 109, 114, 119],
        close_prices=[100, 105, 110, 115, 120],
    )

    signals = pd.DataFrame(
        {"A": [True, False, False, False, False]},
        index=dates,
    )

    trades, _ = backtest(
        signals,
        {"A": prices},
        holding_period=2,
    )

    assert len(trades) == 1
    assert trades.iloc[0]["signal_date"] == dates[0]
    assert trades.iloc[0]["entry_date"] == dates[1]
    assert trades.iloc[0]["entry_price"] == 105


def test_take_profit():
    dates = pd.date_range("2025-01-01", periods=4)

    prices = make_prices(
        dates,
        open_prices=[100, 100, 100, 100],
        high_prices=[101, 125, 101, 101],
        low_prices=[99, 99, 99, 99],
    )

    signals = pd.DataFrame(
        {"A": [True, False, False, False]},
        index=dates,
    )

    trades, _ = backtest(
        signals,
        {"A": prices},
        holding_period=3,
    )

    assert len(trades) == 1
    assert trades.iloc[0]["exit_reason"] == "take_profit"
    assert trades.iloc[0]["exit_price"] == 120
    assert trades.iloc[0]["return_pct"] == pytest.approx(20)


def test_stop_loss():
    dates = pd.date_range("2025-01-01", periods=4)

    prices = make_prices(
        dates,
        high_prices=[101, 105, 101, 101],
        low_prices=[99, 85, 99, 99],
    )

    signals = pd.DataFrame(
        {"A": [True, False, False, False]},
        index=dates,
    )

    trades, _ = backtest(
        signals,
        {"A": prices},
        holding_period=3,
    )

    assert len(trades) == 1
    assert trades.iloc[0]["exit_reason"] == "stop_loss"
    assert trades.iloc[0]["exit_price"] == 90
    assert trades.iloc[0]["return_pct"] == pytest.approx(-10)


def test_stop_loss_has_priority_when_both_hit():
    dates = pd.date_range("2025-01-01", periods=4)

    prices = make_prices(
        dates,
        high_prices=[101, 125, 101, 101],
        low_prices=[99, 85, 99, 99],
    )

    signals = pd.DataFrame(
        {"A": [True, False, False, False]},
        index=dates,
    )

    trades, _ = backtest(
        signals,
        {"A": prices},
        holding_period=3,
    )

    assert len(trades) == 1
    assert trades.iloc[0]["exit_reason"] == "stop_loss"
    assert trades.iloc[0]["exit_price"] == 90


def test_time_exit_at_final_candle_close():
    dates = pd.date_range("2025-01-01", periods=5)

    prices = make_prices(
        dates,
        open_prices=[100, 100, 100, 100, 100],
        high_prices=[101, 105, 105, 105, 105],
        low_prices=[99, 95, 95, 95, 95],
        close_prices=[100, 102, 103, 104, 108],
    )

    signals = pd.DataFrame(
        {"A": [True, False, False, False, False]},
        index=dates,
    )

    trades, _ = backtest(
        signals,
        {"A": prices},
        holding_period=3,
    )

    assert len(trades) == 1
    assert trades.iloc[0]["exit_reason"] == "time_exit"
    assert trades.iloc[0]["exit_date"] == dates[3]
    assert trades.iloc[0]["exit_price"] == 104
    assert trades.iloc[0]["holding_period"] == 3


def test_new_signals_are_ignored_while_trade_is_open():
    dates = pd.date_range("2025-01-01", periods=8)

    prices = make_prices(
        dates,
        close_prices=[100, 100, 100, 100, 100, 100, 100, 100],
    )

    signals = pd.DataFrame(
        {
            "A": [
                True,   # First trade: entry on day 2
                False,
                True,   # Ignored: first trade is still open
                False,
                True,   # Accepted: first trade exited on day 4
                False,
                False,
                False,
            ]
        },
        index=dates,
    )

    trades, _ = backtest(
        signals,
        {"A": prices},
        holding_period=3,
    )

    assert len(trades) == 2

    assert trades.iloc[0]["signal_date"] == dates[0]
    assert trades.iloc[0]["entry_date"] == dates[1]
    assert trades.iloc[0]["exit_date"] == dates[3]

    assert trades.iloc[1]["signal_date"] == dates[4]
    assert trades.iloc[1]["entry_date"] == dates[5]


def test_signal_on_exit_date_is_allowed():
    dates = pd.date_range("2025-01-01", periods=7)

    prices = make_prices(dates)

    signals = pd.DataFrame(
        {
            "A": [
                True,
                False,
                False,
                True,   # Signal on the first trade's exit date
                False,
                False,
                False,
            ]
        },
        index=dates,
    )

    trades, _ = backtest(
        signals,
        {"A": prices},
        holding_period=3,
    )

    assert len(trades) == 2
    assert trades.iloc[1]["entry_date"] == dates[4]


def test_different_symbols_can_have_open_trades():
    dates = pd.date_range("2025-01-01", periods=6)

    prices_a = make_prices(dates)
    prices_b = make_prices(dates)

    signals = pd.DataFrame(
        {
            "A": [True, False, True, False, False, False],
            "B": [False, True, False, False, False, False],
        },
        index=dates,
    )

    trades, _ = backtest(
        signals,
        {"A": prices_a, "B": prices_b},
        holding_period=3,
    )

    assert len(trades) == 2
    assert set(trades["symbol"]) == {"A", "B"}


def test_incomplete_trade_at_end_of_data_is_not_recorded():
    dates = pd.date_range("2025-01-01", periods=3)

    prices = make_prices(dates)

    signals = pd.DataFrame(
        {"A": [True, False, False]},
        index=dates,
    )

    trades, monthly = backtest(
        signals,
        {"A": prices},
        holding_period=5,
    )

    assert trades.empty
    assert monthly.empty


def test_monthly_returns_are_based_on_entry_month():
    dates = pd.date_range("2025-01-25", periods=15)

    open_prices = [100.0] * len(dates)
    high_prices = [101.0] * len(dates)
    low_prices = [99.0] * len(dates)
    close_prices = [100.0] * len(dates)

    # First trade enters on January 26 and exits with take profit.
    high_prices[1] = 125

    # Second trade enters in February and exits with stop loss.
    low_prices[9] = 85

    prices = make_prices(
        dates,
        open_prices,
        high_prices,
        low_prices,
        close_prices,
    )

    signals = pd.DataFrame(
        {
            "A": [
                True,
                False,
                False,
                False,
                False,
                False,
                False,
                False,
                True,
                False,
                False,
                False,
                False,
                False,
                False,
            ]
        },
        index=dates,
    )

    trades, monthly = backtest(
        signals,
        {"A": prices},
        holding_period=5,
    )

    assert len(trades) == 2
    assert len(monthly) == 2

    assert monthly.iloc[0]["trades_count"] == 1
    assert monthly.iloc[0]["monthly_return_pct"] == pytest.approx(20)

    assert monthly.iloc[1]["trades_count"] == 1
    assert monthly.iloc[1]["monthly_return_pct"] == pytest.approx(-10)


def test_nan_signal_is_treated_as_false():
    dates = pd.date_range("2025-01-01", periods=5)

    prices = make_prices(dates)

    signals = pd.DataFrame(
        {
            "A": pd.Series(
                [True, pd.NA, False, False, False],
                index=dates,
                dtype="boolean",
            )
        },
        index=dates,
    )

    trades, _ = backtest(
        signals,
        {"A": prices},
        holding_period=2,
    )

    assert len(trades) == 1


def test_missing_price_data_for_signal_symbol():
    dates = pd.date_range("2025-01-01", periods=3)

    signals = pd.DataFrame(
        {"A": [True, False, False]},
        index=dates,
    )

    with pytest.raises(KeyError):
        backtest(signals, {})


def test_invalid_holding_period():
    dates = pd.date_range("2025-01-01", periods=3)

    signals = pd.DataFrame(
        {"A": [True, False, False]},
        index=dates,
    )

    prices = make_prices(dates)

    with pytest.raises(ValueError):
        backtest(signals, {"A": prices}, holding_period=0)


def test_input_data_is_not_modified():
    dates = pd.date_range("2025-01-01", periods=5)

    prices = make_prices(dates)
    signals = pd.DataFrame(
        {"A": [True, False, False, False, False]},
        index=dates,
    )

    prices_before = prices.copy(deep=True)
    signals_before = signals.copy(deep=True)

    backtest(
        signals,
        {"A": prices},
        holding_period=2,
    )

    pd.testing.assert_frame_equal(prices, prices_before)
    pd.testing.assert_frame_equal(signals, signals_before)
