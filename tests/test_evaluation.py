
import numpy as np
import pandas as pd
import pytest

from src.evaluation import evaluate_backtest


@pytest.fixture
def sample_trades():
    return pd.DataFrame(
        {
            "return_pct": [20.0, -10.0, 5.0, -5.0, 15.0],
            "holding_period": [4, 3, 10, 5, 7],
        }
    )


@pytest.fixture
def sample_monthly_returns():
    return pd.DataFrame(
        {
            "month": pd.period_range(
                "2025-01",
                periods=4,
                freq="M",
            ),
            "trades_count": [2, 1, 1, 1],
            "monthly_return_pct": [5.0, -10.0, 10.0, 5.0],
        }
    )


def test_basic_performance_metrics(
    sample_trades,
    sample_monthly_returns,
):
    result = evaluate_backtest(
        sample_trades,
        sample_monthly_returns,
    )

    assert result["total_trades"] == 5
    assert result["total_months"] == 4

    assert result["average_monthly_return_pct"] == pytest.approx(
        2.5
    )

    assert result["median_monthly_return_pct"] == pytest.approx(
        5.0
    )

    assert result["best_month_pct"] == pytest.approx(10.0)
    assert result["worst_month_pct"] == pytest.approx(-10.0)

    assert result["positive_months_pct"] == pytest.approx(75.0)


def test_trade_metrics(
    sample_trades,
    sample_monthly_returns,
):
    result = evaluate_backtest(
        sample_trades,
        sample_monthly_returns,
    )

    assert result["win_rate_pct"] == pytest.approx(60.0)

    assert result["average_trade_return_pct"] == pytest.approx(
        5.0
    )

    assert result["average_winning_trade_pct"] == pytest.approx(
        13.3333333333
    )

    assert result["average_losing_trade_pct"] == pytest.approx(
        -7.5
    )

    assert result["profit_factor"] == pytest.approx(
        40 / 15
    )

    assert result["average_holding_period"] == pytest.approx(
        5.8
    )


def test_maximum_drawdown():
    monthly_returns = pd.Series(
        [10.0, -20.0, 10.0]
    )

    from src.evaluation import _calculate_maximum_drawdown

    result = _calculate_maximum_drawdown(monthly_returns)

    assert result == pytest.approx(20.0)


def test_monthly_volatility(
    sample_trades,
    sample_monthly_returns,
):
    result = evaluate_backtest(
        sample_trades,
        sample_monthly_returns,
    )

    expected = sample_monthly_returns[
        "monthly_return_pct"
    ].std(ddof=1)

    assert result["monthly_volatility_pct"] == pytest.approx(
        expected
    )


def test_sharpe_ratio_with_zero_risk_free_rate():
    from src.evaluation import _calculate_sharpe_ratio

    monthly_returns = pd.Series(
        [5.0, 10.0, -5.0, 8.0]
    )

    result = _calculate_sharpe_ratio(
        monthly_returns,
        risk_free_rate=0.0,
    )

    expected = (
        monthly_returns.mean()
        / monthly_returns.std(ddof=1)
        * np.sqrt(12)
    )

    assert result == pytest.approx(expected)


def test_sharpe_ratio_with_risk_free_rate():
    from src.evaluation import _calculate_sharpe_ratio

    monthly_returns = pd.Series(
        [5.0, 10.0, -5.0, 8.0]
    )

    result = _calculate_sharpe_ratio(
        monthly_returns,
        risk_free_rate=0.20,
    )

    assert np.isfinite(result)


def test_empty_results():
    trades = pd.DataFrame(
        columns=["return_pct", "holding_period"]
    )

    monthly_returns = pd.DataFrame(
        columns=["month", "monthly_return_pct"]
    )

    result = evaluate_backtest(
        trades,
        monthly_returns,
    )

    assert result["total_trades"] == 0
    assert result["total_months"] == 0
    assert np.isnan(result["average_monthly_return_pct"])
    assert np.isnan(result["maximum_drawdown_pct"])
    assert np.isnan(result["sharpe_ratio"])


def test_single_month():
    trades = pd.DataFrame(
        {
            "return_pct": [10.0],
            "holding_period": [5],
        }
    )

    monthly_returns = pd.DataFrame(
        {
            "month": [pd.Period("2025-01", freq="M")],
            "monthly_return_pct": [10.0],
        }
    )

    result = evaluate_backtest(
        trades,
        monthly_returns,
    )

    assert result["average_monthly_return_pct"] == 10.0
    assert np.isnan(result["monthly_volatility_pct"])
    assert np.isnan(result["sharpe_ratio"])
    assert result["maximum_drawdown_pct"] == 0.0


def test_profit_factor_without_losing_trades():
    trades = pd.DataFrame(
        {
            "return_pct": [10.0, 20.0],
            "holding_period": [3, 5],
        }
    )

    monthly_returns = pd.DataFrame(
        {
            "month": [
                pd.Period("2025-01", freq="M"),
                pd.Period("2025-02", freq="M"),
            ],
            "monthly_return_pct": [10.0, 20.0],
        }
    )

    result = evaluate_backtest(
        trades,
        monthly_returns,
    )

    assert np.isinf(result["profit_factor"])


def test_duplicate_months_are_invalid():
    trades = pd.DataFrame(
        {
            "return_pct": [10.0],
            "holding_period": [3],
        }
    )

    monthly_returns = pd.DataFrame(
        {
            "month": [
                pd.Period("2025-01", freq="M"),
                pd.Period("2025-01", freq="M"),
            ],
            "monthly_return_pct": [10.0, 5.0],
        }
    )

    with pytest.raises(ValueError):
        evaluate_backtest(trades, monthly_returns)


def test_invalid_risk_free_rate():
    trades = pd.DataFrame(
        columns=["return_pct", "holding_period"]
    )

    monthly_returns = pd.DataFrame(
        columns=["month", "monthly_return_pct"]
    )

    with pytest.raises(ValueError):
        evaluate_backtest(
            trades,
            monthly_returns,
            risk_free_rate=-1.0,
        )

    with pytest.raises(TypeError):
        evaluate_backtest(
            trades,
            monthly_returns,
            risk_free_rate="0.2",
        )


def test_non_finite_trade_returns_are_invalid():
    trades = pd.DataFrame(
        {
            "return_pct": [10.0, np.inf],
            "holding_period": [3, 5],
        }
    )

    monthly_returns = pd.DataFrame(
        columns=["month", "monthly_return_pct"]
    )

    with pytest.raises(ValueError):
        evaluate_backtest(trades, monthly_returns)
