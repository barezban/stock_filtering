
from pathlib import Path

import pandas as pd

from src.data_loader import load_all_stocks

from src.filters import (
    rsi_filter,
    macd_filter,
    stochastic_filter,
    combine_filters,
)

from src.scoring import calculate_momentum_scores
from src.ranking import rank_signals
from src.backtest import backtest
from src.evaluation import evaluate_backtest


# ============================================================
# Configuration
# ============================================================

TOP_N = 3

SCORING_PERIOD = 20

HOLDING_PERIOD = 20

TAKE_PROFIT = 0.20

STOP_LOSS = 0.1

RISK_FREE_RATE = 0.0


# ============================================================
# Filter selection
# ============================================================

def selected_filter(data: pd.DataFrame) -> pd.Series:
    """
    Generate entry signals using the selected filter.
    """

    rsi_filters = rsi_filter(
        data,
        length=14,
        rolling_window=5,
    )

    macs_filters = macd_filter(
        data,
        fast=12,
        slow=26,
        signal=9,
        column="close",
    )

    stoch_filters = stochastic_filter(
        data,
        k=14,
        d=3,
        smooth_k=3,
    )

    return combine_filters(
        rsi_filters,
        macs_filters,
        stoch_filters,
        operator="and",
    )


# ============================================================
# Reporting
# ============================================================

def print_report(metrics: dict, monthly_returns: pd.DataFrame) -> None:
    """Print backtest performance report."""

    print("\n" + "=" * 65)
    print("BACKTEST PERFORMANCE REPORT")
    print("=" * 65)

    report_items = [
        ("Total trades", "total_trades", "count"),
        ("Total months", "total_months", "count"),
        (
            "Average monthly return",
            "average_monthly_return_pct",
            "percent",
        ),
        (
            "Median monthly return",
            "median_monthly_return_pct",
            "percent",
        ),
        ("Best month", "best_month_pct", "percent"),
        ("Worst month", "worst_month_pct", "percent"),
        (
            "Positive months",
            "positive_months_pct",
            "percent",
        ),
        (
            "Monthly volatility",
            "monthly_volatility_pct",
            "percent",
        ),
        (
            "Maximum drawdown",
            "maximum_drawdown_pct",
            "percent",
        ),
        ("Sharpe ratio", "sharpe_ratio", "ratio"),
        ("Win rate", "win_rate_pct", "percent"),
        (
            "Average trade return",
            "average_trade_return_pct",
            "percent",
        ),
        (
            "Average winning trade",
            "average_winning_trade_pct",
            "percent",
        ),
        (
            "Average losing trade",
            "average_losing_trade_pct",
            "percent",
        ),
        ("Profit factor", "profit_factor", "ratio"),
        (
            "Average holding period",
            "average_holding_period",
            "days",
        ),
    ]

    for label, key, value_type in report_items:
        value = metrics[key]

        if pd.isna(value):
            formatted_value = "N/A"

        elif value_type == "count":
            formatted_value = f"{int(value)}"

        elif value_type == "percent":
            formatted_value = f"{value:.2f}%"

        elif value_type == "days":
            formatted_value = f"{value:.2f}"

        else:
            formatted_value = f"{value:.3f}"

        print(f"{label:<30}: {formatted_value}")

    print("\n" + "-" * 65)
    print("MONTHLY PERFORMANCE")
    print("-" * 65)

    if monthly_returns.empty:
        print("No monthly returns available.")
    else:
        print(
            monthly_returns.to_string(index=False)
        )

    print("=" * 65)


# ============================================================
# Main execution
# ============================================================

def main() -> None:
    """Execute the complete market-wide backtest pipeline."""

    # --------------------------------------------------------
    # 1. Load market data
    # --------------------------------------------------------

    print("\n[1/6] Loading market data...")

    stock_data = load_all_stocks()

    if not stock_data:
        raise ValueError("No stock data was loaded.")

    print(f"Loaded {len(stock_data)} stocks.")

    # --------------------------------------------------------
    # 2. Generate filter signals
    # --------------------------------------------------------

    print("\n[2/6] Generating filter signals...")

    signal_series = {}

    for ticker, data in stock_data.items():

        signal = selected_filter(data)

        if not isinstance(signal, pd.Series):
            raise TypeError(
                f"Filter output for {ticker} must be a Series."
            )

        if not signal.index.equals(data.index):
            raise ValueError(
                f"Filter index does not match data index for {ticker}."
            )

        signal_series[ticker] = (
            signal.fillna(False).astype(bool).rename(ticker)
        )

    signals = pd.concat(
        signal_series.values(),
        axis=1,
    ).fillna(False).astype(bool)

    print(
        f"Generated {int(signals.sum().sum())} raw signals."
    )

    # --------------------------------------------------------
    # 3. Calculate momentum scores
    # --------------------------------------------------------

    print("\n[3/6] Calculating momentum scores...")

    close_prices = pd.concat(
        {
            ticker: data["close"]
            for ticker, data in stock_data.items()
        },
        axis=1,
    ).sort_index()

    scores = calculate_momentum_scores(
        close_prices,
        period=SCORING_PERIOD,
    )

    # --------------------------------------------------------
    # 4. Rank signals
    # --------------------------------------------------------

    print("\n[4/6] Ranking daily signals...")

    selected_signals = rank_signals(
        signals,
        scores,
        top_n=TOP_N,
    )

    selected_count = int(selected_signals.sum().sum())

    print(
        f"Selected {selected_count} signals "
        f"across {len(selected_signals.index)} trading dates."
    )

    # --------------------------------------------------------
    # 5. Run backtest
    # --------------------------------------------------------

    print("\n[5/6] Running backtest...")

    price_data = {
        ticker: data[
            ["open", "high", "low", "close"]
        ]
        for ticker, data in stock_data.items()
    }

    trades, monthly_returns = backtest(
        selected_signals=selected_signals,
        price_data=price_data,
        holding_period=HOLDING_PERIOD,
        take_profit=TAKE_PROFIT,
        stop_loss=STOP_LOSS,
    )

    print(f"Completed trades: {len(trades)}")

    # --------------------------------------------------------
    # 6. Evaluate performance
    # --------------------------------------------------------

    print("\n[6/6] Evaluating backtest performance...")

    metrics = evaluate_backtest(
        trades=trades,
        monthly_returns=monthly_returns,
        risk_free_rate=RISK_FREE_RATE,
    )

    print_report(metrics, monthly_returns)

    print("\nBacktest completed successfully.")


if __name__ == "__main__":
    main()
