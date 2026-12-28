"""Backtesting engine for stock entry signals."""

import numpy as np
import pandas as pd
from pandas.api.types import is_bool_dtype, is_numeric_dtype


TRADE_COLUMNS = [
    "symbol",
    "signal_date",
    "entry_date",
    "exit_date",
    "entry_price",
    "exit_price",
    "return_pct",
    "holding_period",
    "exit_reason",
]

MONTHLY_COLUMNS = [
    "month",
    "trades_count",
    "monthly_return_pct",
]


def _validate_inputs(
    selected_signals: pd.DataFrame,
    price_data: dict,
    holding_period: int,
    take_profit: float,
    stop_loss: float,
) -> None:
    """Validate backtest inputs."""

    if not isinstance(selected_signals, pd.DataFrame):
        raise TypeError("selected_signals must be a pandas DataFrame.")

    if not isinstance(price_data, dict):
        raise TypeError("price_data must be a dictionary.")

    if isinstance(holding_period, bool) or not isinstance(holding_period, int):
        raise TypeError("holding_period must be an integer.")

    if holding_period <= 0:
        raise ValueError("holding_period must be greater than zero.")

    if isinstance(take_profit, bool) or not isinstance(take_profit, (int, float)):
        raise TypeError("take_profit must be numeric.")

    if isinstance(stop_loss, bool) or not isinstance(stop_loss, (int, float)):
        raise TypeError("stop_loss must be numeric.")

    if not np.isfinite(take_profit) or take_profit <= 0:
        raise ValueError("take_profit must be a finite positive number.")

    if not np.isfinite(stop_loss) or not 0 < stop_loss < 1:
        raise ValueError("stop_loss must be between zero and one.")

    if not selected_signals.index.is_unique:
        raise ValueError("Signal index must be unique.")

    if not selected_signals.columns.is_unique:
        raise ValueError("Signal columns must be unique.")

    if not selected_signals.index.is_monotonic_increasing:
        raise ValueError("Signal index must be sorted in ascending order.")

    for symbol in selected_signals.columns:
        if not is_bool_dtype(selected_signals[symbol].dtype):
            raise TypeError(f"Signal column '{symbol}' must have boolean dtype.")

    required_columns = {"open", "high", "low", "close"}

    for symbol in selected_signals.columns:
        if not selected_signals[symbol].fillna(False).any():
            continue

        if symbol not in price_data:
            raise KeyError(f"Price data for symbol '{symbol}' was not provided.")

        prices = price_data[symbol]

        if not isinstance(prices, pd.DataFrame):
            raise TypeError(f"Price data for '{symbol}' must be a DataFrame.")

        if not prices.index.is_unique:
            raise ValueError(f"Price index for '{symbol}' must be unique.")

        if not prices.index.is_monotonic_increasing:
            raise ValueError(f"Price index for '{symbol}' must be sorted.")

        missing_columns = required_columns - set(prices.columns)

        if missing_columns:
            raise ValueError(
                f"Missing OHLC columns for '{symbol}': {sorted(missing_columns)}"
            )

        for column in required_columns:
            if not is_numeric_dtype(prices[column].dtype):
                raise TypeError(f"Column '{column}' for '{symbol}' must be numeric.")


def _simulate_trade(
    prices: pd.DataFrame,
    entry_position: int,
    entry_price: float,
    holding_period: int,
    take_profit: float,
    stop_loss: float,
):
    """
    Simulate an open trade until its exit condition is met.

    Returns
    -------
    tuple
        (exit_position, exit_price, exit_reason)
    """

    take_profit_price = entry_price * (1 + take_profit)
    stop_loss_price = entry_price * (1 - stop_loss)

    last_position = min(
        entry_position + holding_period,
        len(prices),
    )

    for position in range(entry_position, last_position):
        candle = prices.iloc[position]

        high = candle["high"]
        low = candle["low"]

        # Missing or invalid OHLC values cannot trigger price barriers.
        valid_high = pd.notna(high) and np.isfinite(high)
        valid_low = pd.notna(low) and np.isfinite(low)

        hit_take_profit = valid_high and high >= take_profit_price

        hit_stop_loss = valid_low and low <= stop_loss_price

        # Stop loss has priority if both barriers are reached.
        if hit_stop_loss:
            return position, stop_loss_price, "stop_loss"

        if hit_take_profit:
            return position, take_profit_price, "take_profit"

        # Exit at the close of the final holding-period candle.
        if position == entry_position + holding_period - 1:
            close = candle["close"]

            if pd.isna(close) or not np.isfinite(close) or close <= 0:
                raise ValueError(
                    "Invalid closing price at the end of the holding "
                    f"period: {prices.index[position]}"
                )

            return position, float(close), "time_exit"

    return None


def _build_monthly_returns(trades: pd.DataFrame) -> pd.DataFrame:
    """Calculate average trade return for each entry month."""

    if trades.empty:
        return pd.DataFrame(columns=MONTHLY_COLUMNS)

    monthly = (
        trades.assign(month=pd.to_datetime(trades["entry_date"]).dt.to_period("M"))
        .groupby("month")
        .agg(
            trades_count=("return_pct", "count"),
            monthly_return_pct=("return_pct", "mean"),
        )
        .reset_index()
    )

    return monthly[MONTHLY_COLUMNS]


def backtest(
    selected_signals: pd.DataFrame,
    price_data: dict,
    holding_period: int = 20,
    take_profit: float = 0.20,
    stop_loss: float = 0.10,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Backtest selected stock entry signals.

    A stock can have only one open trade at a time. New signals
    for that stock are ignored while its previous trade is open.

    Entry:
        Open of the trading candle following the signal date.

    Exit:
        Take profit, stop loss, or closing price of the final
        holding-period candle.

    Parameters
    ----------
    selected_signals : pd.DataFrame
        Boolean entry signals. Rows represent dates and columns
        represent stock symbols.

    price_data : dict
        Dictionary mapping each symbol to its OHLC DataFrame.
        Required columns: open, high, low, close.

    holding_period : int, default=20
        Maximum number of candles to hold a trade.

    take_profit : float, default=0.20
        Take-profit threshold. 0.20 means 20 percent.

    stop_loss : float, default=0.10
        Stop-loss threshold. 0.10 means 10 percent.

    Returns
    -------
    tuple[pd.DataFrame, pd.DataFrame]
        trades:
            Detailed trade records.

        monthly_returns:
            Average trade return grouped by entry month.
    """

    _validate_inputs(
        selected_signals,
        price_data,
        holding_period,
        take_profit,
        stop_loss,
    )

    trades = []

    signals = selected_signals.fillna(False).astype(bool)

    for symbol in signals.columns:
        symbol_signals = signals[symbol]

        if not symbol_signals.any():
            continue

        prices = price_data[symbol]
        symbol_trades = []

        # The earliest signal position that can be considered.
        # A signal on the exit candle is allowed because it is
        # generated after that candle's trade has closed.
        next_allowed_signal_position = 0

        for signal_date in symbol_signals.index[symbol_signals]:
            signal_position = prices.index.get_indexer([signal_date])[0]

            if signal_position < 0:
                raise ValueError(
                    f"Signal date {signal_date} is missing from "
                    f"price data for '{symbol}'."
                )

            # Ignore signals while a previous trade is open.
            if signal_position < next_allowed_signal_position:
                continue

            # Entry takes place on the next trading candle.
            entry_position = signal_position + 1

            if entry_position >= len(prices):
                continue

            entry_candle = prices.iloc[entry_position]
            entry_price = entry_candle["open"]

            if pd.isna(entry_price) or not np.isfinite(entry_price) or entry_price <= 0:
                continue

            result = _simulate_trade(
                prices=prices,
                entry_position=entry_position,
                entry_price=float(entry_price),
                holding_period=holding_period,
                take_profit=take_profit,
                stop_loss=stop_loss,
            )

            # Not enough future candles to complete the holding period.
            if result is None:
                continue

            exit_position, exit_price, exit_reason = result

            return_pct = ((exit_price / entry_price) - 1) * 100

            symbol_trades.append(
                {
                    "symbol": symbol,
                    "signal_date": signal_date,
                    "entry_date": prices.index[entry_position],
                    "exit_date": prices.index[exit_position],
                    "entry_price": float(entry_price),
                    "exit_price": float(exit_price),
                    "return_pct": float(return_pct),
                    "holding_period": (exit_position - entry_position + 1),
                    "exit_reason": exit_reason,
                }
            )

            # Signals before the exit candle are ignored.
            # A signal on the exit candle itself is allowed.
            next_allowed_signal_position = exit_position

        trades.extend(symbol_trades)

    trades_df = pd.DataFrame(trades, columns=TRADE_COLUMNS)

    if not trades_df.empty:
        trades_df = trades_df.sort_values(
            ["entry_date", "symbol"],
            kind="stable",
        ).reset_index(drop=True)

    monthly_returns = _build_monthly_returns(trades_df)

    return trades_df, monthly_returns
