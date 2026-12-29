
from pathlib import Path

import pandas as pd


# Columns required for loading and processing stock price history.
REQUIRED_COLUMNS = {
    "J-Date",
    "Date",
    "Weekday",
    "volume",
    "value",
    "open",
    "high",
    "low",
    "close",
}

NUMERIC_COLUMNS = [
    "volume",
    "value",
    "open",
    "high",
    "low",
    "close",
]


def _get_data_dir(data_dir=None):
    """Return the directory containing stock CSV files."""

    if data_dir is not None:
        return Path(data_dir)

    project_root = Path(__file__).resolve().parent.parent
    return project_root / "data"

def _repair_ohlc_prices(data, ticker):
    """
    Repair open and close prices outside the high-low range.

    Invalid open and close prices are replaced with the
    midpoint of high and low.

    Parameters
    ----------
    data : pd.DataFrame
        Stock price data containing open, high, low and close.

    ticker : str
        Stock ticker symbol.

    Returns
    -------
    pd.DataFrame
        DataFrame with repaired OHLC prices.
    """

    data = data.copy()

    # Validate high and low relationship.
    invalid_range = data["high"] < data["low"]

    invalid_count = invalid_range.sum()

    if invalid_count > 0:
        print(f"\u200e\u2068'{ticker}'\u2069 has {invalid_count} invalid OHLC prices.")

        high = data["high"]
        data.loc[invalid_range, "high"] = data.loc[invalid_range, "low"]
        data.loc[invalid_range, "low"] = high.loc[invalid_range]

    # Calculate midpoint of high and low.
    midpoint = ((data["high"] + data["low"]) / 2).astype("int64")

    # Identify invalid open prices.
    invalid_open = (
        (data["open"] < data["low"])
        | (data["open"] > data["high"])
    )

    invalid_count = invalid_open.sum()

    if invalid_count > 0:
        print(f"\u200e\u2068'{ticker}'\u2069 has {invalid_count} invalid Open prices.")
        data.loc[invalid_open, "open"] = midpoint[invalid_open]

    # Identify invalid close prices.
    invalid_close = (
        (data["close"] < data["low"])
        | (data["close"] > data["high"])
    )

    invalid_count = invalid_close.sum()

    if invalid_count > 0:
        print(f"\u200e\u2068'{ticker}'\u2069 has {invalid_count} invalid Close prices.")
        data.loc[invalid_close, "close"] = midpoint[invalid_close]

    return data

def _validate_stock_data(data, ticker):
    """Validate and prepare a stock price DataFrame."""

    missing_columns = REQUIRED_COLUMNS - set(data.columns)

    if missing_columns:
        raise ValueError(
            f"Missing required columns: {sorted(missing_columns)}"
        )

    if data.empty:
        raise ValueError("The CSV file is empty.")

    # Parse Gregorian dates.
    data["Date"] = pd.to_datetime(
        data["Date"],
        format="%Y-%m-%d",
        errors="raise",
    )

    # Convert price and trading columns to numeric types.
    for column in NUMERIC_COLUMNS:
        data[column] = data[column].astype("int64")

    # Check for missing values.
    required_data = data[list(REQUIRED_COLUMNS)]

    if required_data.isna().any().any():
        raise ValueError("Missing values found in required columns.")
    
    # Check for duplicate dates.
    if data["Date"].duplicated().any():
        raise ValueError("Duplicate trading dates found.")

    # Remove the unused final price column, if present.
    data = data.drop(columns=["final"], errors="ignore")

    # Sort data chronologically.
    data = data.sort_values("Date")

    # Set Gregorian date as the DataFrame index.
    data = data.set_index("Date")

    return data


def load_stock(ticker, data_dir=None):
    """
    Load historical price data for a single stock.

    Parameters
    ----------
    ticker : str
        Stock ticker symbol.
    data_dir : str or Path, optional
        Directory containing stock CSV files.

    Returns
    -------
    pd.DataFrame
        Historical price data indexed by Gregorian date.
    """

    data_dir = _get_data_dir(data_dir)
    file_path = data_dir / f"{ticker}.csv"

    if not file_path.is_file():
        raise FileNotFoundError(
            f"Price history file not found for {ticker}: {file_path}"
        )

    try:
        data = pd.read_csv(file_path, encoding="utf-8-sig")
        validated_data = _validate_stock_data(data, ticker)
        return _repair_ohlc_prices(validated_data, ticker)

    except Exception as exc:
        raise RuntimeError(
            f"Failed to load price history for {ticker}: {exc}"
        ) from exc


def load_all_stocks(data_dir=None):
    """
    Load historical price data for all stocks in the data directory.

    Parameters
    ----------
    data_dir : str or Path, optional
        Directory containing stock CSV files.

    Returns
    -------
    dict[str, pd.DataFrame]
        Dictionary mapping ticker symbols to their price DataFrames.
    """

    data_dir = _get_data_dir(data_dir)

    if not data_dir.is_dir():
        raise FileNotFoundError(
            f"Data directory not found: {data_dir}"
        )

    csv_files = sorted(data_dir.glob("*.csv"))

    if not csv_files:
        raise FileNotFoundError(
            f"No CSV files found in: {data_dir}"
        )

    stocks = {}

    for file_path in csv_files:
        ticker = file_path.stem
        stocks[ticker] = load_stock(ticker, data_dir)

    return stocks
