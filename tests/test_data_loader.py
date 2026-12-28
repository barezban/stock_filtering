
import pandas as pd
import pytest

from src.data_loader import load_stock, load_all_stocks


@pytest.fixture
def sample_stock_data():
    """Create sample stock price history."""

    return pd.DataFrame({
        "J-Date": [
            "1404-01-03",
            "1404-01-04",
            "1404-01-05",
        ],
        "Date": [
            "2025-03-23",
            "2025-03-24",
            "2025-03-25",
        ],
        "Weekday": [
            "Sunday",
            "Monday",
            "Tuesday",
        ],
        "volume": [1000, 1200, 1500],
        "value": [100000, 120000, 150000],
        "open": [100, 102, 105],
        "high": [105, 108, 110],
        "low": [98, 101, 103],
        "close": [103, 106, 108],
        "final": [104, 107, 109],
    })


@pytest.fixture
def data_dir(tmp_path, sample_stock_data):
    """Create a temporary directory with sample CSV files."""

    sample_stock_data.to_csv(
        tmp_path / "سآبیک.csv",
        index=False,
        encoding="utf-8-sig",
    )

    sample_stock_data.to_csv(
        tmp_path / "فولاد.csv",
        index=False,
        encoding="utf-8-sig",
    )

    return tmp_path


# --------------------------------------------------
# load_stock tests
# --------------------------------------------------

def test_load_stock_success(data_dir):
    """Test loading a valid stock CSV file."""

    data = load_stock("سآبیک", data_dir)

    assert isinstance(data, pd.DataFrame)
    assert len(data) == 3

    assert isinstance(data.index, pd.DatetimeIndex)
    assert data.index.name == "Date"

    assert "final" not in data.columns

    assert list(data.columns) == [
        "J-Date",
        "Weekday",
        "volume",
        "value",
        "open",
        "high",
        "low",
        "close",
    ]

    assert data["close"].tolist() == [103, 106, 108]


def test_load_stock_missing_file(tmp_path):
    """Test loading a non-existent stock file."""

    with pytest.raises(FileNotFoundError):
        load_stock("ناموجود", tmp_path)


def test_load_stock_missing_column(tmp_path, sample_stock_data):
    """Test handling a CSV file with missing required columns."""

    data = sample_stock_data.drop(columns=["close"])

    data.to_csv(
        tmp_path / "نامعتبر.csv",
        index=False,
    )

    with pytest.raises(RuntimeError, match="Missing required columns"):
        load_stock("نامعتبر", tmp_path)


def test_load_stock_empty_file(tmp_path):
    """Test handling an empty CSV file."""

    (tmp_path / "خالی.csv").write_text("", encoding="utf-8")

    with pytest.raises(RuntimeError):
        load_stock("خالی", tmp_path)


def test_load_stock_duplicate_dates(tmp_path, sample_stock_data):
    """Test handling duplicate trading dates."""

    data = pd.concat(
        [sample_stock_data, sample_stock_data.iloc[[0]]],
        ignore_index=True,
    )

    data.to_csv(
        tmp_path / "تکراری.csv",
        index=False,
    )

    with pytest.raises(RuntimeError, match="Duplicate trading dates"):
        load_stock("تکراری", tmp_path)


def test_load_stock_missing_values(tmp_path, sample_stock_data):
    """Test handling missing values."""

    data = sample_stock_data.copy()
    data.loc[1, "close"] = None

    data.to_csv(
        tmp_path / "ناقص.csv",
        index=False,
    )

    with pytest.raises(RuntimeError, match="Missing values"):
        load_stock("ناقص", tmp_path)


def test_load_stock_invalid_numeric_value(tmp_path, sample_stock_data):
    """Test handling invalid numeric values."""

    data = sample_stock_data.copy()
    data.loc[1, "close"] = "invalid"

    data.to_csv(
        tmp_path / "غیرعددی.csv",
        index=False,
    )

    with pytest.raises(RuntimeError, match="Failed to load"):
        load_stock("غیرعددی", tmp_path)


def test_load_stock_date_sorting(tmp_path, sample_stock_data):
    """Test chronological sorting of price history."""

    data = sample_stock_data.iloc[::-1]

    data.to_csv(
        tmp_path / "نامرتب.csv",
        index=False,
    )

    result = load_stock("نامرتب", tmp_path)

    assert result.index.is_monotonic_increasing


# --------------------------------------------------
# load_all_stocks tests
# --------------------------------------------------

def test_load_all_stocks_success(data_dir):
    """Test loading all stock CSV files."""

    stocks = load_all_stocks(data_dir)

    assert isinstance(stocks, dict)
    assert len(stocks) == 2

    assert "سآبیک" in stocks
    assert "فولاد" in stocks

    assert all(
        isinstance(data, pd.DataFrame)
        for data in stocks.values()
    )


def test_load_all_stocks_empty_directory(tmp_path):
    """Test handling a directory without CSV files."""

    with pytest.raises(FileNotFoundError, match="No CSV files"):
        load_all_stocks(tmp_path)


def test_load_all_stocks_invalid_directory():
    """Test handling a non-existent directory."""

    with pytest.raises(FileNotFoundError, match="Data directory"):
        load_all_stocks("non_existent_directory")


def test_load_all_stocks_stops_on_invalid_file(tmp_path, sample_stock_data):
    """Test that an invalid stock file is not silently ignored."""

    sample_stock_data.to_csv(
        tmp_path / "سآبیک.csv",
        index=False,
    )

    invalid_data = sample_stock_data.drop(columns=["close"])

    invalid_data.to_csv(
        tmp_path / "نامعتبر.csv",
        index=False,
    )

    with pytest.raises(RuntimeError):
        load_all_stocks(tmp_path)

from pathlib import Path


def test_load_real_sabic():
    """Test loading the actual Sabic historical data."""

    project_root = Path(__file__).resolve().parent.parent
    data_dir = project_root / "data"

    file_path = data_dir / "سآبیک.csv"

    if not file_path.exists():
        pytest.skip("Real Sabic CSV file is not available.")

    data = load_stock("سآبیک", data_dir)

    assert len(data) > 0
    assert isinstance(data.index, pd.DatetimeIndex)
    assert data.index.is_monotonic_increasing
    assert data.index.is_unique

    assert "final" not in data.columns

    assert not data[
        ["open", "high", "low", "close"]
    ].isna().any().any()