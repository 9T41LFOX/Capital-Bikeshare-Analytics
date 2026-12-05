"""Load the raw CSV files with strict structural validation. Raw files are never modified."""
from __future__ import annotations

from pathlib import Path

import pandas as pd

from src import config

DAY_COLUMNS: list[str] = [
    "instant", "dteday", "season", "yr", "mnth", "holiday", "weekday", "workingday",
    "weathersit", "temp", "atemp", "hum", "windspeed", "casual", "registered", "cnt",
]
HOUR_COLUMNS: list[str] = [
    "instant", "dteday", "season", "yr", "mnth", "hr", "holiday", "weekday", "workingday",
    "weathersit", "temp", "atemp", "hum", "windspeed", "casual", "registered", "cnt",
]


class DataValidationError(ValueError):
    """Raised when a file does not have the structure documented in the Readme."""


def _read(path: Path, expected_columns: list[str]) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"Raw data file not found: {path}")
    df = pd.read_csv(path, parse_dates=["dteday"])
    if list(df.columns) != expected_columns:
        raise DataValidationError(
            f"{path.name}: unexpected columns.\n expected: {expected_columns}\n found:    {list(df.columns)}"
        )
    return df


def load_day(path: Path = config.DAY_CSV) -> pd.DataFrame:
    """Load day.csv (731 rows expected)."""
    return _read(path, DAY_COLUMNS)


def load_hour(path: Path = config.HOUR_CSV) -> pd.DataFrame:
    """Load hour.csv (17,379 rows expected - NOT a complete 24-hour grid)."""
    return _read(path, HOUR_COLUMNS)
