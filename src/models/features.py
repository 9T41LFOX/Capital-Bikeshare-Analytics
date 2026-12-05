"""Feature definition, leakage guard, chronological splits and the linear-model design matrix."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from src import config

FEATURES: list[str] = list(config.REGRESSION_FEATURES)
TARGET: str = config.REGRESSION_TARGET


class LeakageError(ValueError):
    """Raised if a forbidden column (target component, identifier, redundant variable) is used as a feature."""


def assert_no_leakage(columns: list[str] | tuple[str, ...]) -> None:
    bad = set(columns) & config.REGRESSION_FORBIDDEN
    if bad:
        raise LeakageError(f"Forbidden columns used as features: {sorted(bad)}")


def sorted_hourly(hour: pd.DataFrame) -> pd.DataFrame:
    """Observed hourly records in chronological order with a clean index."""
    return hour.sort_values(["dteday", "hr"]).reset_index(drop=True)


def chronological_split(hour: pd.DataFrame, holdout_start: str = config.REGRESSION_HOLDOUT_START,
                        holdout_end: str = config.REGRESSION_HOLDOUT_END) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Train = everything before the hold-out start; test = hold-out window. No shuffling, no overlap."""
    df = sorted_hourly(hour)
    start, end = pd.Timestamp(holdout_start), pd.Timestamp(holdout_end)
    train, test = df[df["dteday"] < start], df[(df["dteday"] >= start) & (df["dteday"] <= end)]
    assert train["dteday"].max() < test["dteday"].min(), "train and test periods overlap"
    return train.reset_index(drop=True), test.reset_index(drop=True)


@dataclass(frozen=True)
class Fold:
    label: str
    train_idx: np.ndarray
    test_idx: np.ndarray
    test_start: pd.Timestamp
    test_end: pd.Timestamp


def expanding_window_folds(train: pd.DataFrame, n_folds: int = config.CV_FOLDS,
                           test_months: int = config.CV_TEST_MONTHS) -> list[Fold]:
    """Rolling-origin folds inside the training period: each test window is `test_months` long and every
    fold trains on all data strictly before its window (expanding window)."""
    folds: list[Fold] = []
    window_end = train["dteday"].max()
    for _ in range(n_folds):
        start = (window_end + pd.Timedelta(days=1)) - pd.DateOffset(months=test_months)
        test_idx = np.flatnonzero(((train["dteday"] >= start) & (train["dteday"] <= window_end)).to_numpy())
        train_idx = np.flatnonzero((train["dteday"] < start).to_numpy())
        folds.append(Fold(f"{start:%Y-%m-%d} to {window_end:%Y-%m-%d}", train_idx, test_idx, start, window_end))
        window_end = start - pd.Timedelta(days=1)
    return folds[::-1]


def add_design_columns(X: pd.DataFrame) -> pd.DataFrame:
    """Extra columns for the linear models: hour-by-working-day interaction (commute vs leisure shape) and temp^2."""
    out = X.copy()
    out["hr_wd"] = out["hr"].astype(int) + 24 * out["workingday"].astype(int)
    out["temp_sq"] = out["temp"] ** 2
    return out
