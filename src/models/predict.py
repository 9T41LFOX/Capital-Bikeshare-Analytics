"""Load the saved regression model and predict with validated inputs (used by sensitivity analysis and the dashboard)."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

from src import config
from src.models.features import FEATURES, assert_no_leakage
from src.models.regression import predict_clipped

RANGES_FILE = config.MODEL_RESULTS_DIR / "regression_feature_ranges.json"


class InputRangeError(ValueError):
    """Raised when an input lies outside the range of values the model was trained on."""


def load_model(path: Path = config.REGRESSION_MODEL_FILE):
    if not path.exists():
        raise FileNotFoundError(f"Model not found: {path}. Run: python main.py train-regression")
    return joblib.load(path)


def load_ranges(path: Path = RANGES_FILE) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def validate_inputs(X: pd.DataFrame, ranges: dict[str, Any]) -> None:
    """Reject missing columns, invalid codes and weather values outside the observed training range."""
    missing = [c for c in FEATURES if c not in X.columns]
    if missing:
        raise InputRangeError(f"Missing input columns: {missing}")
    for col, allowed in ranges["allowed"].items():
        bad = ~X[col].isin(allowed)
        if bad.any():
            raise InputRangeError(f"{col}: values {sorted(X.loc[bad, col].unique().tolist())} not in {allowed}")
    for col in ("temp", "hum", "windspeed"):
        lo, hi = ranges[col]["min"], ranges[col]["max"]
        if ((X[col] < lo) | (X[col] > hi)).any():
            raise InputRangeError(f"{col} outside the observed range [{lo:.3f}, {hi:.3f}] (normalised units)")


def predict_demand(model, X: pd.DataFrame, ranges: dict[str, Any] | None = None) -> np.ndarray:
    """Predicted rentals per hour for the rows of X (columns = model features)."""
    assert_no_leakage(list(X.columns))
    if ranges is not None:
        validate_inputs(X, ranges)
    return predict_clipped(model, X[FEATURES])
