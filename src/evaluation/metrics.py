"""Regression error metrics (shared by regression and, later, forecasting)."""
from __future__ import annotations

import numpy as np


def mae(y: np.ndarray, yhat: np.ndarray) -> float:
    return float(np.mean(np.abs(y - yhat)))


def rmse(y: np.ndarray, yhat: np.ndarray) -> float:
    return float(np.sqrt(np.mean((y - yhat) ** 2)))


def r2(y: np.ndarray, yhat: np.ndarray) -> float:
    ss_res, ss_tot = np.sum((y - yhat) ** 2), np.sum((y - np.mean(y)) ** 2)
    return float(1 - ss_res / ss_tot)


def wape(y: np.ndarray, yhat: np.ndarray) -> float:
    """Weighted absolute percentage error = sum|e| / sum(y). Safe with small counts, unlike MAPE."""
    return float(np.sum(np.abs(y - yhat)) / np.sum(y))


def bias(y: np.ndarray, yhat: np.ndarray) -> float:
    """Mean error (prediction - actual). Positive = over-prediction."""
    return float(np.mean(yhat - y))


def summarize(y, yhat) -> dict[str, float]:
    y, yhat = np.asarray(y, float), np.asarray(yhat, float)
    return {"n": int(len(y)), "mae": mae(y, yhat), "rmse": rmse(y, yhat), "r2": r2(y, yhat), "wape": wape(y, yhat),
            "bias": bias(y, yhat), "median_ae": float(np.median(np.abs(y - yhat)))}


# ---- forecasting metrics ----------------------------------------------------------------------
def seasonal_naive_scale(train: np.ndarray, m: int = 7) -> float:
    """In-sample MAE of the seasonal naive forecast (the MASE denominator)."""
    train = np.asarray(train, float)
    return float(np.mean(np.abs(train[m:] - train[:-m])))


def mase(y: np.ndarray, yhat: np.ndarray, scale: float) -> float:
    """Mean absolute scaled error: MAE divided by the in-sample seasonal-naive MAE. Below 1 beats seasonal naive on training data."""
    return float(np.mean(np.abs(np.asarray(y, float) - np.asarray(yhat, float))) / scale)


def smape(y: np.ndarray, yhat: np.ndarray) -> float:
    """Symmetric MAPE in percent (0-200 scale). Safe here because daily counts never reach zero."""
    y, yhat = np.asarray(y, float), np.asarray(yhat, float)
    return float(np.mean(200.0 * np.abs(y - yhat) / (np.abs(y) + np.abs(yhat))))


def coverage(y: np.ndarray, lower: np.ndarray, upper: np.ndarray) -> float:
    y = np.asarray(y, float)
    return float(np.mean((y >= lower) & (y <= upper)))


def mean_width(lower: np.ndarray, upper: np.ndarray) -> float:
    return float(np.mean(np.asarray(upper, float) - np.asarray(lower, float)))
