"""Forecasting models behind one interface: Forecaster.fit_forecast(y, horizon) -> ForecastResult.

Native baselines (NumPy only) and statsmodels-based ETS / SARIMA wrappers. Models see ONLY past demand:
no weather or other covariates, because future weather is unknown at forecast time.
"""
from __future__ import annotations

import warnings
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from scipy import stats

from src import config

LEVELS = config.FORECAST_LEVELS


@dataclass
class ForecastResult:
    mean: np.ndarray
    lower: dict[float, np.ndarray] | None = None     # level -> lower bound
    upper: dict[float, np.ndarray] | None = None
    meta: dict[str, Any] = field(default_factory=dict)


class Forecaster:
    name: str = ""
    family: str = ""            # "baseline" | "ets" | "sarima"
    complexity: int = 0
    description: str = ""

    def fit_forecast(self, y: np.ndarray, horizon: int, levels: tuple[float, ...] = LEVELS) -> ForecastResult:
        raise NotImplementedError

    def __repr__(self) -> str:
        return f"<{self.__class__.__name__} {self.name}>"


def _z(level: float) -> float:
    return float(stats.norm.ppf((1 + level) / 2))


def _bounds(mean: np.ndarray, half_width_unit: np.ndarray, levels: tuple[float, ...]) -> tuple[dict, dict]:
    lower = {lv: np.clip(mean - _z(lv) * half_width_unit, 0, None) for lv in levels}
    upper = {lv: mean + _z(lv) * half_width_unit for lv in levels}
    return lower, upper


# ---- native baselines ---------------------------------------------------------------------------
class Naive(Forecaster):
    family, complexity = "baseline", 0
    name = "Naive (last value)"
    description = "Every future day equals the last observed day."

    def fit_forecast(self, y, horizon, levels=LEVELS):
        y = np.asarray(y, float)
        steps = np.arange(1, horizon + 1)
        mean = np.full(horizon, y[-1])
        sigma = np.diff(y).std(ddof=1)
        lower, upper = _bounds(mean, sigma * np.sqrt(steps), levels)
        return ForecastResult(mean, lower, upper)


class SeasonalNaive(Forecaster):
    family, complexity = "baseline", 0

    def __init__(self, m: int = 7):
        self.m = m
        self.name = "Seasonal naive (same weekday last week)" if m == 7 else f"Seasonal naive (m={m})"
        self.description = f"Each future day equals the most recent observation with the same position in the {m}-day cycle."

    def fit_forecast(self, y, horizon, levels=LEVELS):
        y, m = np.asarray(y, float), self.m
        if len(y) < m + 2:
            raise ValueError("not enough history for seasonal naive")
        T, steps = len(y), np.arange(1, horizon + 1)
        mean = y[T - m + (steps - 1) % m]
        sigma = (y[m:] - y[:-m]).std(ddof=1)
        lower, upper = _bounds(mean, sigma * np.sqrt((steps - 1) // m + 1), levels)
        return ForecastResult(mean, lower, upper)


class SeasonalAverage(Forecaster):
    family, complexity = "baseline", 0

    def __init__(self, m: int = 7, k: int = 4):
        self.m, self.k = m, k
        self.name = f"Seasonal average (last {k} same weekdays)"
        self.description = f"Each future day equals the mean of the last {k} observations with the same weekday (no trend)."

    def fit_forecast(self, y, horizon, levels=LEVELS):
        y, m, k = np.asarray(y, float), self.m, self.k
        T, steps = len(y), np.arange(1, horizon + 1)
        if T < m * k:
            raise ValueError("not enough history for seasonal average")
        base = T - m + (steps - 1) % m
        mean = np.mean([y[base - j * m] for j in range(k)], axis=0)
        return ForecastResult(mean)


class AnnualNaiveGrowth(Forecaster):
    family, complexity = "baseline", 0

    def __init__(self, lag: int = config.FORECAST_ANNUAL_LAG, window: int = config.FORECAST_GROWTH_WINDOW):
        self.lag, self.window = lag, window
        self.name = "Annual seasonal naive x year-over-year growth"
        self.description = (f"Each future day equals the same weekday one year earlier (lag {lag}) scaled by the ratio of the "
                            f"last {window} days to the same {window} days a year earlier. Tests whether an annual pattern helps.")

    def fit_forecast(self, y, horizon, levels=LEVELS):
        y, lag, w = np.asarray(y, float), self.lag, self.window
        T, steps = len(y), np.arange(1, horizon + 1)
        if T < lag + w or horizon > lag:
            raise ValueError("not enough history for the annual comparator")
        growth = y[T - w:T].sum() / y[T - w - lag:T - lag].sum()
        return ForecastResult(growth * y[T + steps - 1 - lag], meta={"growth_ratio": float(growth)})


# ---- statsmodels-based models (not executable in every environment; see `forecast-check`) -----------------
def _pick(frame, options: tuple[str, ...]) -> np.ndarray:
    for name in options:
        if name in frame.columns:
            return frame[name].to_numpy(float)
    raise KeyError(f"none of {options} found in prediction columns {list(frame.columns)}")


class _StatsmodelsForecaster(Forecaster):
    log: bool = False

    def _to_model_scale(self, y: np.ndarray) -> np.ndarray:
        return np.log(y) if self.log else y / config.FORECAST_SCALE

    def _from_model_scale(self, z: np.ndarray) -> np.ndarray:
        return np.exp(z) if self.log else z * config.FORECAST_SCALE


class ETSForecaster(_StatsmodelsForecaster):
    """Additive-error exponential smoothing (statsmodels ETSModel), with or without additive weekly seasonality."""
    family = "ets"

    def __init__(self, trend: str | None, damped: bool, seasonal: bool, log: bool, complexity: int):
        self.trend, self.damped, self.seasonal, self.log, self.complexity = trend, damped, seasonal, log, complexity
        code = f"ETS(A,{'Ad' if damped else 'A' if trend else 'N'},{'A' if seasonal else 'N'})"
        self.name = code + (" on log scale" if log else "")
        self.description = ("Exponential smoothing: additive error, " + ("damped additive trend" if damped else "additive trend" if trend else "level only (no trend)")
                            + (", additive weekly seasonality" if seasonal else ", no seasonality") + (", fitted to log(cnt)." if log else "."))

    def fit_forecast(self, y, horizon, levels=LEVELS):
        import pandas as pd
        from statsmodels.tsa.exponential_smoothing.ets import ETSModel
        values = self._to_model_scale(np.asarray(y, float))
        # ETSModel builds prediction results from the series index, so pass a pandas Series with a daily DatetimeIndex.
        # Only the values matter here (the dates are placeholders); start/end below remain integer positions.
        z = pd.Series(values, index=pd.date_range("2000-01-01", periods=len(values), freq="D"))
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            res = ETSModel(z, error="add", trend=self.trend, damped_trend=self.damped, seasonal="add" if self.seasonal else None,
                           seasonal_periods=7 if self.seasonal else None, initialization_method="estimated").fit(disp=False, maxiter=1000)
            pred = res.get_prediction(start=len(z), end=len(z) + horizon - 1)
            frames = {lv: pred.summary_frame(alpha=1 - lv) for lv in levels}
        first = frames[levels[0]]
        mean = self._from_model_scale(_pick(first, ("mean",)))
        lower = {lv: np.clip(self._from_model_scale(_pick(f, ("pi_lower", "mean_ci_lower"))), 0, None) for lv, f in frames.items()}
        upper = {lv: self._from_model_scale(_pick(f, ("pi_upper", "mean_ci_upper"))) for lv, f in frames.items()}
        retvals = getattr(res, "mle_retvals", None) or {}
        return ForecastResult(mean, lower, upper, {"converged": bool(retvals.get("converged", True))})


class SarimaForecaster(_StatsmodelsForecaster):
    """ARIMA / seasonal ARIMA (statsmodels SARIMAX without exogenous variables). Weekly period 7 when seasonal terms are used."""
    family = "sarima"

    def __init__(self, order: tuple[int, int, int], seasonal_order: tuple[int, int, int], log: bool, complexity: int):
        self.order, self.seasonal_order, self.log, self.complexity = order, seasonal_order, log, complexity
        self.has_seasonal = any(seasonal_order)
        p, d, q = order
        P, D, Q = seasonal_order
        base = f"SARIMA({p},{d},{q})({P},{D},{Q})7" if self.has_seasonal else f"ARIMA({p},{d},{q})"
        self.name = base + (" on log scale" if log else "")
        self.description = (f"{'Seasonal ' if self.has_seasonal else ''}ARIMA {order}" + (f" x {seasonal_order} with weekly period 7" if self.has_seasonal else ", no seasonal terms")
                            + (", fitted to log(cnt)." if log else "."))

    def fit_forecast(self, y, horizon, levels=LEVELS):
        from statsmodels.tsa.statespace.sarimax import SARIMAX
        z = self._to_model_scale(np.asarray(y, float))
        seasonal = self.seasonal_order + (7,) if self.has_seasonal else (0, 0, 0, 0)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            res = SARIMAX(z, order=self.order, seasonal_order=seasonal, enforce_stationarity=False,
                          enforce_invertibility=False).fit(disp=False, maxiter=200)
            fc = res.get_forecast(steps=horizon)
            frames = {lv: fc.summary_frame(alpha=1 - lv) for lv in levels}
        first = frames[levels[0]]
        mean = self._from_model_scale(_pick(first, ("mean",)))
        lower = {lv: np.clip(self._from_model_scale(_pick(f, ("mean_ci_lower", "pi_lower"))), 0, None) for lv, f in frames.items()}
        upper = {lv: self._from_model_scale(_pick(f, ("mean_ci_upper", "pi_upper"))) for lv, f in frames.items()}
        retvals = getattr(res, "mle_retvals", None) or {}
        return ForecastResult(mean, lower, upper, {"converged": bool(retvals.get("converged", True))})


def default_forecasters(include_statsmodels: bool = True) -> list[Forecaster]:
    """Candidate set. Fixed before any ETS/SARIMA result was seen. Non-seasonal variants are included because the
    diagnostics show very weak weekly seasonality in daily totals (strength about 0.02), so the evidence must decide."""
    models: list[Forecaster] = [Naive(), SeasonalNaive(7), SeasonalAverage(7, 4), AnnualNaiveGrowth()]
    if include_statsmodels:
        models += [ETSForecaster(trend=None, damped=False, seasonal=False, log=False, complexity=1),
                   ETSForecaster(trend=None, damped=False, seasonal=True, log=False, complexity=2),
                   ETSForecaster(trend="add", damped=True, seasonal=False, log=True, complexity=2),
                   ETSForecaster(trend="add", damped=True, seasonal=True, log=True, complexity=3),
                   SarimaForecaster((1, 1, 1), (0, 0, 0), log=True, complexity=3),
                   SarimaForecaster((1, 1, 1), (1, 0, 1), log=True, complexity=4),
                   SarimaForecaster((1, 1, 1), (0, 1, 1), log=True, complexity=4)]
    return models
