"""Time-series investigation: trend, weekly and annual seasonality, autocorrelation, stationarity.

Decomposition and autocorrelation are computed natively; ADF/KPSS use statsmodels when installed.
"""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd

from src.analysis import stat_tools as st


def classical_decomposition(series: pd.Series, m: int = 7, log: bool = True) -> pd.DataFrame:
    """Additive decomposition (centred moving average trend + period means), on log(cnt) by default."""
    y = np.log(series) if log else series.copy()
    trend = y.rolling(m, center=True).mean()
    detr = y - trend
    seasonal_means = detr.groupby(np.arange(len(y)) % m).transform("mean")
    seasonal = seasonal_means - seasonal_means.mean()
    out = pd.DataFrame({"observed": y, "trend": trend, "seasonal": seasonal})
    out["remainder"] = out["observed"] - out["trend"] - out["seasonal"]
    return out


def strengths(dec: pd.DataFrame) -> dict[str, float]:
    """Hyndman & Athanasopoulos strength measures: 1 - Var(R)/Var(T+R) and 1 - Var(R)/Var(S+R), floored at 0."""
    d = dec.dropna()
    r = d["remainder"]
    return {"trend_strength": float(max(0.0, 1 - r.var() / (d["trend"] + r).var())),
            "weekly_seasonal_strength": float(max(0.0, 1 - r.var() / (d["seasonal"] + r).var()))}


def weekday_index(series: pd.Series, m: int = 7) -> pd.DataFrame:
    """Typical ratio of a day to its centred 7-day mean, by weekday (1.00 = an average day)."""
    ratio = series / series.rolling(m, center=True).mean()
    r = ratio.dropna()
    out = r.groupby(r.index.day_name()).agg(index_mean="mean", index_sd="std", n="size").rename_axis("weekday").reset_index()
    order = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
    out["weekday"] = pd.Categorical(out["weekday"], categories=order, ordered=True)
    return out.sort_values("weekday").reset_index(drop=True)


def acf_table(series: pd.Series, max_lag: int = 35) -> pd.DataFrame:
    logy = np.log(series.to_numpy(float))
    d1 = np.diff(logy)
    d1d7 = d1[7:] - d1[:-7]
    lags = np.arange(1, max_lag + 1)
    return pd.DataFrame({"lag": lags, "log_level": [st.acf(logy, int(k)) for k in lags],
                         "log_diff1": [st.acf(d1, int(k)) for k in lags], "log_diff1_diff7": [st.acf(d1d7, int(k)) for k in lags]})


def annual_pattern_evidence(series: pd.Series) -> dict[str, object]:
    """Does 2012 repeat 2011's shape? Compare month means of log(cnt) after removing each year's own average."""
    logm = np.log(series).groupby([series.index.year, series.index.month]).mean().unstack(0)
    rel = logm - logm.mean()
    growth = (np.exp(logm[2012] - logm[2011]) - 1) * 100
    return {"n_full_annual_cycles": 2, "shape_correlation_2011_vs_2012": float(rel[2011].corr(rel[2012])),
            "growth_pct_by_month": {int(k): float(v) for k, v in growth.items()},
            "growth_pct_min": float(growth.min()), "growth_pct_max": float(growth.max()),
            "caveat": "Two cycles allow one repeat only; an annual seasonal period cannot be validated or fitted reliably."}


def stationarity_tests(series: pd.Series) -> pd.DataFrame:
    """ADF (H0: unit root) and KPSS (H0: stationary) on log(cnt), its first difference, and first + weekly difference."""
    try:
        from statsmodels.tsa.stattools import adfuller, kpss
    except ImportError:
        return pd.DataFrame([{"series": "all", "test": "n/a", "statistic": np.nan, "p_value": np.nan,
                              "note": "statsmodels not installed in this environment"}])
    logy = np.log(series.to_numpy(float))
    d1 = np.diff(logy)
    variants = {"log(cnt)": logy, "diff(log cnt)": d1, "weekly-diff of diff(log cnt)": d1[7:] - d1[:-7]}
    rows = []
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for name, x in variants.items():
            adf = adfuller(x, autolag="AIC")
            rows.append({"series": name, "test": "ADF (H0: unit root)", "statistic": float(adf[0]), "p_value": float(adf[1]),
                         "note": "stationary if p < 0.05"})
            kp = kpss(x, regression="c", nlags="auto")
            rows.append({"series": name, "test": "KPSS (H0: stationary)", "statistic": float(kp[0]), "p_value": float(kp[1]),
                         "note": "non-stationary if p < 0.05 (p is bounded to [0.01, 0.10] by the test tables)"})
    return pd.DataFrame(rows)


def run_diagnostics(series: pd.Series) -> dict[str, object]:
    dec = classical_decomposition(series)
    return {"decomposition": dec, "strengths": strengths(dec), "weekday_index": weekday_index(series), "acf": acf_table(series),
            "annual": annual_pattern_evidence(series), "stationarity": stationarity_tests(series)}
