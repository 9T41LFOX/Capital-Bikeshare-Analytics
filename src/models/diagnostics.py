"""Residual analysis, group error tables and feature ranges for the regression model."""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

from src import config
from src.analysis import stat_tools as st
from src.evaluation import metrics as M


def in_event_window(dates: pd.Series) -> np.ndarray:
    lo, hi = (pd.Timestamp(d) for d in config.EVENT_WINDOW)
    return ((dates >= lo) & (dates <= hi)).to_numpy()


def error_by_group(test: pd.DataFrame, pred: np.ndarray, by: str) -> pd.DataFrame:
    df = pd.DataFrame({by: test[by].to_numpy(), "actual": test["cnt"].to_numpy(float), "pred": pred})
    rows = []
    for key, g in df.groupby(by):
        rows.append({by: key, "n": len(g), "mean_actual": g["actual"].mean(), "mae": M.mae(g["actual"], g["pred"]),
                     "bias": M.bias(g["actual"], g["pred"]), "wape": M.wape(g["actual"], g["pred"])})
    return pd.DataFrame(rows)


def residual_summary(test: pd.DataFrame, pred: np.ndarray) -> dict[str, float]:
    resid = test["cnt"].to_numpy(float) - pred
    order = np.argsort(test["datetime"].to_numpy())
    r_sorted = resid[order]
    return {
        "mean_residual": float(resid.mean()), "std_residual": float(resid.std(ddof=1)), "skewness": float(stats.skew(resid)),
        "share_within_50": float((np.abs(resid) <= 50).mean()), "share_within_100": float((np.abs(resid) <= 100).mean()),
        "spearman_abs_resid_vs_pred": float(stats.spearmanr(np.abs(resid), pred).statistic),
        "acf_lag1": st.acf(r_sorted, 1), "acf_lag24_rows": st.acf(r_sorted, 24),
        "approx_95pct_bound_if_independent": float(1.96 / np.sqrt(len(resid))),
        "share_predictions_clipped_at_zero_note": None,
    }


def feature_ranges(hour: pd.DataFrame) -> dict[str, object]:
    """Observed ranges of the model inputs, used to keep dashboard/sensitivity inputs representative.
    Humidity ignores the 22 flagged zero readings (physically implausible)."""
    clean_hum = hour.loc[hour["hum_zero_flag"] == 0, "hum"]
    def span(s: pd.Series) -> dict[str, float]:
        return {"min": float(s.min()), "p01": float(s.quantile(0.01)), "median": float(s.median()),
                "p99": float(s.quantile(0.99)), "max": float(s.max())}
    return {
        "temp": span(hour["temp"]), "hum": span(clean_hum), "windspeed": span(hour["windspeed"]),
        "allowed": {"hr": list(range(24)), "season": [1, 2, 3, 4], "yr": [0, 1], "mnth": list(range(1, 13)),
                    "holiday": [0, 1], "weekday": list(range(7)), "workingday": [0, 1], "weathersit": [1, 2, 3, 4]},
        "normalisation_divisors": config.NORMALISATION_DIVISORS,
        "note": "temp, hum, windspeed are normalised (Readme divisors). Weather code 4 has only 3 hourly records.",
    }
