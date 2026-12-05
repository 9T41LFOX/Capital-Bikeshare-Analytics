"""Descriptive statistics: central tendency, dispersion, position, shape, frequency distributions."""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

from src import config

CONF = 1 - config.SIGNIFICANCE_LEVEL


def descriptive_table(df: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    """Mean (with t-based CI), median, SD, variance, CV, range, quartiles, IQR, percentiles, skewness, kurtosis."""
    rows = []
    for c in cols:
        x = df[c].dropna()
        n = len(x)
        mean, sd = x.mean(), x.std()
        half = stats.t.ppf(1 - (1 - CONF) / 2, n - 1) * sd / np.sqrt(n)
        q = x.quantile([0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95])
        rows.append({
            "variable": c, "n": n, "mean": mean, "mean_ci_low": mean - half, "mean_ci_high": mean + half,
            "median": q[0.50], "std": sd, "variance": x.var(), "cv": sd / mean if mean else np.nan,
            "min": x.min(), "max": x.max(), "range": x.max() - x.min(),
            "p05": q[0.05], "p10": q[0.10], "q1": q[0.25], "q3": q[0.75], "iqr": q[0.75] - q[0.25],
            "p90": q[0.90], "p95": q[0.95], "skewness": x.skew(), "excess_kurtosis": x.kurt(),
        })
    return pd.DataFrame(rows)


def categorical_modes(df: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    """Mode is only meaningful for categorical/discrete coded variables, so it is reported only for them."""
    rows = []
    for c in cols:
        vc = df[c].value_counts()
        rows.append({"variable": c, "mode": vc.index[0], "mode_count": int(vc.iloc[0]),
                     "mode_share_pct": vc.iloc[0] / len(df) * 100, "n_categories": len(vc)})
    return pd.DataFrame(rows)


def frequency_distribution(x: pd.Series, edges: list[float], labels: list[str] | None = None) -> pd.DataFrame:
    """Frequency table over half-open classes [edges[i], edges[i+1])."""
    cut = pd.cut(x, bins=edges, right=False, labels=labels)
    freq = cut.value_counts(sort=False)
    out = pd.DataFrame({"class": freq.index.astype(str), "frequency": freq.values})
    out["relative_pct"] = out["frequency"] / out["frequency"].sum() * 100
    out["cumulative_pct"] = out["relative_pct"].cumsum()
    return out


def group_descriptives(df: pd.DataFrame, by: str, value: str) -> pd.DataFrame:
    """Per-group n, mean with t-based CI, SD, median, IQR."""
    rows = []
    for key, g in df.groupby(by):
        x = g[value].dropna()
        n = len(x)
        half = stats.t.ppf(1 - (1 - CONF) / 2, n - 1) * x.std() / np.sqrt(n) if n > 1 else np.nan
        rows.append({by: key, "n": n, "mean": x.mean(), "ci_low": x.mean() - half, "ci_high": x.mean() + half,
                     "std": x.std(), "median": x.median(), "iqr": x.quantile(0.75) - x.quantile(0.25)})
    return pd.DataFrame(rows)


DAILY_CNT_EDGES = list(range(0, 10_000, 1000))
HOURLY_CNT_EDGES = [1, 11, 26, 51, 101, 201, 301, 401, 501, 701, 1001]
HOURLY_CNT_LABELS = ["1-10", "11-25", "26-50", "51-100", "101-200", "201-300", "301-400", "401-500", "501-700", "701-1000"]
