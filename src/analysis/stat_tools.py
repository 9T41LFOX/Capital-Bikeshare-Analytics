"""Statistical building blocks (pure functions, unit-tested against known values).

Every formula used by the inferential tests is implemented here so it can be verified independently.
"""
from __future__ import annotations

from typing import Callable

import numpy as np
import pandas as pd
from scipy import stats

from src import config

ALPHA = config.SIGNIFICANCE_LEVEL
BLOCK_LENGTH = 28          # 4 whole weeks: each resampled block keeps the weekly rhythm intact
N_BOOT = 2000


# ---- resampling for autocorrelated series ----------------------------------------------------
def mbb_indices(n: int, block_length: int, rng: np.random.Generator) -> np.ndarray:
    """Moving-block-bootstrap indices: concatenate random contiguous blocks, truncate to length n."""
    n_blocks = int(np.ceil(n / block_length))
    starts = rng.integers(0, max(n - block_length, 0) + 1, size=n_blocks)
    idx = (starts[:, None] + np.arange(block_length)[None, :]).ravel()[:n]
    return np.minimum(idx, n - 1)


def block_bootstrap(n: int, statistic: Callable[[np.ndarray], float], n_boot: int = N_BOOT,
                    block_length: int = BLOCK_LENGTH, seed: int = config.RANDOM_SEED) -> np.ndarray:
    """Distribution of statistic(idx) over moving-block resamples of the row positions 0..n-1."""
    rng = np.random.default_rng(seed)
    out = np.empty(n_boot)
    for b in range(n_boot):
        out[b] = statistic(mbb_indices(n, block_length, rng))
    return out


def percentile_ci(samples: np.ndarray, level: float = 1 - ALPHA) -> tuple[float, float]:
    lo, hi = np.nanpercentile(samples, [(1 - level) / 2 * 100, (1 + level) / 2 * 100])
    return float(lo), float(hi)


# ---- effect sizes ----------------------------------------------------------------------------
def cohens_d(x1: np.ndarray, x2: np.ndarray) -> float:
    n1, n2 = len(x1), len(x2)
    sp = np.sqrt(((n1 - 1) * np.var(x1, ddof=1) + (n2 - 1) * np.var(x2, ddof=1)) / (n1 + n2 - 2))
    return float((np.mean(x1) - np.mean(x2)) / sp)


def rank_biserial(x1: np.ndarray, x2: np.ndarray) -> float:
    """r = 2*U1/(n1*n2) - 1; positive when values of group 1 tend to be larger."""
    u1 = stats.mannwhitneyu(x1, x2, alternative="two-sided").statistic
    return float(2 * u1 / (len(x1) * len(x2)) - 1)


def eta_squared(groups: list[np.ndarray]) -> float:
    allv = np.concatenate(groups)
    ss_total = np.sum((allv - allv.mean()) ** 2)
    ss_between = sum(len(g) * (g.mean() - allv.mean()) ** 2 for g in groups)
    return float(ss_between / ss_total)


def epsilon_squared(h_stat: float, n_total: int) -> float:
    return float(h_stat * (n_total + 1) / (n_total ** 2 - 1))


def magnitude(kind: str, value: float) -> str:
    """Conventional (Cohen) labels. They are rules of thumb, not business thresholds."""
    thresholds = {"d": (0.2, 0.5, 0.8), "r": (0.1, 0.3, 0.5), "eta2": (0.01, 0.06, 0.14)}[kind]
    a = abs(value)
    return "negligible" if a < thresholds[0] else "small" if a < thresholds[1] else "medium" if a < thresholds[2] else "large"


# ---- tests -------------------------------------------------------------------------------------
def welch_t(x1: np.ndarray, x2: np.ndarray, level: float = 1 - ALPHA) -> dict[str, float]:
    n1, n2 = len(x1), len(x2)
    v1, v2 = np.var(x1, ddof=1) / n1, np.var(x2, ddof=1) / n2
    se = np.sqrt(v1 + v2)
    diff = float(np.mean(x1) - np.mean(x2))
    df = (v1 + v2) ** 2 / (v1 ** 2 / (n1 - 1) + v2 ** 2 / (n2 - 1))
    t = diff / se
    p = 2 * stats.t.sf(abs(t), df)
    half = stats.t.ppf(1 - (1 - level) / 2, df) * se
    return {"statistic": float(t), "df": float(df), "p_value": float(p), "diff": diff,
            "ci_low": float(diff - half), "ci_high": float(diff + half)}


def welch_anova(groups: list[np.ndarray]) -> dict[str, float]:
    """Welch's heteroscedasticity-robust one-way ANOVA."""
    k = len(groups)
    n = np.array([len(g) for g in groups], float)
    m = np.array([g.mean() for g in groups])
    v = np.array([g.var(ddof=1) for g in groups])
    w = n / v
    big_w = w.sum()
    mw = (w * m).sum() / big_w
    lam = np.sum((1 - w / big_w) ** 2 / (n - 1))
    f = (np.sum(w * (m - mw) ** 2) / (k - 1)) / (1 + 2 * (k - 2) / (k ** 2 - 1) * lam)
    df2 = (k ** 2 - 1) / (3 * lam)
    return {"statistic": float(f), "df1": float(k - 1), "df2": float(df2), "p_value": float(stats.f.sf(f, k - 1, df2))}


def holm_adjust(p: list[float] | np.ndarray) -> np.ndarray:
    """Holm step-down adjusted p-values, returned in the original order."""
    p = np.asarray(p, float)
    m = len(p)
    order = np.argsort(p)
    adj_sorted = np.minimum(1.0, np.maximum.accumulate((m - np.arange(m)) * p[order]))
    out = np.empty(m)
    out[order] = adj_sorted
    return out


def fisher_ci(r: float, n: int, level: float = 1 - ALPHA) -> tuple[float, float]:
    z, se = np.arctanh(r), 1 / np.sqrt(n - 3)
    crit = stats.norm.ppf(1 - (1 - level) / 2)
    return float(np.tanh(z - crit * se)), float(np.tanh(z + crit * se))


def shapiro_summary(x: np.ndarray) -> dict[str, float]:
    w, p = stats.shapiro(x)
    return {"n": int(len(x)), "shapiro_W": float(w), "shapiro_p": float(p), "skewness": float(stats.skew(x, bias=False))}


def acf(x: np.ndarray, lag: int) -> float:
    z = np.asarray(x, float) - np.mean(x)
    return float(np.sum(z[:-lag] * z[lag:]) / np.sum(z ** 2))


def centred_ratio(series: pd.Series, window: int = 21) -> pd.Series:
    """y_t / centred mean of y over `window` days (21 = three whole weeks). Edges are NaN."""
    return series / series.rolling(window, center=True, min_periods=window).mean()
