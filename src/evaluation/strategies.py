"""Business planning strategies compared by backtesting on the walk-forward forecasts (Phase 5).

A plan is a daily demand-readiness level in RENTALS PER DAY. There is no fleet, cost or revenue data, so nothing here is
measured in bikes or money; trade-offs are expressed as shortfall (plan below actual demand) and excess (plan above it).

Strategies
  A1  historical average: mean of the same weekday over all history before the forecast origin
  A2  historical seasonal pattern: mean of the same calendar month in the previous year
  B   forecast-informed: model forecast x (1 + buffer)
Any strategy can also carry a buffer, so strategies can be compared at equal coverage.
"""
from __future__ import annotations

from typing import Callable

import numpy as np
import pandas as pd

from src import config
from src.analysis import stat_tools as st

BUFFERS = np.round(np.arange(0.0, 1.5001, 0.05), 2)
TARGETS = (0.80, 0.90, 0.95)


def _weekday_means(y: pd.Series) -> dict[int, float]:
    return y.groupby(y.index.day_of_week).mean().to_dict()


def build_backtest_frame(fc: pd.DataFrame, series: pd.Series, model: str) -> pd.DataFrame:
    """One row per (origin, day ahead): actual demand, the model forecast and the two historical-average plans.

    Every plan uses only observations up to the origin's last training day, so none can see the day it plans for.
    """
    g = fc[fc["model"] == model].copy()
    if g.empty:
        raise ValueError(f"model '{model}' not found in the validation forecasts")
    a1, a2 = [], []
    for origin, rows in g.groupby("origin_index"):
        train_end = rows["train_end"].iloc[0]
        hist = series[:train_end]
        wk = _weekday_means(hist)
        month_means = hist.groupby([hist.index.year, hist.index.month]).mean()
        for d in rows["date"]:
            a1.append((origin, d, wk[d.day_of_week]))
            key = (d.year - 1, d.month)
            a2.append((origin, d, month_means.get(key, np.nan)))
    g = g.merge(pd.DataFrame(a1, columns=["origin_index", "date", "plan_A1"]), on=["origin_index", "date"])
    g = g.merge(pd.DataFrame(a2, columns=["origin_index", "date", "plan_A2"]), on=["origin_index", "date"])
    g["plan_B"] = g["forecast"]
    g["bucket"] = pd.cut(g["h"], [0, 7, 14, 30], labels=["1-7", "8-14", "15-30"])
    return g.dropna(subset=["plan_A2"]).reset_index(drop=True)


def plan_metrics(actual: np.ndarray, plan: np.ndarray, peak_quantile: float = 0.8) -> dict[str, float]:
    actual, plan = np.asarray(actual, float), np.asarray(plan, float)
    short, excess = np.clip(actual - plan, 0, None), np.clip(plan - actual, 0, None)
    peak = actual >= np.quantile(actual, peak_quantile)
    return {"n": int(len(actual)), "coverage": float(np.mean(plan >= actual)), "peak_day_coverage": float(np.mean(plan[peak] >= actual[peak])),
            "mean_shortfall": float(short.mean()), "mean_excess": float(excess.mean()),
            "excess_pct_of_total_demand": float(100 * excess.sum() / actual.sum()), "shortfall_pct_of_total_demand": float(100 * short.sum() / actual.sum()),
            "share_days_short_over_10pct": float(np.mean(short > 0.1 * actual)), "mean_plan": float(plan.mean()), "mean_actual": float(actual.mean()),
            "mae_plan_vs_actual": float(np.mean(np.abs(plan - actual)))}


STRATEGIES = {"A1 historical weekday average": "plan_A1", "A2 same month last year": "plan_A2", "B forecast-informed": "plan_B"}


def tradeoff_curve(frame: pd.DataFrame, buffers: np.ndarray = BUFFERS) -> pd.DataFrame:
    rows = []
    for name, col in STRATEGIES.items():
        for b in buffers:
            rows.append({"strategy": name, "buffer": float(b), **plan_metrics(frame["actual"], frame[col] * (1 + b))})
    return pd.DataFrame(rows)


def required_buffer(curve: pd.DataFrame, targets: tuple[float, ...] = TARGETS) -> pd.DataFrame:
    """Smallest buffer that reaches each coverage target, and what it costs in average excess (NaN if unreachable within the grid)."""
    rows = []
    for name, g in curve.groupby("strategy", sort=False):
        for t in targets:
            ok = g[g["coverage"] >= t]
            r = ok.iloc[0] if len(ok) else None
            rows.append({"strategy": name, "target_coverage": t, "buffer_needed": float(r["buffer"]) if r is not None else np.nan,
                         "coverage_achieved": float(r["coverage"]) if r is not None else np.nan,
                         "mean_excess": float(r["mean_excess"]) if r is not None else np.nan, "mean_shortfall": float(r["mean_shortfall"]) if r is not None else np.nan,
                         "excess_pct_of_total_demand": float(r["excess_pct_of_total_demand"]) if r is not None else np.nan,
                         "peak_day_coverage": float(r["peak_day_coverage"]) if r is not None else np.nan})
    return pd.DataFrame(rows)


def calibrated_buffer(frame: pd.DataFrame, plan_col: str = "plan_B", level: float = 0.80) -> float:
    """Default buffer for a strategy: the smallest uplift that would have covered `level` of the backtest days (never negative)."""
    return float(max(0.0, np.quantile(frame["actual"] / frame[plan_col] - 1, level)))


def calibration_check(frame: pd.DataFrame, plan_col: str = "plan_B", level: float = 0.80) -> dict[str, float]:
    """Honest check: choose the buffer on the earlier half of the origins and measure coverage on the later half."""
    origins = np.sort(frame["origin_index"].unique())
    cut = origins[len(origins) // 2]
    early, late = frame[frame["origin_index"] < cut], frame[frame["origin_index"] >= cut]
    b = calibrated_buffer(early, plan_col, level)
    return {"buffer_chosen_on_early_origins": b, "target_coverage": level, "coverage_on_later_origins": float(np.mean(late[plan_col] * (1 + b) >= late["actual"])),
            "n_early_origins": int(early["origin_index"].nunique()), "n_late_origins": int(late["origin_index"].nunique())}


def coverage_ci(frame: pd.DataFrame, plan_col: str, buffer: float, n_boot: int = 1000, block: int = 4) -> tuple[float, float]:
    """95% interval for coverage by moving-block bootstrap over forecast origins (neighbouring origins overlap, so they are not independent)."""
    origins = np.sort(frame["origin_index"].unique())
    by_origin = {o: float(np.mean(g[plan_col] * (1 + buffer) >= g["actual"])) for o, g in frame.groupby("origin_index")}
    vals = np.array([by_origin[o] for o in origins])
    boot = st.block_bootstrap(len(vals), lambda idx: vals[idx].mean(), n_boot=n_boot, block_length=min(block, len(vals)))
    return st.percentile_ci(boot)


def optimal_buffer(frame: pd.DataFrame, plan_col: str, cost_ratio: float, buffers: np.ndarray = np.round(np.arange(0, 2.0001, 0.01), 2)) -> dict[str, float]:
    """Buffer minimising  cost_ratio * mean_shortfall + mean_excess  (cost_ratio = how many times worse one unmet rental is than one idle unit of readiness).

    The ratio is a configurable ASSUMPTION, not data. Newsvendor logic: the optimum covers a share cost_ratio / (1 + cost_ratio) of days.
    """
    best = None
    for b in buffers:
        m = plan_metrics(frame["actual"], frame[plan_col] * (1 + b))
        loss = cost_ratio * m["mean_shortfall"] + m["mean_excess"]
        if best is None or loss < best["loss"]:
            best = {"buffer": float(b), "loss": float(loss), "coverage": m["coverage"], "mean_shortfall": m["mean_shortfall"], "mean_excess": m["mean_excess"]}
    return best


def by_bucket(frame: pd.DataFrame, buffers: dict[str, float]) -> pd.DataFrame:
    rows = []
    for name, col in STRATEGIES.items():
        for bucket, g in frame.groupby("bucket", observed=True):
            rows.append({"strategy": name, "buffer": buffers[name], "days_ahead": str(bucket), **plan_metrics(g["actual"], g[col] * (1 + buffers[name]))})
    return pd.DataFrame(rows)


def future_planning_levels(series: pd.Series, future: pd.DataFrame, buffer_b: float) -> pd.DataFrame:
    """Planning levels for the projection period under each strategy (illustration only; see the reliability warning)."""
    hist = series
    wk = _weekday_means(hist)
    month_means = hist.groupby([hist.index.year, hist.index.month]).mean()
    out = future[["date", "h", "forecast"]].copy()
    out["plan_A1"] = [wk[d.day_of_week] for d in out["date"]]
    out["plan_A2"] = [month_means.get((d.year - 1, d.month), np.nan) for d in out["date"]]
    out["plan_B"] = out["forecast"] * (1 + buffer_b)
    return out
