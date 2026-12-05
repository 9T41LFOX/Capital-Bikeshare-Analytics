"""Rolling-origin (walk-forward) validation, forecast metrics, model selection and empirical interval calibration.

At every origin T each model is fitted ONLY on observations before T and asked for the next `horizon` days, so no
future information can leak. The same origins are used for every model.
"""
from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd

from src import config
from src.evaluation import metrics as M
from src.forecasting.models import Forecaster
from src.logging_config import get_logger

log = get_logger(__name__)
HORIZONS = config.FORECAST_HORIZONS
LEVEL_COLS = {0.80: ("lower80", "upper80"), 0.95: ("lower95", "upper95")}


def origin_indices(n: int, first_origin: int, step: int, horizon: int) -> list[int]:
    """Training length T of each origin: train on y[:T], forecast y[T:T+horizon]."""
    return list(range(first_origin, n - horizon + 1, step))


def _rows_for(model: Forecaster, y: np.ndarray, dates: pd.DatetimeIndex, T: int, horizon: int) -> tuple[pd.DataFrame | None, str | None]:
    try:
        res = model.fit_forecast(y[:T], horizon)
        if not np.all(np.isfinite(res.mean)) or np.any(res.mean <= 0):
            return None, "non-finite or non-positive forecast"
    except Exception as exc:  # noqa: BLE001 - a failed fit is recorded, not fatal
        return None, f"{type(exc).__name__}: {exc}"
    h = np.arange(1, horizon + 1)
    df = pd.DataFrame({"model": model.name, "origin_index": T, "train_end": dates[T - 1], "h": h, "date": dates[T:T + horizon],
                       "actual": y[T:T + horizon], "forecast": res.mean, "converged": res.meta.get("converged", True)})
    for level, (lo_col, hi_col) in LEVEL_COLS.items():
        df[lo_col] = res.lower[level] if res.lower and level in res.lower else np.nan
        df[hi_col] = res.upper[level] if res.upper and level in res.upper else np.nan
    return df, None


def rolling_origin(series: pd.Series, forecasters: list[Forecaster], horizon: int = config.FORECAST_MAX_HORIZON,
                   first_origin: int = config.FORECAST_FIRST_ORIGIN_INDEX, step: int = config.FORECAST_ORIGIN_STEP,
                   cache_dir: Path | None = None, progress: Callable[[str], None] | None = None) -> tuple[pd.DataFrame, pd.DataFrame, list[int]]:
    """Walk-forward forecasts for every model. Returns (forecasts, failures, origins)."""
    y, dates = series.to_numpy(float), series.index
    origins = origin_indices(len(y), first_origin, step, horizon)
    frames, failures = [], []
    for model in forecasters:
        cache = None
        if cache_dir is not None:
            key = hashlib.md5(f"{model.name}|{len(y)}|{first_origin}|{step}|{horizon}|{float(y.sum())}".encode()).hexdigest()[:10]
            cache = cache_dir / f"fc_{key}.csv"
            if cache.exists():
                frames.append(pd.read_csv(cache, parse_dates=["train_end", "date"]))
                if progress:
                    progress(f"{model.name}: loaded from cache")
                continue
        model_frames, n_fail = [], 0
        for i, T in enumerate(origins):
            df, err = _rows_for(model, y, dates, T, horizon)
            if df is None:
                failures.append({"model": model.name, "origin_index": T, "train_end": dates[T - 1], "error": err})
                n_fail += 1
            else:
                model_frames.append(df)
        if progress:
            progress(f"{model.name}: {len(origins) - n_fail}/{len(origins)} origins")
        if model_frames:
            combined = pd.concat(model_frames, ignore_index=True)
            frames.append(combined)
            if cache is not None and n_fail == 0:
                cache_dir.mkdir(parents=True, exist_ok=True)
                combined.to_csv(cache, index=False)
    fc = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
    return fc, pd.DataFrame(failures, columns=["model", "origin_index", "train_end", "error"]), origins


def evaluate(fc: pd.DataFrame, series: pd.Series, n_origins_total: int, horizons: tuple[int, ...] = HORIZONS, m: int = 7) -> pd.DataFrame:
    """Accuracy and interval metrics per model and horizon (using the first H steps of every forecast)."""
    y = series.to_numpy(float)
    scale = {int(T): M.seasonal_naive_scale(y[:int(T)], m) for T in fc["origin_index"].unique()}
    rows = []
    for model, g in fc.groupby("model", sort=False):
        completeness = g["origin_index"].nunique() / n_origins_total
        for H in horizons:
            gh = g[g["h"] <= H]
            err = gh["actual"] - gh["forecast"]
            per_origin = gh.assign(ae=err.abs()).groupby("origin_index")["ae"].mean()
            ratios = [v / scale[int(T)] for T, v in per_origin.items() if scale[int(T)] > 0]
            mase = float(np.mean(ratios)) if ratios else float("nan")          # NaN if the series is perfectly periodic
            row = {"model": model, "horizon": H, "n_origins": gh["origin_index"].nunique(), "n_forecasts": len(gh), "completeness": completeness,
                   "mae": float(err.abs().mean()), "rmse": float(np.sqrt((err ** 2).mean())), "mase": mase,
                   "smape": M.smape(gh["actual"], gh["forecast"]), "bias": float((gh["forecast"] - gh["actual"]).mean())}
            for level, (lo, hi) in LEVEL_COLS.items():
                ok = gh[lo].notna()
                row[f"coverage{int(level * 100)}"] = M.coverage(gh.loc[ok, "actual"], gh.loc[ok, lo], gh.loc[ok, hi]) if ok.any() else np.nan
                row[f"width{int(level * 100)}"] = M.mean_width(gh.loc[ok, lo], gh.loc[ok, hi]) if ok.any() else np.nan
            rows.append(row)
    return pd.DataFrame(rows)


def error_by_step(fc: pd.DataFrame) -> pd.DataFrame:
    """MAE at each forecast step h for each model."""
    out = fc.assign(ae=(fc["actual"] - fc["forecast"]).abs()).groupby(["model", "h"])["ae"].mean().rename("mae").reset_index()
    return out


def model_summary(metrics: pd.DataFrame, forecasters: list[Forecaster]) -> pd.DataFrame:
    info = {f.name: (f.family, f.complexity, f.description) for f in forecasters}
    g = metrics.groupby("model", sort=False)
    out = g.agg(avg_mase=("mase", "mean"), avg_mae=("mae", "mean"), avg_rmse=("rmse", "mean"), completeness=("completeness", "first")).reset_index()
    out["family"] = out["model"].map(lambda n: info[n][0])
    out["complexity"] = out["model"].map(lambda n: info[n][1])
    out["description"] = out["model"].map(lambda n: info[n][2])
    return out.sort_values("avg_mase").reset_index(drop=True)


def select_model(summary: pd.DataFrame, tolerance: float = config.FORECAST_PARSIMONY_TOLERANCE,
                 min_completeness: float = config.FORECAST_MIN_COMPLETENESS) -> tuple[str, dict]:
    """Fixed rule: among models producing forecasts at >= 90% of origins, pick the simplest within `tolerance` of the best
    average MASE (ties to the lower MASE). Baselines can be selected: simpler is preferred when accuracy is comparable."""
    pool = summary[summary["completeness"] >= min_completeness]
    if pool.empty:
        raise ValueError("no model produced forecasts at enough origins")
    best = pool["avg_mase"].min()
    eligible = pool[pool["avg_mase"] <= best * (1 + tolerance)].sort_values(["complexity", "avg_mase"])
    chosen = eligible.iloc[0]
    snaive = summary[summary["model"].str.startswith("Seasonal naive")]
    sn = float(snaive["avg_mase"].iloc[0]) if len(snaive) else float("nan")
    detail = {"rule": f"simplest model within {tolerance:.0%} of the best average MASE over horizons {list(HORIZONS)}",
              "best_model": str(pool.loc[pool["avg_mase"].idxmin(), "model"]), "best_avg_mase": float(best),
              "threshold_avg_mase": float(best * (1 + tolerance)),
              "eligible": eligible[["model", "avg_mase", "complexity"]].to_dict(orient="records"), "chosen": str(chosen["model"]),
              "chosen_avg_mase": float(chosen["avg_mase"]), "seasonal_naive_avg_mase": sn,
              "improvement_vs_seasonal_naive_pct": float((1 - chosen["avg_mase"] / sn) * 100) if sn == sn else None,
              "excluded_for_incompleteness": summary.loc[summary["completeness"] < min_completeness, "model"].tolist()}
    return str(chosen["model"]), detail


# ---- empirical calibration of prediction intervals ----------------------------------------------------
def _bucket_label(b: tuple[int, int]) -> str:
    return f"{b[0]}-{b[1]}"


def fit_calibration(fc_model: pd.DataFrame, levels=config.FORECAST_LEVELS, buckets=config.FORECAST_CALIBRATION_BUCKETS) -> dict:
    """Quantiles of log(actual / forecast) by horizon bucket: multiplicative error bands learned from backtest errors."""
    logerr = np.log(fc_model["actual"] / fc_model["forecast"])
    cal: dict = {}
    for b in buckets:
        sel = logerr[(fc_model["h"] >= b[0]) & (fc_model["h"] <= b[1])]
        cal[_bucket_label(b)] = {f"{int(lv * 100)}": [float(sel.quantile((1 - lv) / 2)), float(sel.quantile((1 + lv) / 2))] for lv in levels} | {"n": int(len(sel))}
    return cal


def apply_calibration(mean: np.ndarray, h: np.ndarray, cal: dict, level: int) -> tuple[np.ndarray, np.ndarray]:
    lo, hi = np.empty(len(mean)), np.empty(len(mean))
    for label, vals in cal.items():
        a, b = (int(x) for x in label.split("-"))
        mask = (h >= a) & (h <= b)
        lo[mask] = mean[mask] * np.exp(vals[str(level)][0])
        hi[mask] = mean[mask] * np.exp(vals[str(level)][1])
    return lo, hi


def calibration_check(fc_model: pd.DataFrame) -> dict:
    """Honest check: calibrate on the earlier half of the origins, measure coverage on the later half."""
    origins = np.sort(fc_model["origin_index"].unique())
    cut = origins[len(origins) // 2]
    early, late = fc_model[fc_model["origin_index"] < cut], fc_model[fc_model["origin_index"] >= cut]
    cal = fit_calibration(early)
    out: dict = {"calibrated_on_origins": int(early["origin_index"].nunique()), "evaluated_on_origins": int(late["origin_index"].nunique())}
    for level in (80, 95):
        lo, hi = apply_calibration(late["forecast"].to_numpy(), late["h"].to_numpy(), cal, level)
        out[f"calibrated_coverage{level}"] = M.coverage(late["actual"], lo, hi)
        ok = late[f"lower{level}"].notna()
        out[f"model_based_coverage{level}"] = M.coverage(late.loc[ok, "actual"], late.loc[ok, f"lower{level}"], late.loc[ok, f"upper{level}"]) if ok.any() else None
    return out
