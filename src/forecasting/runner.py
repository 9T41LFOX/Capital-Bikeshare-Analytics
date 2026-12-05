"""Run the forecasting study: diagnostics, walk-forward validation, selection, calibration, future projection, outputs."""
from __future__ import annotations

import time
import traceback
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src import config
from src.forecasting import diagnostics as D
from src.forecasting import validation as V
from src.forecasting.models import Forecaster, default_forecasters
from src.io_utils import write_csv, write_json
from src.logging_config import get_logger

log = get_logger(__name__)
PROJECTION_LABEL = "Model-generated projection from 2011-2012 historical data. Not verified real-time demand."


def preflight(series: pd.Series, forecasters: list[Forecaster], n_train: int = 400, horizon: int = 7) -> pd.DataFrame:
    """Fit every model once and report what happened. Fast check that the installed libraries behave as the code expects."""
    y, rows = series.to_numpy(float)[:n_train], []
    for f in forecasters:
        t0 = time.time()
        try:
            r = f.fit_forecast(y, horizon)
            ok = bool(np.all(np.isfinite(r.mean)) and np.all(r.mean > 0))
            rows.append({"model": f.name, "family": f.family, "status": "OK" if ok else "BAD OUTPUT", "seconds": round(time.time() - t0, 1),
                         "first_forecasts": ", ".join(f"{v:,.0f}" for v in r.mean[:3]), "intervals": "yes" if r.lower else "no",
                         "ordered": bool(r.lower is None or all(np.all(r.lower[lv] <= r.mean + 1e-9) and np.all(r.mean <= r.upper[lv] + 1e-9) for lv in r.lower)),
                         "converged": r.meta.get("converged", "n/a"), "error": ""})
        except Exception as exc:  # noqa: BLE001
            frames = traceback.extract_tb(exc.__traceback__)[-3:]
            where = " <- ".join(f"{Path(fr.filename).name}:{fr.lineno} in {fr.name}" for fr in reversed(frames))
            rows.append({"model": f.name, "family": f.family, "status": "FAILED", "seconds": round(time.time() - t0, 1), "first_forecasts": "",
                         "intervals": "", "ordered": "", "converged": "", "error": f"{type(exc).__name__}: {exc}   [at {where}]"})
    return pd.DataFrame(rows)


def holiday_stress_test(series: pd.Series, forecasters: list[Forecaster], origin_date: str = "2012-01-01", horizon: int = config.FORECAST_MAX_HORIZON) -> pd.DataFrame:
    """Supplementary single-case check, NOT used for selection: forecast the 30 days after the 2011 holiday slump from data up to 31 Dec 2011.

    It mirrors the situation of the real projection (a forecast made right after the Christmas-week slump). With only one case it
    illustrates a failure mode; it is not statistical evidence.
    """
    cols = ["model", "train_end", "mean_forecast", "actual_mean", "mae", "bias", "bias_pct", "note"]
    ts = pd.Timestamp(origin_date)
    if ts not in series.index:
        return pd.DataFrame(columns=cols)
    T = int(series.index.get_loc(ts))
    y = series.to_numpy(float)
    if T + horizon > len(y):
        return pd.DataFrame(columns=cols)
    actual = y[T:T + horizon]
    rows = []
    for f in forecasters:
        try:
            fm = f.fit_forecast(y[:T], horizon).mean
            rows.append({"model": f.name, "train_end": series.index[T - 1], "mean_forecast": float(fm.mean()), "actual_mean": float(actual.mean()),
                         "mae": float(np.abs(actual - fm).mean()), "bias": float((fm - actual).mean()),
                         "bias_pct": float((fm.mean() / actual.mean() - 1) * 100), "note": ""})
        except Exception as exc:  # noqa: BLE001
            rows.append({"model": f.name, "train_end": series.index[T - 1], "mean_forecast": np.nan, "actual_mean": float(actual.mean()), "mae": np.nan,
                         "bias": np.nan, "bias_pct": np.nan, "note": f"{type(exc).__name__}: {exc}"})
    return pd.DataFrame(rows, columns=cols)


def projection_reliability(series: pd.Series, threshold: float = 0.7) -> dict[str, Any]:
    """Flag a forecast origin that follows a sharp drop: the last 7 days far below the three weeks before them."""
    y = series.to_numpy(float)
    last7, prev21 = float(y[-7:].mean()), float(y[-28:-7].mean())
    ratio = last7 / prev21
    flag = bool(ratio < threshold)
    note = (f"The last 7 days average {last7:,.0f} rentals/day, only {ratio:.0%} of the previous three weeks ({prev21:,.0f}). Models that weight recent days "
            f"heavily will carry this dip forward, so the projection is probably too low.") if flag else ""
    return {"last7_mean": last7, "previous21_mean": prev21, "ratio": ratio, "threshold": threshold, "flag": flag, "note": note}


def _dirs(out_root: Path | None) -> dict[str, Path]:
    if out_root is None:
        return {"models": config.MODELS_DIR, "results": config.MODEL_RESULTS_DIR, "tables": config.TABLES_DIR, "metrics": config.METRICS_DIR,
                "figures": config.FIGURES_DIR, "docs": config.DOCS_DIR}
    return {"models": out_root / "models", "results": out_root / "reports" / "model_results", "tables": out_root / "reports" / "tables",
            "metrics": out_root / "reports" / "metrics", "figures": out_root / "reports" / "figures", "docs": out_root / "docs"}


def future_forecasts(series: pd.Series, forecasters: list[Forecaster], chosen: str, horizon: int, calibration: dict) -> tuple[pd.DataFrame, pd.DataFrame, list[str]]:
    y = series.to_numpy(float)
    dates = pd.date_range(series.index[-1] + pd.Timedelta(days=1), periods=horizon, freq="D")
    h = np.arange(1, horizon + 1)
    all_means: dict[str, np.ndarray] = {}
    chosen_res, notes = None, []
    for f in forecasters:
        try:
            res = f.fit_forecast(y, horizon)
            all_means[f.name] = res.mean
            if f.name == chosen:
                chosen_res = res
        except Exception as exc:  # noqa: BLE001
            notes.append(f"{f.name}: future fit failed ({type(exc).__name__}: {exc})")
    if chosen_res is None:
        raise RuntimeError(f"selected model '{chosen}' could not be fitted on the full series: {notes}")
    all_df = pd.DataFrame({"date": dates, "h": h, **all_means})
    sel = pd.DataFrame({"kind": "future projection", "model": chosen, "date": dates, "h": h, "forecast": chosen_res.mean})
    for level, (lo, hi) in V.LEVEL_COLS.items():
        has = bool(chosen_res.lower and level in chosen_res.lower)
        sel[f"model_{lo}"] = chosen_res.lower[level] if has else np.nan
        sel[f"model_{hi}"] = chosen_res.upper[level] if has else np.nan
        cl, ch = V.apply_calibration(chosen_res.mean, h, calibration, int(level * 100))
        sel[f"calibrated_{lo}"], sel[f"calibrated_{hi}"] = cl, ch
    sel["label"] = PROJECTION_LABEL
    return all_df, sel, notes


def run_forecasting(series: pd.Series, forecasters: list[Forecaster] | None = None, out_root: Path | None = None,
                    horizon: int = config.FORECAST_MAX_HORIZON, first_origin: int = config.FORECAST_FIRST_ORIGIN_INDEX,
                    step: int = config.FORECAST_ORIGIN_STEP, cache_dir: Path | None = None,
                    save_figures: bool = True, write_docs: bool = True) -> dict[str, Any]:
    t0 = time.time()
    forecasters = forecasters or default_forecasters()
    dirs = _dirs(out_root)

    diag = D.run_diagnostics(series)
    write_csv(diag["weekday_index"], dirs["tables"] / "forecast_diag_weekday_index.csv")
    write_csv(diag["acf"], dirs["tables"] / "forecast_diag_acf.csv")
    write_csv(diag["stationarity"], dirs["tables"] / "forecast_diag_stationarity.csv")
    write_csv(diag["decomposition"].reset_index(), dirs["tables"] / "forecast_diag_decomposition.csv")

    fc, failures, origins = V.rolling_origin(series, forecasters, horizon, first_origin, step, cache_dir, progress=log.info)
    if fc.empty:
        raise RuntimeError("no model produced any forecast; run `python main.py forecast-check` for details")
    metrics = V.evaluate(fc, series, len(origins))
    summary = V.model_summary(metrics, forecasters)
    summary = summary.merge(fc.groupby("model")["converged"].mean().rename("share_converged").reset_index(), on="model", how="left")
    chosen, selection = V.select_model(summary)
    steps = V.error_by_step(fc)

    chosen_fc = fc[fc["model"] == chosen]
    calibration = V.fit_calibration(chosen_fc)
    cal_check = V.calibration_check(chosen_fc)
    future_all, future_sel, notes = future_forecasts(series, forecasters, chosen, horizon, calibration)
    rel = projection_reliability(series)
    future_sel["reliability_flag"], future_sel["reliability_note"] = rel["flag"], rel["note"]
    stress = holiday_stress_test(series, forecasters)

    res = dirs["results"]
    write_csv(fc, res / "forecast_validation_forecasts.csv")
    write_csv(metrics, res / "forecast_metrics.csv")
    write_csv(summary, res / "forecast_model_summary.csv")
    write_csv(steps, res / "forecast_error_by_step.csv")
    write_csv(failures, res / "forecast_failures.csv")
    write_csv(future_sel, res / "forecast_future_selected.csv")
    write_csv(future_all, res / "forecast_future_all_models.csv")
    write_csv(stress, res / "forecast_stress_test_post_holiday.csv")
    info = {
        "selected_model": chosen, "selection": selection, "n_origins": len(origins), "origin_step_days": step, "horizon": horizon,
        "first_forecast_date": str(series.index[origins[0]].date()), "last_forecast_date": str(series.index[origins[-1] + horizon - 1].date()),
        "history": [str(series.index[0].date()), str(series.index[-1].date())], "n_days": len(series),
        "future_period": [str(future_sel["date"].min().date()), str(future_sel["date"].max().date())], "projection_label": PROJECTION_LABEL,
        "calibration": calibration, "calibration_check": cal_check, "diagnostics": {"strengths": diag["strengths"], "annual": diag["annual"]},
        "n_failures": int(len(failures)), "future_fit_notes": notes, "reliability": rel, "stress_test": stress.to_dict(orient="records"), "elapsed_seconds": round(time.time() - t0, 1)}
    write_json(dirs["metrics"] / "forecast_metrics.json", info)
    write_json(dirs["models"] / config.FORECAST_METADATA_FILE.name, {
        "selected_model": chosen, "trained_through": str(series.index[-1].date()), "future_period": info["future_period"],
        "projection_label": PROJECTION_LABEL, "calibration": calibration, "note": "Forecasts are precomputed in reports/model_results; no pickled model is needed."})

    figures: list[str] = []
    if save_figures:
        from src.visualization import forecast_plots as FP
        figures = FP.save_all(series, fc, metrics, summary, steps, future_sel, chosen, diag, dirs["figures"], future_all, rel)
    if write_docs:
        from src.forecasting.report import render_forecast_section
        from src.models.justification import write_section
        write_section(dirs["docs"], "forecasting", render_forecast_section(info, summary, metrics, failures, future_sel, diag, forecasters))
    info["figures"] = figures
    log.info("forecasting complete in %.0fs; selected: %s", time.time() - t0, chosen)
    return {"info": info, "summary": summary, "metrics": metrics, "failures": failures, "future": future_sel, "future_all": future_all, "fc": fc, "diag": diag}
