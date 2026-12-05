"""Run the business scenario comparison on the saved walk-forward forecasts; write tables, figures and the document."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src import config
from src.evaluation import strategies as ST
from src.io_utils import write_csv, write_json
from src.logging_config import get_logger
from src.models.regression_runner import _dirs

log = get_logger(__name__)
COST_RATIOS = (1.0, 2.0, 3.0, 5.0)


def run_scenarios_analysis(series: pd.Series, out_root: Path | None = None, model: str | None = None, level: float = 0.80,
                           save_figures: bool = True, write_docs: bool = True) -> dict[str, Any]:
    dirs = _dirs(out_root)
    res = dirs["results"]
    fc_path = res / "forecast_validation_forecasts.csv"
    if not fc_path.exists():
        raise FileNotFoundError(f"{fc_path} not found. Run: python main.py forecast")
    fc = pd.read_csv(fc_path, parse_dates=["train_end", "date"])
    info = json.loads((dirs["metrics"] / "forecast_metrics.json").read_text())
    model = model or info["selected_model"]
    frame = ST.build_backtest_frame(fc, series, model)

    b_b = ST.calibrated_buffer(frame, "plan_B", level)
    buffers = {"A1 historical weekday average": 0.0, "A2 same month last year": 0.0, "B forecast-informed": b_b}

    practised = []
    for name, col in ST.STRATEGIES.items():
        m = ST.plan_metrics(frame["actual"], frame[col] * (1 + buffers[name]))
        lo, hi = ST.coverage_ci(frame, col, buffers[name])
        practised.append({"strategy": name, "buffer": buffers[name], **m, "coverage_ci_low": lo, "coverage_ci_high": hi})
    practised = pd.DataFrame(practised)

    curve = ST.tradeoff_curve(frame)
    required = ST.required_buffer(curve)
    equal_buffers = {n: float(required[(required["strategy"] == n) & (required["target_coverage"] == level)]["buffer_needed"].iloc[0]) for n in ST.STRATEGIES}
    bucket_practised = ST.by_bucket(frame, buffers)
    bucket_equal = ST.by_bucket(frame, {k: (0.0 if np.isnan(v) else v) for k, v in equal_buffers.items()})

    cost_rows = []
    for r in COST_RATIOS:
        for name, col in ST.STRATEGIES.items():
            cost_rows.append({"strategy": name, "cost_ratio": r, "implied_target_coverage": r / (1 + r), **ST.optimal_buffer(frame, col, r)})
    cost = pd.DataFrame(cost_rows)

    # B for every forecasting model (dashboard comparison)
    all_curves, all_required = [], []
    for m in fc["model"].unique():
        try:
            f = ST.build_backtest_frame(fc, series, m)
        except ValueError:
            continue
        c = ST.tradeoff_curve(f)
        c = c[c["strategy"] == "B forecast-informed"].assign(model=m)
        all_curves.append(c)
        all_required.append(ST.required_buffer(c).assign(model=m))
    all_curves, all_required = pd.concat(all_curves, ignore_index=True), pd.concat(all_required, ignore_index=True)

    check = ST.calibration_check(frame, "plan_B", level)
    future_path = res / "forecast_future_selected.csv"
    future_levels = None
    if future_path.exists():
        fut = pd.read_csv(future_path, parse_dates=["date"])
        future_levels = ST.future_planning_levels(series, fut, b_b)
        future_levels["reliability_flag"] = bool(fut["reliability_flag"].iloc[0]) if "reliability_flag" in fut else False
        write_csv(future_levels, res / "scenario_future_planning_levels.csv")

    write_csv(practised, res / "scenario_strategy_comparison.csv")
    write_csv(curve, res / "scenario_tradeoff_curve.csv")
    write_csv(required, res / "scenario_required_buffer.csv")
    write_csv(bucket_practised, res / "scenario_by_horizon_as_practised.csv")
    write_csv(bucket_equal, res / "scenario_by_horizon_equal_coverage.csv")
    write_csv(cost, res / "scenario_cost_ratio_sensitivity.csv")
    write_csv(all_curves, res / "scenario_tradeoff_all_models.csv")
    write_csv(all_required, res / "scenario_required_buffer_all_models.csv")
    summary = {"model": model, "target_coverage": level, "default_buffer": b_b, "n_origins": int(frame["origin_index"].nunique()), "n_rows": len(frame),
               "backtest_dates": [str(frame["date"].min().date()), str(frame["date"].max().date())], "mean_actual": float(frame["actual"].mean()),
               "sd_actual": float(frame["actual"].std()), "equal_coverage_buffers": equal_buffers, "calibration_check": check,
               "assumptions": {"buffer": "configurable; default = smallest uplift covering the target share of backtest days", "target_coverage": level,
                               "cost_ratio": "configurable assumption (not data); illustrative values 1, 2, 3, 5", "unit": "rentals per day; no fleet, cost or revenue data"}}
    write_json(dirs["metrics"] / "scenario_summary.json", summary)

    figures: list[str] = []
    if save_figures:
        from src.visualization import scenario_plots as SP
        figures = SP.save_strategy_figures(frame, curve, required, buffers, dirs["figures"], level)
    if write_docs:
        from src.evaluation.strategy_report import write_scenarios_section
        write_scenarios_section(dirs["docs"], summary, practised, required, bucket_practised, bucket_equal, cost, check, future_levels, info)
    log.info("scenario comparison complete (model: %s)", model)
    return {"summary": summary, "practised": practised, "curve": curve, "required": required, "cost": cost, "frame": frame, "future_levels": future_levels,
            "all_required": all_required, "figures": figures}
