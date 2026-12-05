"""Run the sensitivity analysis: scenarios per season, robustness across model families, grids, curves, tables, figures, document."""
from __future__ import annotations

import ast
import json
from pathlib import Path
from typing import Any

import joblib
import pandas as pd

from src import config
from src.io_utils import write_csv, write_json
from src.logging_config import get_logger
from src.models import features as F
from src.models import regression as R
from src.models.predict import load_ranges
from src.models.regression_runner import _dirs
from src.sensitivity import scenarios as S

log = get_logger(__name__)
ALT_MODELS = ("Poisson GLM", "HistGradientBoosting")


def fit_alternative_models(hour: pd.DataFrame, best_csv: Path) -> dict[str, Any]:
    """Refit two other model families (same data and CV-selected settings) to test whether conclusions depend on one model."""
    best = pd.read_csv(best_csv).set_index("model")
    data = F.sorted_hourly(hour)
    X, y = data[F.FEATURES], data[config.REGRESSION_TARGET].to_numpy(float)
    out = {}
    for spec in R.model_specs():
        if spec.name in ALT_MODELS:
            out[spec.name] = spec.builder(**ast.literal_eval(best.loc[spec.name, "params"])).fit(X, y)
    return out


def run_sensitivity(hour: pd.DataFrame, out_root: Path | None = None, save_figures: bool = True, write_docs: bool = True) -> dict[str, Any]:
    dirs = _dirs(out_root)
    model_path = dirs["models"] / config.REGRESSION_MODEL_FILE.name
    eval_path = dirs["models"] / config.REGRESSION_EVAL_MODEL_FILE.name
    for p in (model_path, eval_path, dirs["results"] / "regression_feature_ranges.json", dirs["results"] / "regression_cv_best_per_model.csv"):
        if not p.exists():
            raise FileNotFoundError(f"{p} not found. Run: python main.py train-regression")
    model, eval_model = joblib.load(model_path), joblib.load(eval_path)
    ranges = load_ranges(dirs["results"] / "regression_feature_ranges.json")
    alt = fit_alternative_models(hour, dirs["results"] / "regression_cv_best_per_model.csv")
    _, holdout = F.chronological_split(hour)

    tables, grids_tw, grids_th, curves, profiles = [], [], [], [], []
    for season in (1, 2, 3, 4):
        prof = S.baseline_profile(hour, season)
        profiles.append(prof.assign(season_name=S.SEASON_NAME[season]))
        tables.append(S.run_scenarios(model, prof, ranges, alt_models=alt))
        grids_tw.append(S.run_grid(model, prof, ranges, "temp_weather"))
        grids_th.append(S.run_grid(model, prof, ranges, "temp_hum"))
        curves.append(S.response_curves(model, prof, ranges))
    scen, g_tw, g_th = pd.concat(tables, ignore_index=True), pd.concat(grids_tw, ignore_index=True), pd.concat(grids_th, ignore_index=True)
    curve, prof_all = pd.concat(curves, ignore_index=True), pd.concat(profiles, ignore_index=True)
    pop = S.population_sensitivity(eval_model, holdout, ranges)

    t = dirs["tables"]
    write_csv(scen, t / "sensitivity_scenarios.csv")
    write_csv(g_tw, t / "sensitivity_grid_temp_weather.csv")
    write_csv(g_th, t / "sensitivity_grid_temp_humidity.csv")
    write_csv(curve, t / "sensitivity_response_curves.csv")
    write_csv(pop, t / "sensitivity_population.csv")
    write_csv(prof_all, t / "sensitivity_baseline_profiles.csv")
    nonbase = scen[scen["group"] != "baseline"]
    meta_path = dirs["models"] / config.REGRESSION_METADATA_FILE.name
    model_name = json.loads(meta_path.read_text())["model"] if meta_path.exists() else "selected model"
    summary = {"model": model_name, "n_scenarios_per_season": int((scen["season"] == 1).sum()), "n_seasons": 4, "robustness_models": list(ALT_MODELS),
               "share_scenarios_all_models_agree_on_direction": float(nonbase["models_agree_on_direction"].mean()),
               "n_scenarios_clipped": int(scen["clipped"].sum()), "baseline_definition": "typical clear-weather 2012 working day per season (hourly medians)",
               "representative_months": S.SEASON_MONTH}
    write_json(dirs["metrics"] / "sensitivity_summary.json", summary)

    figures: list[str] = []
    if save_figures:
        from src.visualization import scenario_plots as SP
        figures = SP.save_sensitivity(scen, g_tw, g_th, curve, dirs["figures"])
    if write_docs:
        from src.sensitivity.report import write_sensitivity_section
        write_sensitivity_section(dirs["docs"], scen, g_tw, g_th, curve, pop, summary)
    log.info("sensitivity complete")
    return {"scenarios": scen, "grid_temp_weather": g_tw, "grid_temp_humidity": g_th, "curves": curve, "population": pop, "summary": summary, "figures": figures}
