"""Train, validate, select and evaluate the regression models; save models, results and metrics."""
from __future__ import annotations

import ast
import platform
import time
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.base import clone
from sklearn.inspection import permutation_importance

from src import config
from src.evaluation import metrics as M
from src.io_utils import write_csv, write_json
from src.logging_config import get_logger
from src.models import diagnostics as D
from src.models import features as F
from src.models import regression as R

log = get_logger(__name__)


def _dirs(out_root: Path | None) -> dict[str, Path]:
    if out_root is None:
        return {"models": config.MODELS_DIR, "results": config.MODEL_RESULTS_DIR, "tables": config.TABLES_DIR,
                "metrics": config.METRICS_DIR, "figures": config.FIGURES_DIR, "docs": config.DOCS_DIR}
    return {"models": out_root / "models", "results": out_root / "reports" / "model_results", "tables": out_root / "reports" / "tables",
            "metrics": out_root / "reports" / "metrics", "figures": out_root / "reports" / "figures", "docs": out_root / "docs"}


def _parse_params(text: str) -> dict[str, Any]:
    return ast.literal_eval(text)  # params were produced by str(dict) of plain numbers


def _cv_with_cache(spec: R.ModelSpec, train: pd.DataFrame, folds: list[F.Fold], cache_dir: Path | None, quick: bool) -> pd.DataFrame:
    """Cross-validate one model, optionally caching the result so an interrupted run can resume."""
    if cache_dir is None:
        return R.cross_validate_spec(spec, train, folds)
    slug = "".join(c if c.isalnum() else "_" for c in spec.name)
    path = cache_dir / f"cv_{slug}_{len(train)}_{'quick' if quick else 'full'}.csv"
    if path.exists():
        log.info("CV cache hit: %s", spec.name)
        return pd.read_csv(path)
    result = R.cross_validate_spec(spec, train, folds)
    write_csv(result, path)
    log.info("CV done: %s", spec.name)
    return result


def train_and_evaluate(hour: pd.DataFrame, out_root: Path | None = None, quick: bool = False,
                       save_figures: bool = True, write_docs: bool = True, cv_cache_dir: Path | None = None) -> dict[str, Any]:
    t0 = time.time()
    dirs = _dirs(out_root)
    F.assert_no_leakage(F.FEATURES)
    train, test = F.chronological_split(hour)
    folds = F.expanding_window_folds(train)
    specs = R.model_specs(quick=quick)
    log.info("train %d rows (%s to %s) | hold-out %d rows (%s to %s)", len(train), train["dteday"].min().date(),
             train["dteday"].max().date(), len(test), test["dteday"].min().date(), test["dteday"].max().date())

    # 1. cross-validation inside the training period (hold-out untouched)
    cv = pd.concat([_cv_with_cache(s, train, folds, cv_cache_dir, quick) for s in specs], ignore_index=True)
    cv_summary = R.summarize_cv(cv)
    best = R.best_params_per_model(cv_summary)
    chosen_name, selection = R.select_model(best, specs)
    log.info("selected model: %s (%.0fs elapsed)", chosen_name, time.time() - t0)

    # 2. fit each model (best params) on the training period; score the hold-out once
    X_tr, y_tr = train[F.FEATURES], train[config.REGRESSION_TARGET].to_numpy(float)
    X_te, y_te = test[F.FEATURES], test[config.REGRESSION_TARGET].to_numpy(float)
    event = D.in_event_window(test["dteday"])
    fitted: dict[str, Any] = {}
    preds = pd.DataFrame({"datetime": test["datetime"], "dteday": test["dteday"], "hr": test["hr"], "workingday": test["workingday"],
                          "weathersit": test["weathersit"], "actual": y_te, "in_event_window": event})
    rows = []
    for spec in specs:
        params = _parse_params(best.loc[best["model"] == spec.name, "params"].iloc[0])
        model = spec.builder(**params).fit(X_tr, y_tr)
        fitted[spec.name] = (model, params)
        p = R.predict_clipped(model, X_te)
        n_floor = int((np.asarray(model.predict(X_te), float) < 0).sum())
        preds[spec.name] = p
        for scope, mask in (("all hold-out days", np.ones(len(y_te), bool)), ("excluding event window", ~event)):
            rows.append({"model": spec.name, "scope": scope, "baseline": spec.is_baseline, "params": str(params),
                         "n_predictions_floored_at_zero": n_floor, **M.summarize(y_te[mask], p[mask])})
    holdout = pd.DataFrame(rows)
    raw_pred = np.asarray(fitted[chosen_name][0].predict(X_te), float)
    n_clipped = int((raw_pred < 0).sum())

    # 3. diagnostics for the selected model
    final_model, final_params = fitted[chosen_name]
    p_final = preds[chosen_name].to_numpy()
    resid = D.residual_summary(test, p_final)
    resid["n_predictions_clipped_at_zero"] = n_clipped
    resid.pop("share_predictions_clipped_at_zero_note", None)
    test_diag = test.assign(month_label=test["dteday"].dt.strftime("%Y-%m"))
    group_tables = {"hour": D.error_by_group(test_diag, p_final, "hr"), "workingday": D.error_by_group(test_diag, p_final, "workingday"),
                    "weathersit": D.error_by_group(test_diag, p_final, "weathersit"), "month": D.error_by_group(test_diag, p_final, "month_label")}
    base_name = specs[0].name
    hour_vs_base = D.error_by_group(test_diag, preds[base_name].to_numpy(), "hr").rename(columns={"mae": "baseline_mae", "bias": "baseline_bias", "wape": "baseline_wape"})
    group_tables["hour"] = group_tables["hour"].merge(hour_vs_base[["hr", "baseline_mae"]], on="hr")

    imp = permutation_importance(final_model, X_te, y_te, scoring="neg_root_mean_squared_error", n_repeats=3 if quick else 10,
                                 random_state=config.RANDOM_SEED, n_jobs=1)
    importance = pd.DataFrame({"feature": F.FEATURES, "rmse_increase": imp.importances_mean, "rmse_increase_std": imp.importances_std,
                               "method": "permutation on hold-out"})

    # 4. ablation: remove `yr` (system-growth proxy) and refit the selected model
    spec_final = next(s for s in specs if s.name == chosen_name)
    keep = [c for c in F.FEATURES if c != "yr"]
    abl_model = spec_final.builder(**final_params)
    if chosen_name in {"Linear Regression", "Poisson GLM"}:
        abl_X_tr, abl_X_te = X_tr.assign(yr=0), X_te.assign(yr=0)       # constant column: no information, pipeline unchanged
    else:
        abl_X_tr, abl_X_te = X_tr[keep], X_te[keep]
    abl_model.fit(abl_X_tr, y_tr)
    abl = M.summarize(y_te, np.clip(np.asarray(abl_model.predict(abl_X_te), float), 0, None))
    # `yr` is constant (=1) in the hold-out, so permuting it changes nothing; its importance is measured by ablation instead.
    importance.loc[importance["feature"] == "yr", ["rmse_increase", "rmse_increase_std", "method"]] = \
        [abl["rmse"] - M.rmse(y_te, p_final), np.nan, "ablation: refit without yr (permutation is uninformative, yr is constant in the hold-out)"]
    importance = importance.sort_values("rmse_increase", ascending=False).reset_index(drop=True)

    # 5. refit the selected configuration on ALL observed data for deployment (dashboard, sensitivity)
    all_data = F.sorted_hourly(hour)
    full_model = spec_final.builder(**final_params).fit(all_data[F.FEATURES], all_data[config.REGRESSION_TARGET].to_numpy(float))
    dirs["models"].mkdir(parents=True, exist_ok=True)
    joblib.dump(final_model, dirs["models"] / config.REGRESSION_EVAL_MODEL_FILE.name, compress=3)
    joblib.dump(full_model, dirs["models"] / config.REGRESSION_MODEL_FILE.name, compress=3)
    write_json(dirs["models"] / config.REGRESSION_METADATA_FILE.name, {
        "model": chosen_name, "params": final_params, "features": F.FEATURES, "target": config.REGRESSION_TARGET,
        "evaluated_model_trained_on": [str(train["dteday"].min().date()), str(train["dteday"].max().date())],
        "deployed_model_trained_on": [str(all_data["dteday"].min().date()), str(all_data["dteday"].max().date())],
        "sklearn_version": sklearn.__version__, "python_version": platform.python_version(), "random_seed": config.RANDOM_SEED,
        "note": "Hold-out metrics describe the train-only model. The deployed model has the same configuration refit on all data."})

    # 6. write tables / metrics
    res = dirs["results"]
    write_csv(preds, res / "regression_holdout_predictions.csv")
    write_csv(cv, res / "regression_cv_scores.csv")
    write_csv(cv_summary, res / "regression_cv_summary.csv")
    write_csv(best, res / "regression_cv_best_per_model.csv")
    write_csv(holdout, res / "regression_holdout_metrics.csv")
    write_csv(importance, res / "regression_feature_importance.csv")
    for name, tbl in group_tables.items():
        write_csv(tbl, dirs["tables"] / f"regression_error_by_{name}.csv")
    write_json(res / "regression_feature_ranges.json", D.feature_ranges(hour))

    final_rows = holdout[(holdout["model"] == chosen_name)].set_index("scope")
    metrics = {
        "training_period": [str(train["dteday"].min().date()), str(train["dteday"].max().date())], "n_train": len(train),
        "test_period": [str(test["dteday"].min().date()), str(test["dteday"].max().date())], "n_test": len(test),
        "event_window": list(config.EVENT_WINDOW), "n_test_in_event_window": int(event.sum()),
        "cv_folds": [{"label": f.label, "n_train": len(f.train_idx), "n_test": len(f.test_idx)} for f in folds],
        "selection": selection, "selected_model": chosen_name, "selected_params": final_params,
        "holdout_selected": {k: final_rows.loc[k, ["n", "mae", "rmse", "r2", "wape", "bias", "median_ae"]].to_dict() for k in final_rows.index},
        "ablation_without_yr": abl, "residuals": resid, "feature_importance": importance.to_dict(orient="records"),
        "quick_mode": quick, "elapsed_seconds": round(time.time() - t0, 1)}
    write_json(dirs["metrics"] / "regression_metrics.json", metrics)

    figures: list[str] = []
    if save_figures:
        from src.visualization import regression_plots as RP
        figures = RP.save_all(test, preds, chosen_name, cv_summary, best, holdout, importance, group_tables, dirs["figures"])
    if write_docs:
        from src.models.justification import write_section
        from src.models.regression_report import render_model_justification
        write_section(dirs["docs"], "regression", render_model_justification(metrics, cv_summary, best, holdout, importance, group_tables, specs))
    metrics["figures"] = figures
    log.info("regression complete in %.0fs", time.time() - t0)
    return {"metrics": metrics, "holdout": holdout, "cv_summary": cv_summary, "best": best, "importance": importance, "group_tables": group_tables}
