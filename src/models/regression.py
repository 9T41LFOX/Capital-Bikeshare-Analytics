"""Regression models: baselines, candidates, cross-validation, selection, evaluation."""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any, Callable

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, RegressorMixin, clone
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import LinearRegression, PoissonRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

from src import config
from src.evaluation import metrics as M
from src.models.features import FEATURES, Fold, add_design_columns
from src.logging_config import get_logger

log = get_logger(__name__)


class GroupMeanBaseline(BaseEstimator, RegressorMixin):
    """Predict the training mean of `cnt` within groups of `keys` (unseen groups -> global training mean)."""

    def __init__(self, keys: tuple[str, ...] = ("hr", "workingday")):
        self.keys = keys

    def fit(self, X: pd.DataFrame, y):
        df = X[list(self.keys)].copy()
        df["_y"] = np.asarray(y, float)
        self.table_ = df.groupby(list(self.keys))["_y"].mean()
        self.global_mean_ = float(df["_y"].mean())
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        idx = pd.MultiIndex.from_frame(X[list(self.keys)]) if len(self.keys) > 1 else pd.Index(X[self.keys[0]])
        return self.table_.reindex(idx).fillna(self.global_mean_).to_numpy()


def _linear_preprocessor() -> Pipeline:
    cat = ["hr_wd", "mnth", "weekday", "weathersit"]
    num = ["temp", "temp_sq", "hum", "windspeed"]
    passthrough = ["holiday", "yr"]
    ct = ColumnTransformer([("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cat),
                            ("num", StandardScaler(), num), ("bin", "passthrough", passthrough)], remainder="drop")
    return Pipeline([("design", FunctionTransformer(add_design_columns, validate=False)), ("prep", ct)])


def _linear_pipeline(model) -> Pipeline:
    return Pipeline([("prep", _linear_preprocessor()), ("model", model)])


@dataclass
class ModelSpec:
    name: str
    description: str
    complexity: int                               # 0 = baseline reference; higher = more complex
    builder: Callable[..., BaseEstimator]
    grid: list[dict[str, Any]] = field(default_factory=lambda: [{}])
    is_baseline: bool = False


def model_specs(quick: bool = False) -> list[ModelSpec]:
    """All models evaluated. `quick=True` shrinks grids/trees so unit tests run fast (never used for real results)."""
    seed = config.RANDOM_SEED
    rf_trees = 30 if quick else 300
    hgb_grid = ([{"learning_rate": 0.1, "max_iter": 100, "max_leaf_nodes": 15}] if quick else
                [{"learning_rate": lr, "max_iter": it, "max_leaf_nodes": leaves}
                 for lr in (0.05, 0.1) for it in (200, 400) for leaves in (15, 31)])
    rf_grid = ([{"min_samples_leaf": 3, "max_features": 1.0}] if quick else
               [{"min_samples_leaf": leaf, "max_features": mf} for leaf in (2, 5) for mf in (0.5, 1.0)])
    poisson_grid = [{"alpha": 1e-2}] if quick else [{"alpha": a} for a in (1e-4, 1e-2, 1.0)]
    return [
        ModelSpec("Baseline: mean by hour x working day", "Training mean of cnt for each (hour, working-day) pair", 0,
                  lambda: GroupMeanBaseline(("hr", "workingday")), is_baseline=True),
        ModelSpec("Baseline: mean by hour x working day x season", "Training mean of cnt for each (hour, working-day, season)", 0,
                  lambda: GroupMeanBaseline(("hr", "workingday", "season")), is_baseline=True),
        ModelSpec("Linear Regression", "OLS on cnt; hour x working-day interaction, month, weekday, weather one-hot, temp, temp^2, hum, wind, yr, holiday", 1,
                  lambda: _linear_pipeline(LinearRegression())),
        ModelSpec("Poisson GLM", "Log-link count regression with the same design as Linear Regression (L2-penalised)", 2,
                  lambda alpha=1e-2: _linear_pipeline(PoissonRegressor(alpha=alpha, max_iter=2000)), poisson_grid),
        ModelSpec("HistGradientBoosting", "Gradient-boosted trees, squared-error loss, fixed iterations (no random early stopping)", 3,
                  lambda **p: HistGradientBoostingRegressor(early_stopping=False, random_state=seed, **p), hgb_grid),
        ModelSpec("HistGradientBoosting (Poisson loss)", "Gradient-boosted trees with Poisson loss for counts", 3,
                  lambda **p: HistGradientBoostingRegressor(loss="poisson", early_stopping=False, random_state=seed, **p), hgb_grid),
        ModelSpec("Random Forest", "Bagged regression trees", 4,
                  lambda **p: RandomForestRegressor(n_estimators=rf_trees, n_jobs=-1, random_state=seed, **p), rf_grid),
    ]


def predict_clipped(model: BaseEstimator, X: pd.DataFrame) -> np.ndarray:
    """Predictions floored at zero (a rental count cannot be negative); the floor is applied identically to every model."""
    return np.clip(np.asarray(model.predict(X), float), 0, None)


def cross_validate_spec(spec: ModelSpec, train: pd.DataFrame, folds: list[Fold]) -> pd.DataFrame:
    """Expanding-window CV for every parameter set in the spec's grid. Returns one row per (params, fold)."""
    rows = []
    X, y = train[FEATURES], train[config.REGRESSION_TARGET].to_numpy(float)
    for params in spec.grid:
        for fold in folds:
            model = spec.builder(**params)
            model.fit(X.iloc[fold.train_idx], y[fold.train_idx])
            pred = predict_clipped(model, X.iloc[fold.test_idx])
            rows.append({"model": spec.name, "params": str(params), "fold": fold.label, "n_train": len(fold.train_idx),
                         **M.summarize(y[fold.test_idx], pred)})
    return pd.DataFrame(rows)


def summarize_cv(cv: pd.DataFrame) -> pd.DataFrame:
    g = cv.groupby(["model", "params"])
    out = g.agg(rmse_mean=("rmse", "mean"), rmse_std=("rmse", "std"), mae_mean=("mae", "mean"), r2_mean=("r2", "mean"),
                wape_mean=("wape", "mean"), bias_mean=("bias", "mean")).reset_index()
    return out.fillna({"rmse_std": 0.0})


def best_params_per_model(cv_summary: pd.DataFrame) -> pd.DataFrame:
    idx = cv_summary.groupby("model")["rmse_mean"].idxmin()
    return cv_summary.loc[idx].reset_index(drop=True)


def select_model(best: pd.DataFrame, specs: list[ModelSpec], tolerance: float = config.PARSIMONY_TOLERANCE) -> tuple[str, dict[str, Any]]:
    """Parsimony rule (fixed in advance): among non-baseline models within `tolerance` of the best mean CV RMSE,
    choose the least complex; ties go to the lower RMSE. Selection never uses the hold-out set."""
    cx = {s.name: s.complexity for s in specs}
    cand = best[~best["model"].isin([s.name for s in specs if s.is_baseline])].copy()
    best_rmse = cand["rmse_mean"].min()
    eligible = cand[cand["rmse_mean"] <= best_rmse * (1 + tolerance)].copy()
    eligible["complexity"] = eligible["model"].map(cx)
    chosen = eligible.sort_values(["complexity", "rmse_mean"]).iloc[0]
    detail = {"rule": f"simplest model within {tolerance:.0%} of the best mean CV RMSE", "best_cv_rmse": float(best_rmse),
              "best_cv_model": str(cand.loc[cand["rmse_mean"].idxmin(), "model"]), "threshold_rmse": float(best_rmse * (1 + tolerance)),
              "eligible_models": eligible[["model", "rmse_mean", "complexity"]].to_dict(orient="records"), "chosen": str(chosen["model"]),
              "chosen_params": str(chosen["params"])}
    return str(chosen["model"]), detail
