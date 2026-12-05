import numpy as np
import pandas as pd

from src.models import features as F
from src.models import regression as R


def test_group_mean_baseline_matches_manual_means_and_falls_back(hour_clean):
    train, _ = F.chronological_split(hour_clean)
    m = R.GroupMeanBaseline(("hr", "workingday")).fit(train[F.FEATURES], train["cnt"])
    manual = train[(train["hr"] == 17) & (train["workingday"] == 1)]["cnt"].mean()
    X = pd.DataFrame({"hr": [17, 17], "workingday": [1, 7]})
    pred = m.predict(X)
    assert np.isclose(pred[0], manual) and np.isclose(pred[1], train["cnt"].mean())     # unseen group -> global mean


def test_specs_are_complete_and_baselines_flagged():
    specs = R.model_specs()
    names = [s.name for s in specs]
    assert len(names) == len(set(names)) == 7
    assert [s.is_baseline for s in specs].count(True) == 2
    assert {"Linear Regression", "Random Forest", "HistGradientBoosting"} <= set(names)


def test_predictions_are_floored_at_zero(hour_clean):
    train, test = F.chronological_split(hour_clean)
    spec = next(s for s in R.model_specs(quick=True) if s.name == "Linear Regression")
    model = spec.builder().fit(train[F.FEATURES], train["cnt"])
    assert (R.predict_clipped(model, test[F.FEATURES]) >= 0).all()


def test_select_model_parsimony_rule():
    specs = [R.ModelSpec("B", "", 0, lambda: None, is_baseline=True), R.ModelSpec("Simple", "", 1, lambda: None),
             R.ModelSpec("Complex", "", 4, lambda: None)]
    best = pd.DataFrame({"model": ["B", "Simple", "Complex"], "params": ["{}"] * 3, "rmse_mean": [50.0, 103.0, 100.0]})
    chosen, detail = R.select_model(best, specs, tolerance=0.05)
    assert chosen == "Simple"                                  # within 5% of the best, and simpler
    chosen2, _ = R.select_model(best.assign(rmse_mean=[50.0, 120.0, 100.0]), specs, tolerance=0.05)
    assert chosen2 == "Complex"                                # simple model too far behind
    assert detail["best_cv_model"] == "Complex"                # the baseline never counts as a candidate


def test_cross_validation_returns_every_fold_for_every_param_set(hour_clean):
    train, _ = F.chronological_split(hour_clean)
    folds = F.expanding_window_folds(train)
    spec = next(s for s in R.model_specs(quick=True) if s.name == "HistGradientBoosting")
    cv = R.cross_validate_spec(spec, train, folds)
    assert len(cv) == len(spec.grid) * len(folds)
    assert {"rmse", "mae", "r2", "wape", "bias", "n_train", "fold"} <= set(cv.columns)
    assert (cv["rmse"] > 0).all() and cv["n_train"].is_monotonic_increasing
    summary = R.summarize_cv(cv)
    assert len(summary) == len(spec.grid)
