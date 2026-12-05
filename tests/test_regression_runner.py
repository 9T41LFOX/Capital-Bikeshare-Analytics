import json

import numpy as np
import pandas as pd

from src import config
from src.models import features as F


def test_outputs_written(quick_regression_run):
    root, _ = quick_regression_run
    for rel in ["models/regression_final_full.joblib", "models/regression_final_trainonly.joblib", "models/regression_metadata.json",
                "reports/model_results/regression_holdout_predictions.csv", "reports/model_results/regression_cv_scores.csv",
                "reports/model_results/regression_holdout_metrics.csv", "reports/model_results/regression_feature_importance.csv",
                "reports/model_results/regression_feature_ranges.json", "reports/metrics/regression_metrics.json", "docs/MODEL_JUSTIFICATION.md",
                "reports/figures/regression_actual_vs_predicted.png", "reports/figures/regression_residuals.png"]:
        assert (root / rel).exists(), rel


def test_metadata_features_exclude_forbidden_columns(quick_regression_run):
    root, _ = quick_regression_run
    meta = json.loads((root / "models/regression_metadata.json").read_text())
    assert set(meta["features"]).isdisjoint(config.REGRESSION_FORBIDDEN) and meta["target"] == "cnt"
    assert meta["evaluated_model_trained_on"][1] == "2012-08-31" and meta["deployed_model_trained_on"][1] == "2012-12-31"


def test_holdout_predictions_align_with_actuals(quick_regression_run, hour_clean):
    root, out = quick_regression_run
    preds = pd.read_csv(root / "reports/model_results/regression_holdout_predictions.csv", parse_dates=["datetime", "dteday"])
    _, test = F.chronological_split(hour_clean)
    assert len(preds) == len(test) == 2888
    assert np.array_equal(preds["actual"].to_numpy(), test["cnt"].to_numpy(float))
    assert preds["datetime"].min() >= pd.Timestamp(config.REGRESSION_HOLDOUT_START)
    chosen = out["metrics"]["selected_model"]
    assert (preds[chosen] >= 0).all() and preds[chosen].notna().all()


def test_selected_model_is_a_candidate_and_beats_baseline_on_holdout(quick_regression_run):
    _, out = quick_regression_run
    m, h = out["metrics"], out["holdout"]
    assert not m["selection"]["chosen"].startswith("Baseline")
    allh = h[h["scope"] == "all hold-out days"].set_index("model")
    assert allh.loc[m["selected_model"], "rmse"] < allh.loc["Baseline: mean by hour x working day", "rmse"]


def test_selection_used_only_training_period(quick_regression_run):
    _, out = quick_regression_run
    m = out["metrics"]
    assert m["training_period"][1] < m["test_period"][0]
    assert all(pd.Timestamp(f["label"].split(" to ")[1]) <= pd.Timestamp(m["training_period"][1]) for f in m["cv_folds"])


def test_metrics_report_both_scopes_and_ablation(quick_regression_run):
    _, out = quick_regression_run
    m = out["metrics"]
    assert set(m["holdout_selected"]) == {"all hold-out days", "excluding event window"}
    assert m["holdout_selected"]["excluding event window"]["n"] == m["n_test"] - m["n_test_in_event_window"]
    assert m["ablation_without_yr"]["rmse"] > m["holdout_selected"]["all hold-out days"]["rmse"]     # yr carries the growth
    imp = out["importance"].set_index("feature")
    assert imp.loc["yr", "method"].startswith("ablation") and imp.loc["yr", "rmse_increase"] > 0


def test_generated_document_is_complete(quick_regression_run):
    root, _ = quick_regression_run
    doc = (root / "docs/MODEL_JUSTIFICATION.md").read_text()
    for heading in ["## 1. Problem formulation", "## 3. Validation design", "## 5. Model selection", "## 7. Residual analysis", "## 9. Limitations"]:
        assert heading in doc
    assert "\n\n|" in doc and "Selection rule (fixed before any model was trained)" in doc
