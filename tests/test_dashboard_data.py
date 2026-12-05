import json

import pandas as pd

from src.dashboard import data as D


def test_command_mapping_names_the_right_command():
    from pathlib import Path
    cases = {"day_clean.csv": "process-data", "eda_hourly_profile.csv": "eda", "descriptive_day.csv": "stats", "inferential_results.csv": "stats", "kpis.json": "kpis",
             "regression_holdout_metrics.csv": "train-regression", "regression_final_full.joblib": "train-regression", "forecast_future_selected.csv": "forecast",
             "sensitivity_scenarios.csv": "sensitivity", "scenario_summary.json": "scenarios", "gap_by_hour.csv": "process-data"}
    for name, cmd in cases.items():
        assert D.command_for(Path(name)) == cmd, name


def test_missing_artifact_message_says_how_to_create_it(tmp_path):
    store = D.Store(tmp_path)
    for call in (store.day, store.hour, lambda: store.metric("kpis"), lambda: store.result("forecast_metrics"), store.regression_model_path):
        try:
            call()
        except D.MissingArtifact as exc:
            assert "python main.py" in str(exc) and exc.command in str(exc)
            continue
        raise AssertionError("expected MissingArtifact")


def test_status_table_and_stamp(tmp_path, quick_regression_run):
    empty = D.Store(tmp_path)
    s = empty.status()
    assert len(s) == 12 and not s["available"].any() and s["created by"].str.startswith("python main.py").all() and empty.stamp() == 0.0
    root, _ = quick_regression_run
    populated = D.Store(root)
    assert populated.status().set_index("result").loc["Regression model", "available"] and populated.stamp() > 0


def test_store_reads_saved_results_from_a_root(quick_regression_run, quick_forecast_run):
    rroot, _ = quick_regression_run
    froot, _ = quick_forecast_run
    r, f = D.Store(rroot), D.Store(froot)
    preds = r.regression_predictions()
    assert pd.api.types.is_datetime64_any_dtype(preds["datetime"]) and len(preds) == 2888
    assert "temp" in r.regression_ranges() and hasattr(r.regression_model(), "predict")
    val, fut = f.forecast_validation(), f.forecast_future_selected()
    assert pd.api.types.is_datetime64_any_dtype(val["date"]) and len(fut) == 30 and fut["date"].is_monotonic_increasing
    assert json.loads((froot / "reports/metrics/forecast_metrics.json").read_text())["selected_model"] == f.metric("forecast_metrics")["selected_model"]
