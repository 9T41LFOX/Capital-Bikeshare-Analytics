import json

import numpy as np
import pandas as pd


def test_outputs_written(quick_forecast_run):
    root, _ = quick_forecast_run
    for rel in ["reports/model_results/forecast_validation_forecasts.csv", "reports/model_results/forecast_metrics.csv",
                "reports/model_results/forecast_model_summary.csv", "reports/model_results/forecast_future_selected.csv",
                "reports/model_results/forecast_future_all_models.csv", "reports/model_results/forecast_failures.csv",
                "reports/metrics/forecast_metrics.json", "models/forecast_metadata.json", "docs/MODEL_JUSTIFICATION.md",
                "reports/figures/forecast_future_projection.png", "reports/figures/forecast_model_comparison.png",
                "reports/tables/forecast_diag_weekday_index.csv"]:
        assert (root / rel).exists(), rel


def test_future_projection_is_separate_from_validation_and_labelled(quick_forecast_run, daily):
    root, out = quick_forecast_run
    fut = pd.read_csv(root / "reports/model_results/forecast_future_selected.csv", parse_dates=["date"])
    val = pd.read_csv(root / "reports/model_results/forecast_validation_forecasts.csv", parse_dates=["date", "train_end"])
    assert len(fut) == 30 and fut["date"].min() == daily.index[-1] + pd.Timedelta(days=1)
    assert (fut["date"].diff().dropna() == pd.Timedelta(days=1)).all() and (fut["kind"] == "future projection").all()
    assert val["date"].max() <= daily.index[-1] < fut["date"].min()          # validation never overlaps the projection
    assert fut["label"].str.contains("Not verified real-time demand").all()
    for lv in ("80", "95"):
        assert (fut[f"calibrated_lower{lv}"] <= fut["forecast"]).all() and (fut["forecast"] <= fut[f"calibrated_upper{lv}"]).all()
    assert (fut["calibrated_upper95"] - fut["calibrated_lower95"] >= fut["calibrated_upper80"] - fut["calibrated_lower80"]).all()


def test_metrics_and_selection_are_consistent(quick_forecast_run):
    root, out = quick_forecast_run
    info, metrics, summary = out["info"], out["metrics"], out["summary"]
    assert set(metrics["horizon"]) == {7, 14, 30} and metrics.groupby("model")["horizon"].nunique().eq(3).all()
    assert info["selected_model"] in set(summary["model"])
    row = summary[summary["model"] == info["selected_model"]].iloc[0]
    assert row["completeness"] >= 0.9 and row["avg_mase"] <= summary["avg_mase"].min() * 1.05 + 1e-9
    saved = json.loads((root / "reports/metrics/forecast_metrics.json").read_text())
    assert saved["selected_model"] == info["selected_model"] and saved["n_origins"] == info["n_origins"] == 12


def test_validation_rows_align_with_the_series(quick_forecast_run, daily):
    root, _ = quick_forecast_run
    val = pd.read_csv(root / "reports/model_results/forecast_validation_forecasts.csv", parse_dates=["date", "train_end"])
    aligned = daily.reindex(val["date"]).to_numpy()
    assert np.allclose(aligned, val["actual"].to_numpy())
    assert (val["train_end"] < val["date"]).all() and val["h"].between(1, 30).all()


def test_document_contains_required_sections_and_warning(quick_forecast_run):
    root, _ = quick_forecast_run
    doc = (root / "docs/MODEL_JUSTIFICATION.md").read_text()
    for heading in ["## 2. Time-series diagnostics", "## 4. Validation design", "## 6. Model selection", "## 7. Forecast uncertainty", "## 9. Limitations"]:
        assert heading in doc
    assert "Not verified real-time demand" in doc and "Selection rule (fixed in advance)" in doc
