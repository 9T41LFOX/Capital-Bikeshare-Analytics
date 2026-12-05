import numpy as np
import pandas as pd

from src.forecasting import models as FM
from src.forecasting.runner import holiday_stress_test, projection_reliability


def test_stress_test_uses_only_data_before_2012_and_matches_actuals(daily):
    t = holiday_stress_test(daily, FM.default_forecasters(include_statsmodels=False))
    assert len(t) == 4 and (pd.to_datetime(t["train_end"]) == pd.Timestamp("2011-12-31")).all()
    assert np.allclose(t["actual_mean"], daily["2012-01-01":"2012-01-30"].mean())
    ok = t[t["note"] == ""]
    assert np.allclose(ok["bias_pct"], 100 * (ok["mean_forecast"] / ok["actual_mean"] - 1))
    annual = t[t["model"].str.startswith("Annual")].iloc[0]
    assert "history" in annual["note"] and np.isnan(annual["mean_forecast"])


def test_stress_test_documents_that_level_models_underforecast_after_the_holiday_slump(daily):
    t = holiday_stress_test(daily, FM.default_forecasters(include_statsmodels=False))
    ok = t[t["note"] == ""]
    assert (ok["bias"] < 0).all()                      # every available baseline under-forecast January 2012


def test_stress_test_skips_when_origin_is_outside_the_series(daily):
    assert holiday_stress_test(daily, [FM.Naive()], origin_date="2030-01-01").empty


def test_reliability_flags_the_real_series_but_not_a_stable_one(daily):
    rel = projection_reliability(daily)
    assert rel["flag"] and rel["ratio"] < 0.7 and "probably too low" in rel["note"]
    stable = pd.Series(np.full(100, 4000.0), index=pd.date_range("2020-01-01", periods=100, freq="D"))
    assert not projection_reliability(stable)["flag"] and projection_reliability(stable)["note"] == ""


def test_runner_exposes_reliability_and_stress_outputs(quick_forecast_run):
    root, out = quick_forecast_run
    fut = pd.read_csv(root / "reports/model_results/forecast_future_selected.csv")
    assert fut["reliability_flag"].all() and fut["reliability_note"].str.contains("probably too low").all()
    assert (root / "reports/model_results/forecast_stress_test_post_holiday.csv").exists()
    doc = (root / "docs/MODEL_JUSTIFICATION.md").read_text()
    assert "Reliability warning" in doc and "Post-holiday stress test" in doc and "## 8. Projection summary and reliability" in doc
