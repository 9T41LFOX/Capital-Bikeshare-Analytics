import numpy as np
import pandas as pd

from src.models import diagnostics as D
from src.models import predict as P
from src.sensitivity import scenarios as S


def test_baseline_profile_is_a_complete_typical_day(hour_clean):
    for season in (1, 2, 3, 4):
        p = S.baseline_profile(hour_clean, season)
        assert list(p["hr"]) == list(range(24)) and (p["n_rows"] >= S.MIN_CELL_ROWS).all()
        assert (p["workingday"] == 1).all() and (p["weathersit"] == 1).all() and (p["season"] == season).all() and p["temp"].between(0, 1).all()


def test_apply_scenario_changes_only_requested_inputs_and_clips(hour_clean):
    ranges = D.feature_ranges(hour_clean)
    p = S.baseline_profile(hour_clean, 3)
    X, clipped = S.apply_scenario(p, S.Scenario("t", dtemp_c=5), ranges)
    assert np.allclose(X["temp"] - p["temp"], 5 / 41) and (X["hum"] == p["hum"]).all() and (X["weathersit"] == 1).all() and not clipped
    X2, clipped2 = S.apply_scenario(p, S.Scenario("w", weather=3), ranges)
    assert (X2["weathersit"] == 3).all() and (X2["temp"] == p["temp"]).all()
    X3, clipped3 = S.apply_scenario(p, S.Scenario("huge", dtemp_c=100, dhum_pp=500), ranges)
    assert clipped3 and X3["temp"].max() <= ranges["temp"]["max"] and X3["hum"].max() <= ranges["hum"]["max"]
    assert (p["temp"] == S.baseline_profile(hour_clean, 3)["temp"]).all()        # input untouched


def test_scenario_table_arithmetic_and_baseline_identity(quick_sensitivity_run):
    _, out = quick_sensitivity_run
    s = out["scenarios"]
    assert len(s) == 4 * len(S.SCENARIOS) and set(s["season"]) == {1, 2, 3, 4}
    base = s[s["scenario"] == "Baseline"]
    assert (base["abs_change"] == 0).all() and (base["pct_change"] == 0).all() and (base["scenario_daily"] == base["baseline_daily"]).all()
    assert np.allclose(s["abs_change"], s["scenario_daily"] - s["baseline_daily"])
    assert np.allclose(s["pct_change"], (s["scenario_daily"] / s["baseline_daily"] - 1) * 100)
    for col in ("baseline_temp_c", "scenario_temp_c", "baseline_hum_pct", "scenario_hum_pct", "baseline_weather_code", "scenario_weather_code", "interpretation"):
        assert col in s.columns and s[col].notna().all()


def test_modified_parameters_match_the_scenario_definitions(quick_sensitivity_run):
    _, out = quick_sensitivity_run
    s = out["scenarios"]
    row = s[(s["season"] == 3) & (s["scenario"] == "Temperature +5 C")].iloc[0]
    assert np.isclose(row["scenario_temp_c"] - row["baseline_temp_c"], 5) and row["scenario_weather_code"] == 1
    row = s[(s["season"] == 3) & (s["scenario"] == "Adverse (-5 C, +20 pp, code 3)")].iloc[0]
    assert np.isclose(row["scenario_temp_c"] - row["baseline_temp_c"], -5) and np.isclose(row["scenario_hum_pct"] - row["baseline_hum_pct"], 20) and row["scenario_weather_code"] == 3


def test_robustness_columns_bracket_the_main_model(quick_sensitivity_run):
    _, out = quick_sensitivity_run
    s = out["scenarios"]
    assert {"pct_change_Poisson GLM", "pct_change_HistGradientBoosting"} <= set(s.columns)
    assert (s["pct_min_across_models"] <= s["pct_change"] + 1e-9).all() and (s["pct_change"] <= s["pct_max_across_models"] + 1e-9).all()


def test_adverse_weather_lowers_demand_and_winter_warmth_raises_it(quick_sensitivity_run):
    _, out = quick_sensitivity_run
    s = out["scenarios"]
    assert (s[s["scenario"] == "Weather: light snow/rain (code 3)"]["pct_change"] < 0).all()
    assert s[(s["season"] == 1) & (s["scenario"] == "Temperature +5 C")]["pct_change"].iloc[0] > 0


def test_grids_have_expected_shape_and_a_zero_centre(quick_sensitivity_run):
    _, out = quick_sensitivity_run
    tw, th = out["grid_temp_weather"], out["grid_temp_humidity"]
    assert len(tw) == 4 * 15 and len(th) == 4 * 25
    assert np.allclose(tw[(tw["dtemp_c"] == 0) & (tw["weather_code"] == 1)]["pct_change"], 0)
    assert np.allclose(th[(th["dtemp_c"] == 0) & (th["dhum_pp"] == 0)]["pct_change"], 0)


def test_population_table_and_outputs(quick_sensitivity_run):
    root, out = quick_sensitivity_run
    pop = out["population"]
    assert len(pop) == 7 and pop.iloc[0]["pct_change"] == 0 and (pop["n_hours"] == 2888).all()
    for rel in ["reports/tables/sensitivity_scenarios.csv", "reports/tables/sensitivity_response_curves.csv", "reports/figures/sensitivity_scenarios.png",
                "reports/figures/sensitivity_heatmaps.png", "docs/SENSITIVITY_AND_SCENARIOS.md", "reports/metrics/sensitivity_summary.json"]:
        assert (root / rel).exists(), rel
    doc = (root / "docs/SENSITIVITY_AND_SCENARIOS.md").read_text()
    assert "Model-based, not causal" in doc and "Humidity is the least reliable input" in doc


def test_day_total_equals_sum_of_hourly_predictions(quick_sensitivity_run, hour_clean):
    root, _ = quick_sensitivity_run
    model, ranges = P.load_model(root / "models/regression_final_full.joblib"), D.feature_ranges(hour_clean)
    prof = S.baseline_profile(hour_clean, 2)
    total, peak = S.day_predictions(model, prof, ranges)
    pred = P.predict_demand(model, prof, ranges)
    assert np.isclose(total, pred.sum()) and np.isclose(peak, pred[17])
