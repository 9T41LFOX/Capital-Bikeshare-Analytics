import numpy as np
import pandas as pd

from src.evaluation import strategies as ST
from src.forecasting import models as FM
from src.forecasting import validation as V


def _series(n=500, seed=0):
    rng = np.random.default_rng(seed)
    return pd.Series(1000 + np.arange(n) * 2.0 + rng.normal(0, 50, n), index=pd.date_range("2011-01-01", periods=n, freq="D"))


def test_plan_metrics_known_values():
    m = ST.plan_metrics(np.array([100.0, 200.0, 300.0]), np.array([150.0, 150.0, 350.0]))
    assert np.isclose(m["coverage"], 2 / 3) and np.isclose(m["mean_shortfall"], 50 / 3) and np.isclose(m["mean_excess"], 100 / 3)
    assert np.isclose(m["excess_pct_of_total_demand"], 100 * 100 / 600) and np.isclose(m["shortfall_pct_of_total_demand"], 100 * 50 / 600)
    assert m["n"] == 3 and np.isclose(m["mean_plan"], 650 / 3)


def test_plans_never_see_the_future():
    s = _series()
    fc, _, _ = V.rolling_origin(s, [FM.SeasonalNaive(7)], horizon=30, first_origin=400, step=50)
    f1 = ST.build_backtest_frame(fc, s, "Seasonal naive (same weekday last week)")
    s2 = s.copy()
    s2.iloc[410:] *= 5                       # change everything after the first origin's training window
    f2 = ST.build_backtest_frame(fc, s2, "Seasonal naive (same weekday last week)")
    first = f1["origin_index"] == 400
    assert np.allclose(f1.loc[first, "plan_A1"], f2.loc[first, "plan_A1"]) and np.allclose(f1.loc[first, "plan_A2"], f2.loc[first, "plan_A2"])


def test_a2_uses_the_same_month_of_the_previous_year():
    idx = pd.date_range("2011-01-01", "2012-12-31", freq="D")
    s = pd.Series(np.where(idx.year == 2011, 100.0, 200.0), index=idx)
    fc, _, _ = V.rolling_origin(s, [FM.Naive()], horizon=30, first_origin=400, step=100)
    f = ST.build_backtest_frame(fc, s, "Naive (last value)")
    assert (f["plan_A2"] == 100.0).all()                       # planning 2012 days from the 2011 monthly mean
    assert (f["plan_A1"] > 100.0).all() and (f["plan_A1"] <= 200.0).all()


def test_tradeoff_is_monotone_in_the_buffer():
    s = _series()
    fc, _, _ = V.rolling_origin(s, [FM.SeasonalNaive(7)], horizon=30, first_origin=392, step=14)
    f = ST.build_backtest_frame(fc, s, "Seasonal naive (same weekday last week)")
    c = ST.tradeoff_curve(f)
    for _, g in c.groupby("strategy"):
        assert g["coverage"].is_monotonic_increasing and g["mean_excess"].is_monotonic_increasing and g["mean_shortfall"].is_monotonic_decreasing
    r = ST.required_buffer(c)
    for _, g in r.groupby("strategy"):
        g = g.sort_values("target_coverage").dropna(subset=["buffer_needed"])
        assert g["buffer_needed"].is_monotonic_increasing and (g["coverage_achieved"] >= g["target_coverage"]).all()


def test_calibrated_buffer_matches_the_quantile_and_is_never_negative():
    plan = np.full(100, 1000.0)
    f = pd.DataFrame({"actual": plan * (1 + np.linspace(-0.2, 0.5, 100)), "plan_B": plan})
    assert np.isclose(ST.calibrated_buffer(f, "plan_B", 0.8), np.quantile(np.linspace(-0.2, 0.5, 100), 0.8))
    assert ST.calibrated_buffer(f.assign(actual=plan * 0.5), "plan_B", 0.8) == 0.0


def test_optimal_buffer_grows_with_the_cost_of_unmet_demand():
    rng = np.random.default_rng(1)
    plan = np.full(400, 1000.0)
    f = pd.DataFrame({"actual": plan * np.exp(rng.normal(0, 0.3, 400)), "plan_B": plan})
    b = [ST.optimal_buffer(f, "plan_B", r)["buffer"] for r in (0.2, 1, 3, 10)]
    assert b == sorted(b) and b[0] < b[-1]
    assert abs(ST.optimal_buffer(f, "plan_B", 3)["coverage"] - 0.75) < 0.08      # newsvendor: covers rho/(1+rho) of days


def test_coverage_ci_brackets_the_estimate_and_checks_are_well_formed():
    s = _series()
    fc, _, _ = V.rolling_origin(s, [FM.SeasonalNaive(7)], horizon=30, first_origin=392, step=7)
    f = ST.build_backtest_frame(fc, s, "Seasonal naive (same weekday last week)")
    lo, hi = ST.coverage_ci(f, "plan_B", 0.2, n_boot=300)
    cov = float(np.mean(f["plan_B"] * 1.2 >= f["actual"]))
    assert 0 <= lo <= cov <= hi <= 1
    chk = ST.calibration_check(f)
    assert {"buffer_chosen_on_early_origins", "coverage_on_later_origins", "n_early_origins", "n_late_origins"} <= set(chk)
    parts = ST.by_bucket(f, {k: 0.0 for k in ST.STRATEGIES})
    assert parts.groupby("strategy")["n"].sum().eq(len(f)).all()


def test_scenarios_analysis_outputs(quick_scenarios_run, daily):
    root, out = quick_scenarios_run
    s = out["summary"]
    assert s["n_origins"] == 12 and s["default_buffer"] >= 0 and s["target_coverage"] == 0.8
    for rel in ["reports/model_results/scenario_strategy_comparison.csv", "reports/model_results/scenario_required_buffer.csv",
                "reports/model_results/scenario_cost_ratio_sensitivity.csv", "reports/model_results/scenario_tradeoff_all_models.csv",
                "reports/model_results/scenario_future_planning_levels.csv", "reports/figures/scenario_tradeoff.png", "docs/SENSITIVITY_AND_SCENARIOS.md"]:
        assert (root / rel).exists(), rel
    fut = out["future_levels"]
    assert np.isclose(fut["plan_A2"].iloc[0], daily["2012-01"].mean()) and fut["reliability_flag"].all() and len(fut) == 30
    doc = (root / "docs/SENSITIVITY_AND_SCENARIOS.md").read_text()
    assert "No fleet" not in doc and "rentals per day" in doc and "Reliability warning" in doc and "## 9. Which strategy does the evidence support?" in doc


def test_practised_table_is_consistent_with_the_frame(quick_scenarios_run):
    _, out = quick_scenarios_run
    fr, p = out["frame"], out["practised"].set_index("strategy")
    b = out["summary"]["default_buffer"]
    assert np.isclose(p.loc["B forecast-informed", "coverage"], np.mean(fr["plan_B"] * (1 + b) >= fr["actual"]))
    assert np.isclose(p.loc["A1 historical weekday average", "coverage"], np.mean(fr["plan_A1"] >= fr["actual"]))
    assert (p["coverage_ci_low"] <= p["coverage"] + 1e-9).all() and (p["coverage"] <= p["coverage_ci_high"] + 1e-9).all()
