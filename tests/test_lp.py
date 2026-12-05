import numpy as np

from src.evaluation import lp
from src.evaluation import strategies as ST


def test_lp_solution_satisfies_its_own_constraints(quick_scenarios_run):
    frame = quick_scenarios_run[1]["frame"]
    for col in ("plan_A1", "plan_A2", "plan_B"):
        r = lp.solve_buffer_lp(frame["actual"], frame[col], 4)
        assert r["n"] == len(frame) and r["buffer"] >= 0
        assert r["constraint_residual"] < 1e-6                       # s - e + f*b = a - f holds for every day
        assert r["complementarity"] < 1e-6                           # a day never has both shortfall and excess


def test_lp_matches_the_grid_search_used_by_the_dashboard(quick_scenarios_run):
    frame = quick_scenarios_run[1]["frame"]
    out = lp.solve_all(frame)
    assert len(out) == 3 * len(lp.RHOS) and set(out["strategy"]) == set(ST.STRATEGIES)
    assert (out["grid_loss"] >= out["lp_loss"] - 1e-6).all()          # the exact optimum can never be worse than a grid point
    assert (out["loss_gap_pct"] < 0.2).all()                          # and the grid is within 0.2% of it
    assert ((out["grid_buffer"] - out["lp_buffer"]).abs() <= 0.011).all()


def test_lp_optimum_follows_the_critical_ratio_rule():
    rng = np.random.default_rng(7)
    base = np.full(2000, 100.0)
    actual = base * rng.uniform(0.5, 2.0, 2000)
    for rho in (1, 2, 4, 9):
        r = lp.solve_buffer_lp(actual, base, rho)
        tau = rho / (1 + rho)
        assert abs(r["coverage"] - tau) < 0.005                      # the best plan covers a share rho/(1+rho) of days
        assert abs(r["buffer"] - (np.quantile(actual / base, tau) - 1)) < 0.01


def test_higher_cost_of_shortfall_means_larger_buffer_and_coverage(quick_scenarios_run):
    frame = quick_scenarios_run[1]["frame"]
    out = lp.solve_all(frame)
    for _, g in out.groupby("strategy"):
        g = g.sort_values("rho")
        assert g["lp_buffer"].is_monotonic_increasing and g["lp_coverage"].is_monotonic_increasing and g["lp_mean_shortfall"].is_monotonic_decreasing
