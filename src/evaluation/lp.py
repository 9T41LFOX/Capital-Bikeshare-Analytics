"""The planning decision solved as a linear program (HiGHS via SciPy), compared with the dashboard's grid search.

For planned days i = 1..N with actual demand a_i and base level f_i, choose a buffer b >= 0 (plan_i = (1 + b) f_i):

    minimise   (1/N) * sum_i ( rho * s_i + e_i )
    subject to s_i - e_i + f_i * b = a_i - f_i      (shortfall s_i >= 0 and excess e_i >= 0 split a_i - plan_i)
               b >= 0, s_i >= 0, e_i >= 0
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import sparse
from scipy.optimize import linprog

from src.evaluation import strategies as ST

RHOS = (1, 2, 4, 9)


def solve_buffer_lp(actual, base, rho: float) -> dict[str, float]:
    a, f = np.asarray(actual, float), np.asarray(base, float)
    n = len(a)
    cost = np.concatenate([[0.0], np.full(n, float(rho)), np.ones(n)]) / n
    eq = sparse.hstack([sparse.csr_matrix(f.reshape(-1, 1)), sparse.identity(n), -sparse.identity(n)], format="csr")
    res = linprog(cost, A_eq=eq, b_eq=a - f, bounds=[(0, None)] * (1 + 2 * n), method="highs")
    if not res.success:
        raise RuntimeError(f"LP not solved: {res.message}")
    b, s, e = res.x[0], res.x[1:n + 1], res.x[n + 1:]
    plan = f * (1 + b)
    return {"buffer": float(b), "loss": float(res.fun), "coverage": float(np.mean(plan >= a)), "mean_shortfall": float(s.mean()), "mean_excess": float(e.mean()),
            "constraint_residual": float(np.max(np.abs(s - e + f * b - (a - f)))), "complementarity": float(np.max(s * e)), "n": n, "simplex_iterations": int(res.nit)}


def solve_all(frame: pd.DataFrame, rhos=RHOS) -> pd.DataFrame:
    """Exact LP optimum and the grid-search optimum for every strategy and cost weight."""
    rows = []
    for name, col in ST.STRATEGIES.items():
        for rho in rhos:
            lp = solve_buffer_lp(frame["actual"], frame[col], rho)
            grid = ST.optimal_buffer(frame, col, rho)
            rows.append({"strategy": name, "rho": rho, "ideal_coverage": rho / (1 + rho), "lp_buffer": lp["buffer"], "lp_coverage": lp["coverage"], "lp_mean_shortfall": lp["mean_shortfall"],
                         "lp_mean_excess": lp["mean_excess"], "lp_loss": lp["loss"], "grid_buffer": grid["buffer"], "grid_loss": grid["loss"], "loss_gap_pct": (grid["loss"] / lp["loss"] - 1) * 100})
    return pd.DataFrame(rows)
