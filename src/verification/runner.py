"""Run all verification checks and write the report."""
from __future__ import annotations

from pathlib import Path

from src import config
from src.verification import checks as K
from src.verification import model_checks as M
from src.verification.dashboard_checks import dashboard_checks
from src.verification.framework import Result, Verifier, write_report


def verify_project(root: Path | None = None, include_dashboard: bool = True) -> Verifier:
    root = Path(root) if root else config.PROJECT_ROOT
    v = Verifier()
    from src.dashboard.data import Store
    status = Store(root).status()
    missing = status[~status["available"]]
    if not missing.empty:
        v.results.append(Result("Preconditions", "All saved results exist", "FAIL", "all present", f"{len(missing)} missing",
                                "; ".join(f"{r.result} -> {r._3}" for r in missing.itertuples())))
        return v
    c = K.Ctx(root)
    for fn in (K.data_checks, K.kpi_checks, K.stats_checks, M.regression_checks, M.forecast_checks, M.sensitivity_checks, M.scenario_checks):
        fn(v, c)
    if include_dashboard:
        dashboard_checks(v, c)
    return v


def run_and_report(root: Path | None = None, include_dashboard: bool = True) -> tuple[Verifier, Path]:
    root = Path(root) if root else config.PROJECT_ROOT
    v = verify_project(root, include_dashboard)
    md, _ = write_report(v, root)
    return v, md
