import json
import shutil
from pathlib import Path

import pandas as pd
import pytest

from src import config
from src.dashboard.data import Store
from src.verification import checks as K
from src.verification import dashboard_checks as DC
from src.verification import model_checks as M
from src.verification.framework import SkipCheck, Verifier, close, render_markdown
from src.verification.runner import verify_project

ROOT = config.PROJECT_ROOT


def _have_results() -> bool:
    return bool(Store(ROOT).status()["available"].all())


def _need_results():
    if not _have_results():
        pytest.skip("saved results missing; run the pipeline commands first (see README.md)")


def _clone(tmp_path: Path) -> Path:
    """Copy the data, saved results and models into a temporary root so a result can be tampered with safely."""
    ignore = shutil.ignore_patterns("figures", "*.png", "__pycache__", ".pytest_tmp")
    for d in ("data", "reports", "models"):
        shutil.copytree(ROOT / d, tmp_path / d, ignore=ignore)
    return tmp_path


def _failed(fn, root: Path) -> set[str]:
    v = Verifier()
    fn(v, K.Ctx(root))
    return {r.name for r in v.results if r.status == "FAIL"}


# ---- the framework itself -------------------------------------------------------------------------
def test_framework_statuses_and_tolerances():
    v = Verifier()
    v.run("c", "passes", lambda: (True, 1, 1, ""))
    v.run("c", "fails", lambda: (False, 1, 2, "x"))
    v.run("c", "skips", lambda: (_ for _ in ()).throw(SkipCheck("not here")))
    v.run("c", "crashes", lambda: 1 / 0)
    v.run("c", "missing", lambda: (_ for _ in ()).throw(FileNotFoundError("nope.csv")))
    got = {r.name: r.status for r in v.results}
    assert got == {"passes": "PASS", "fails": "FAIL", "skips": "SKIP", "crashes": "FAIL", "missing": "FAIL"}
    assert (v.passed, v.failed, v.skipped) == (1, 3, 1)
    assert "ZeroDivisionError" in next(r.detail for r in v.results if r.name == "crashes")
    v.compare("c", "close enough", lambda: 1.0, lambda: 1.0 + 1e-8, 1e-6)
    v.compare("c", "too far", lambda: 1.0, lambda: 1.1, 1e-6)
    assert v.results[-2].status == "PASS" and v.results[-1].status == "FAIL"


def test_close_handles_tiny_p_values_relatively():
    assert close(1e-60, 1.0000001e-60, tol=0.0, rel=1e-6)
    assert not close(1e-60, 2e-60, tol=0.0, rel=1e-6)
    assert not close(float("nan"), 1.0)
    assert "Verification Report" in render_markdown(Verifier(), ROOT)


# ---- verification of the real saved results ------------------------------------------------------
def test_all_saved_results_verify_independently():
    _need_results()
    v = verify_project(ROOT, include_dashboard=False)
    failed = [(r.category, r.name, r.expected, r.actual, r.detail) for r in v.results if r.status == "FAIL"]
    assert not failed, failed
    assert len(v.results) >= 140 and set(v.by_category()) >= {"Raw data", "KPIs", "Statistics", "Regression", "Forecasting", "Sensitivity", "Business scenarios"}


def test_checks_are_independent_of_project_analysis_code():
    banned = ("src.analysis", "src.models", "src.forecasting", "src.sensitivity", "src.evaluation", "src.dashboard.logic")
    for name in ("checks.py", "model_checks.py"):
        text = (ROOT / "src" / "verification" / name).read_text(encoding="utf-8")
        assert not [b for b in banned if b in text], (name, [b for b in banned if b in text])


# ---- tamper tests: a corrupted result must be caught ---------------------------------------------
def test_tampered_kpi_is_detected(tmp_path):
    _need_results()
    root = _clone(tmp_path)
    p = root / "reports/metrics/kpis.json"
    k = json.loads(p.read_text())
    k["primary"][0]["value"] += 1
    p.write_text(json.dumps(k))
    failed = _failed(K.kpi_checks, root)
    assert any("KPI 1" in n for n in failed) and not any("KPI 2" in n for n in failed)


def test_tampered_raw_data_is_detected(tmp_path):
    _need_results()
    root = _clone(tmp_path)
    p = root / "data/raw/day.csv"
    before = p.read_bytes()
    after = before.replace(b",654,985", b",654,986", 1)          # row 1: registered 654, cnt 985 -> cnt 986 (breaks cnt = casual + registered)
    assert after != before, "the tamper did not change the file, so this test would prove nothing"
    p.write_bytes(after)                                            # bytes, not text: identical behaviour on Windows and Linux
    failed = _failed(K.data_checks, root)
    assert any("SHA-256" in n for n in failed)
    assert any("cnt = casual + registered in every daily row" in n for n in failed)


def test_tampered_statistic_is_detected(tmp_path):
    _need_results()
    root = _clone(tmp_path)
    p = root / "reports/metrics/inferential_results.json"
    r = json.loads(p.read_text())
    r[0]["p_value"] = r[0]["p_value"] * 0.5
    p.write_text(json.dumps(r))
    assert any("T1 Welch" in n for n in _failed(K.stats_checks, root))


def test_tampered_regression_prediction_is_detected(tmp_path):
    _need_results()
    root = _clone(tmp_path)
    p = root / "reports/model_results/regression_holdout_predictions.csv"
    d = pd.read_csv(p)
    sel = json.loads((root / "reports/metrics/regression_metrics.json").read_text())["selected_model"]
    d.loc[5, sel] += 80.0
    d.to_csv(p, index=False)
    failed = _failed(M.regression_checks, root)
    assert any("reproduces" in n for n in failed) and any("MAE" in n for n in failed)


def test_tampered_forecast_actual_is_detected(tmp_path):
    _need_results()
    root = _clone(tmp_path)
    p = root / "reports/model_results/forecast_validation_forecasts.csv"
    d = pd.read_csv(p)
    d.loc[10, "actual"] += 500
    d.to_csv(p, index=False)
    assert any("observed demand" in n for n in _failed(M.forecast_checks, root))


def test_tampered_sensitivity_result_is_detected(tmp_path):
    _need_results()
    root = _clone(tmp_path)
    p = root / "reports/tables/sensitivity_scenarios.csv"
    d = pd.read_csv(p)
    d.loc[(d["season"] == 3) & (d["scenario"] == "Temperature +5 C"), "pct_change"] = 50.0
    d.to_csv(p, index=False)
    assert any("Season 3, Temperature +5 C" in n for n in _failed(M.sensitivity_checks, root))


def test_tampered_scenario_comparison_is_detected(tmp_path):
    _need_results()
    root = _clone(tmp_path)
    p = root / "reports/model_results/scenario_strategy_comparison.csv"
    d = pd.read_csv(p)
    d.loc[2, "coverage"] = 0.99
    d.to_csv(p, index=False)
    assert any("coverage recomputed" in n for n in _failed(M.scenario_checks, root))


def test_missing_results_are_reported_not_hidden(tmp_path):
    v = verify_project(tmp_path, include_dashboard=False)
    assert v.failed == 1 and "python main.py" in v.results[0].detail


# ---- dashboard expected values and the commands ---------------------------------------------------
def test_expected_dashboard_values_are_computed_from_raw_data():
    e = DC.expected_overview(K.Ctx(ROOT))
    assert e == {"Average daily rentals": "4,504", "Registered rental share": "81.2%", "Peak-hour average demand": "461 per hour"}


def test_expected_forecast_and_prediction_strings():
    _need_results()
    c = K.Ctx(ROOT)
    for h in (7, 14, 30):
        e = DC.expected_forecast(c, h)
        assert f"Expected total ({h} days)" in e and e["Peak forecast date"].startswith("2013-01")
    assert DC.expected_prediction(c, 17, 3, 26.0, 55.0, 1, True).replace(",", "").isdigit()


def test_run_all_command_order_and_dry_run():
    import contextlib
    import io

    import main
    order = main.PIPELINE
    for a, b in [("process-data", "eda"), ("process-data", "kpis"), ("stats", "train-regression"), ("train-regression", "sensitivity"), ("forecast", "scenarios"), ("scenarios", "solve-lp"), ("solve-lp", "verify"), ("verify", "dashboard-check")]:
        assert order.index(a) < order.index(b)
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        assert main._run_steps(order, False, True) == 0
    assert "python main.py train-regression" in buf.getvalue()
    assert main.VERIFY_ALL[-1] == "pytest"
