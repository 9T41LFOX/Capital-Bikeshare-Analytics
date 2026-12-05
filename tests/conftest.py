"""Shared fixtures: built from the RAW files so tests never depend on generated outputs."""
import os

# Tests must never open GUI windows or depend on a working Tk/Qt install: force the headless backend BEFORE matplotlib is imported.
os.environ["MPLBACKEND"] = "Agg"
import pytest

from src.data_processing import cleaning, gap_analysis as ga
from src.data_processing.loaders import load_day, load_hour


@pytest.fixture(scope="session")
def day():
    return load_day()


@pytest.fixture(scope="session")
def hour():
    return load_hour()


@pytest.fixture(scope="session")
def absent(hour, day):
    return ga.find_absent_slots(hour, day)


@pytest.fixture(scope="session")
def day_clean(day, absent):
    return cleaning.build_day_clean(day, absent)


@pytest.fixture(scope="session")
def hour_clean(hour, absent):
    return cleaning.build_hour_clean(hour, absent)


@pytest.fixture(scope="session")
def inference_results(day_clean):
    from src.analysis import inference
    return inference.run_all_tests(day_clean)


@pytest.fixture(scope="session")
def kpi_result(day_clean, hour_clean, absent):
    from src.analysis import kpis
    return kpis.compute_all(day_clean, hour_clean, absent)


@pytest.fixture(scope="session")
def quick_regression_run(hour_clean):
    """One fast (reduced-grid) end-to-end regression run into a temporary directory, shared by several tests."""
    import tempfile
    from pathlib import Path

    from src.models.regression_runner import train_and_evaluate
    root = Path(tempfile.mkdtemp())
    out = train_and_evaluate(hour_clean, out_root=root, quick=True, save_figures=True, write_docs=True)
    return root, out


@pytest.fixture(scope="session")
def daily(day):
    from src.forecasting.data import daily_series
    return daily_series(day)


@pytest.fixture(scope="session")
def quick_forecast_run(daily):
    """Fast end-to-end forecasting run (native models only, 12 origins) into a temporary directory."""
    import tempfile
    from pathlib import Path

    from src.forecasting.models import default_forecasters
    from src.forecasting.runner import run_forecasting
    root = Path(tempfile.mkdtemp())
    out = run_forecasting(daily, forecasters=default_forecasters(include_statsmodels=False), out_root=root, step=28, save_figures=True, write_docs=True)
    return root, out


@pytest.fixture(scope="session")
def quick_sensitivity_run(hour_clean, quick_regression_run):
    """Sensitivity analysis on the models produced by the quick regression run (temporary directory)."""
    from src.sensitivity.runner import run_sensitivity
    root, _ = quick_regression_run
    return root, run_sensitivity(hour_clean, out_root=root, save_figures=True, write_docs=True)


@pytest.fixture(scope="session")
def quick_scenarios_run(daily, quick_forecast_run):
    """Business scenario comparison on the forecasts produced by the quick forecasting run (temporary directory)."""
    from src.evaluation.strategy_runner import run_scenarios_analysis
    root, _ = quick_forecast_run
    return root, run_scenarios_analysis(daily, out_root=root, save_figures=True, write_docs=True)
