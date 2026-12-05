"""Run on machines that have Streamlit (and Plotly): the real libraries check the pages and every chart property."""
import pytest

pytest.importorskip("streamlit")

from streamlit.testing.v1 import AppTest  # noqa: E402

from src import config  # noqa: E402
from src.dashboard import charts as CH  # noqa: E402
from src.dashboard import checks  # noqa: E402
from src.dashboard.data import Store  # noqa: E402


@pytest.fixture(scope="module")
def real_store():
    store = Store()
    if not store.status()["available"].all():
        pytest.skip("saved results missing; run the pipeline commands first (see README.md)")
    return store


def _run(module: str) -> AppTest:
    script = f"import sys\nsys.path.insert(0, {str(config.PROJECT_ROOT)!r})\nfrom app.views import {module}\n{module}.render()\n"
    at = AppTest.from_string(script, default_timeout=180)
    at.run()
    return at


def _errors(at: AppTest) -> list[str]:
    return [str(e.value)[:300] for e in at.exception]


def test_every_page_renders_without_exceptions(real_store):
    failed = {}
    for module in checks.PAGE_MODULES:
        errs = _errors(_run(module))
        if errs:
            failed[module] = errs
    assert not failed, failed


def test_every_chart_passes_plotly_validation(real_store):
    pytest.importorskip("plotly")
    for name, spec in checks.build_all_specs(real_store).items():
        try:
            CH.to_figure(spec)
        except Exception as exc:  # noqa: BLE001
            raise AssertionError(f"{name}: {exc}") from exc


def test_forecast_horizon_control_updates_the_summary(real_store):
    at = _run("forecasting")
    assert not _errors(at)
    at.radio(key="fc_horizon").set_value(7).run()
    assert not _errors(at) and any("7 days" in m.label for m in at.metric)
    at.radio(key="fc_horizon").set_value(14).run()
    assert not _errors(at) and any("14 days" in m.label for m in at.metric)


def test_regression_predictor_responds_to_its_inputs(real_store):
    at = _run("regression")
    first = [m.value for m in at.metric if m.label == "Predicted rentals in that hour"]
    at.slider(key="rg_hour").set_value(4).run()
    assert not _errors(at)
    second = [m.value for m in at.metric if m.label == "Predicted rentals in that hour"]
    assert first and second and first != second


def test_sensitivity_what_if_responds_to_its_inputs(real_store):
    at = _run("sensitivity")
    first = [m.value for m in at.metric if m.label == "Percentage change"]
    at.slider(key="sn_temp").set_value(-10).run()
    assert not _errors(at)
    second = [m.value for m in at.metric if m.label == "Percentage change"]
    assert first and second and first != second


def test_scenarios_controls_run(real_store):
    at = _run("scenarios")
    assert not _errors(at)
    at.slider(key="sc_target").set_value(0.9).run()
    assert not _errors(at)


def test_dashboard_verification_checks_pass(real_store):
    """The verification module compares what the dashboard DISPLAYS with independent recalculations."""
    from src.verification.dashboard_checks import dashboard_checks
    from src.verification.checks import Ctx
    from src.verification.framework import Verifier
    v = Verifier()
    dashboard_checks(v, Ctx(config.PROJECT_ROOT))
    failed = [(r.name, r.expected, r.actual, r.detail) for r in v.results if r.status == "FAIL"]
    assert not failed, failed


def test_theme_buttons_switch_between_light_and_dark(real_store):
    """The sun button selects light mode and the moon button selects dark mode, for the app theme and the charts."""
    import streamlit as st
    from app import ui
    script = (f"import sys\nsys.path.insert(0, {str(config.PROJECT_ROOT)!r})\nfrom app import ui\nfrom app.views import overview\n"
              "ui.theme_switcher()\noverview.render()\n")
    at = AppTest.from_string(script, default_timeout=180)
    at.run()
    try:
        assert not _errors(at) and {"theme_light", "theme_dark"} <= {b.key for b in at.button}
        assert at.session_state["theme_mode"] == "dark"
        at.button(key="theme_light").click().run()
        assert not _errors(at) and at.session_state["theme_mode"] == "light"
        assert st._config.get_option("theme.base") == "light" and st._config.get_option("theme.backgroundColor") == "#ffffff"
        at.button(key="theme_dark").click().run()
        assert not _errors(at) and at.session_state["theme_mode"] == "dark"
        assert st._config.get_option("theme.base") == "dark" and st._config.get_option("theme.backgroundColor") == "#0e1117"
    finally:                                   # never leave the shared test process in light mode
        for key, value in ui.THEMES["dark"].items():
            st._config.set_option(f"theme.{key}", value)
        CH.set_theme("dark")
