"""API-contract tests for the statsmodels-based models. They run only where statsmodels is installed."""
import numpy as np
import pytest

pytest.importorskip("statsmodels")

from src.forecasting import diagnostics as D                                    # noqa: E402
from src.forecasting import models as FM                                        # noqa: E402
from src.forecasting.runner import preflight                                    # noqa: E402


def _sm_models():
    return [m for m in FM.default_forecasters() if m.family in {"ets", "sarima"}]


def test_every_statsmodels_forecaster_returns_valid_nested_forecasts(daily):
    y = daily.to_numpy(float)[:400]
    for m in _sm_models():
        r = m.fit_forecast(y, 14)
        assert r.mean.shape == (14,) and np.isfinite(r.mean).all() and (r.mean > 0).all(), m.name
        assert r.lower is not None and set(r.lower) == {0.8, 0.95}, m.name
        for lv in (0.8, 0.95):
            assert (r.lower[lv] <= r.mean + 1e-6).all() and (r.mean <= r.upper[lv] + 1e-6).all(), (m.name, lv)
        assert (r.lower[0.95] <= r.lower[0.8] + 1e-6).all() and (r.upper[0.8] <= r.upper[0.95] + 1e-6).all(), m.name
        assert 500 < r.mean.mean() < 10000, m.name          # same order of magnitude as daily demand (checks scaling/back-transform)


def test_forecasts_are_in_the_right_ballpark_versus_seasonal_average(daily):
    y = daily.to_numpy(float)[:500]
    ref = FM.SeasonalAverage(7, 4).fit_forecast(y, 7).mean.mean()
    for m in _sm_models():
        assert 0.5 * ref < m.fit_forecast(y, 7).mean.mean() < 1.8 * ref, m.name


def test_preflight_reports_all_models_ok(daily):
    t = preflight(daily, FM.default_forecasters())
    assert (t["status"] == "OK").all(), t[t["status"] != "OK"][["model", "error"]].to_string()


def test_stationarity_tests_return_finite_p_values(daily):
    t = D.stationarity_tests(daily)
    assert len(t) == 6 and t["p_value"].between(0, 1).all()
