import numpy as np
import pytest

from src.forecasting import models as FM


def _noisy_weekly(n=70, seed=0):
    rng = np.random.default_rng(seed)
    return 1000 + np.tile(np.arange(7) * 10.0, n // 7) + rng.normal(0, 20, n)


def test_seasonal_naive_repeats_the_last_week():
    y = np.tile(np.arange(1, 8, dtype=float), 10)
    r = FM.SeasonalNaive(7).fit_forecast(y, 14)
    assert np.array_equal(r.mean, np.tile(np.arange(1, 8, dtype=float), 2))


def test_seasonal_naive_interval_width_scales_with_sqrt_of_cycles():
    r = FM.SeasonalNaive(7).fit_forecast(_noisy_weekly(), 14, levels=(0.95,))
    width = r.upper[0.95] - r.lower[0.95]
    assert np.isclose(width[7] / width[0], np.sqrt(2)) and np.isclose(width[6] / width[0], 1.0)


def test_naive_interval_width_scales_with_sqrt_of_horizon():
    r = FM.Naive().fit_forecast(_noisy_weekly(), 4, levels=(0.8,))
    width = r.upper[0.8] - r.lower[0.8]
    assert np.isclose(width[3] / width[0], 2.0) and (r.mean == _noisy_weekly()[-1]).all()


def test_seasonal_average_is_mean_of_last_k_same_weekdays():
    y = np.concatenate([100 + 10 * j + np.arange(7) for j in range(6)]).astype(float)      # weeks j = 0..5
    r = FM.SeasonalAverage(7, 4).fit_forecast(y, 7)
    expected = np.array([np.mean([100 + 10 * j + d for j in range(2, 6)]) for d in range(7)])
    assert np.allclose(r.mean, expected) and r.lower is None


def test_annual_naive_matches_independent_formula_and_needs_history():
    y = 100.0 + np.arange(364 + 28 + 10)
    T = len(y)
    g = y[T - 28:].sum() / y[T - 28 - 364:T - 364].sum()
    r = FM.AnnualNaiveGrowth().fit_forecast(y, 10)
    assert np.allclose(r.mean, g * y[T + np.arange(10) - 364]) and np.isclose(r.meta["growth_ratio"], g)
    with pytest.raises(ValueError):
        FM.AnnualNaiveGrowth().fit_forecast(y[:300], 10)


def test_native_forecasters_are_well_formed_and_do_not_mutate_input(daily):
    y = daily.to_numpy(float)[:500]
    before = y.copy()
    for m in FM.default_forecasters(include_statsmodels=False):
        r = m.fit_forecast(y, 30)
        assert r.mean.shape == (30,) and np.isfinite(r.mean).all() and (r.mean > 0).all(), m.name
        if r.lower:
            for lv in r.lower:
                assert (r.lower[lv] <= r.mean + 1e-9).all() and (r.mean <= r.upper[lv] + 1e-9).all() and (r.lower[lv] >= 0).all()
    assert np.array_equal(y, before)


def test_candidate_set_has_unique_names_and_documented_families():
    ms = FM.default_forecasters()
    assert len({m.name for m in ms}) == len(ms) == 11
    assert {m.family for m in ms} == {"baseline", "ets", "sarima"}
    assert all(m.description for m in ms)
