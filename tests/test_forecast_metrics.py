import numpy as np

from src.evaluation import metrics as M


def test_seasonal_naive_scale_and_mase_known_values():
    y = np.array([1, 3, 2, 4, 3, 5.0])
    assert M.seasonal_naive_scale(y, m=2) == 1.0
    assert M.mase(np.array([2.0, 2.0]), np.array([1.0, 3.0]), 1.0) == 1.0
    assert np.isclose(M.mase(np.array([10.0]), np.array([14.0]), 2.0), 2.0)


def test_smape_known_value_and_symmetry():
    assert np.isclose(M.smape(np.array([100.0]), np.array([50.0])), 200 * 50 / 150)
    assert np.isclose(M.smape(np.array([100.0]), np.array([50.0])), M.smape(np.array([50.0]), np.array([100.0])))
    assert M.smape(np.array([5.0, 7.0]), np.array([5.0, 7.0])) == 0.0


def test_coverage_and_width():
    y = np.array([1.0, 5.0, 9.0, 12.0])
    lo, hi = np.full(4, 2.0), np.full(4, 10.0)
    assert M.coverage(y, lo, hi) == 0.5 and M.mean_width(lo, hi) == 8.0
