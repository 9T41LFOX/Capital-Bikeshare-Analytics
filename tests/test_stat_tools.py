import numpy as np
from scipy import stats

from src.analysis import stat_tools as st

A = np.array([1, 2, 3, 4, 5.0])
B = np.array([3, 4, 5, 6, 7.0])


def test_cohens_d_known_value():
    assert np.isclose(st.cohens_d(A, B), -2 / np.sqrt(2.5))


def test_welch_matches_scipy():
    w, ref = st.welch_t(A, B), stats.ttest_ind(A, B, equal_var=False)
    assert np.isclose(w["statistic"], ref.statistic) and np.isclose(w["p_value"], ref.pvalue)
    ci = ref.confidence_interval(0.95)
    assert np.isclose(w["ci_low"], ci.low) and np.isclose(w["ci_high"], ci.high)


def test_welch_anova_with_two_groups_equals_squared_welch_t():
    wa, w = st.welch_anova([A, B]), st.welch_t(A, B)
    assert np.isclose(wa["statistic"], w["statistic"] ** 2) and np.isclose(wa["df2"], w["df"]) and np.isclose(wa["p_value"], w["p_value"])


def test_holm_known_values_and_properties():
    assert np.allclose(st.holm_adjust([0.01, 0.04, 0.03]), [0.03, 0.06, 0.06])
    p = np.random.default_rng(3).uniform(size=20)
    adj = st.holm_adjust(p)
    assert (adj >= p).all() and (adj <= 1).all()


def test_fisher_ci_matches_scipy():
    rng = np.random.default_rng(0)
    x = rng.normal(size=80)
    y = 0.6 * x + rng.normal(size=80)
    pr = stats.pearsonr(x, y)
    ci = pr.confidence_interval(0.95)
    lo, hi = st.fisher_ci(pr.statistic, 80)
    assert np.isclose(lo, ci.low) and np.isclose(hi, ci.high)


def test_rank_biserial_extremes():
    assert st.rank_biserial(B + 10, A) == 1.0 and st.rank_biserial(A, B + 10) == -1.0


def test_eta_and_epsilon_squared_bounds():
    assert np.isclose(st.eta_squared([A, A.copy()]), 0.0)
    assert 0.9 < st.eta_squared([A, A + 100]) <= 1.0
    assert 0 <= st.epsilon_squared(10.0, 100) <= 1


def test_magnitude_labels():
    assert [st.magnitude("d", v) for v in (0.1, 0.3, 0.6, 1.2)] == ["negligible", "small", "medium", "large"]


def test_block_bootstrap_indices_structure():
    rng = np.random.default_rng(1)
    idx = st.mbb_indices(100, 28, rng)
    assert len(idx) == 100 and idx.min() >= 0 and idx.max() <= 99
    assert (np.diff(idx[:28]) == 1).all()                       # first block is contiguous
    assert (st.mbb_indices(10, 10, np.random.default_rng(2)) == np.arange(10)).all()   # block = n -> original order


def test_block_bootstrap_is_deterministic_for_a_seed():
    x = np.random.default_rng(5).normal(size=200)
    f = lambda idx: x[idx].mean()
    assert np.array_equal(st.block_bootstrap(200, f, n_boot=50, seed=7), st.block_bootstrap(200, f, n_boot=50, seed=7))


def test_block_bootstrap_ci_covers_true_mean_of_iid_data():
    x = np.random.default_rng(11).normal(loc=5, size=400)
    lo, hi = st.percentile_ci(st.block_bootstrap(400, lambda i: x[i].mean(), n_boot=500))
    assert lo < x.mean() < hi and hi - lo < 0.5


def test_acf_and_centred_ratio():
    alt = np.tile([1.0, -1.0], 50)
    assert st.acf(alt, 1) < -0.9 and st.acf(alt, 2) > 0.9
    import pandas as pd
    ratio = st.centred_ratio(pd.Series(np.full(60, 7.0)))
    assert ratio.isna().sum() == 20 and np.allclose(ratio.dropna(), 1.0)
