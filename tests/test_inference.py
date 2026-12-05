import numpy as np
from scipy import stats

from src.analysis import inference as inf


def _by_id(results):
    return {r.test_id: r for r in results}


def test_all_tests_present_and_complete(inference_results):
    ids = [r.test_id for r in inference_results]
    assert len(ids) == len(set(ids)) == 8
    for r in inference_results:
        assert 0 <= r.p_value <= 1 and r.details["p_value_holm_across_all_tests"] >= r.p_value - 1e-15
        assert r.interpretation.strip() and r.business_relevance.strip() and r.caveats and r.null_hypothesis and r.alternative_hypothesis
        assert r.effect_magnitude in {"negligible", "small", "medium", "large"}
        assert r.assumption_checks


def test_t1_primary_welch_matches_scipy_and_detrended_check_disagrees(inference_results, day_clean):
    r = _by_id(inference_results)["T1_daytype_daily_volume"]
    d = day_clean
    ref = stats.ttest_ind(d.loc[d["workingday"] == 1, "cnt"], d.loc[d["workingday"] == 0, "cnt"], equal_var=False)
    assert r.primary_method == "Welch two-sample t-test" and np.isclose(r.p_value, ref.pvalue)
    assert not r.reject_null                                    # pre-specified primary test
    dc = r.details["detrended_check"]
    assert dc["welch_t_p"] < 0.05 and dc["same_conclusion_as_primary"] is False
    assert "different conclusion" in r.interpretation
    assert r.ci[0] < 0 < r.ci[1]                                 # block-bootstrap CI includes zero


def test_test_choice_rule_selects_expected_methods(inference_results):
    by = _by_id(inference_results)
    assert by["T2_weather_daily_volume"].primary_method == "Kruskal-Wallis H test"      # code 3 has only 21 days
    assert by["T3_season_daily_volume"].primary_method == "Welch's ANOVA"               # Levene rejects equal variances


def test_weather_groups_and_posthoc_structure(inference_results):
    r = _by_id(inference_results)["T2_weather_daily_volume"]
    assert sorted(g["n"] for g in r.details["groups"].values()) == [21, 247, 463]
    assert len(r.details["posthoc"]) == 3
    assert r.details["code3_days"] == 21


def test_correlations_match_numpy_and_block_ci_is_wider(inference_results, day_clean):
    r = _by_id(inference_results)["T4a_temp_demand_pooled"]
    assert np.isclose(r.effect_size, np.corrcoef(day_clean["temp"], day_clean["cnt"])[0, 1])
    fisher, block = r.effect_ci, r.ci
    assert fisher[0] < r.effect_size < fisher[1] and block[0] < r.effect_size < block[1]
    assert (block[1] - block[0]) > (fisher[1] - fisher[0])
    within = [_by_id(inference_results)[k].effect_size for k in ("T4b_temp_demand_2011", "T4c_temp_demand_2012")]
    assert all(w > r.effect_size for w in within)


def test_growth_matches_independent_calculation(inference_results, day_clean):
    r = _by_id(inference_results)["T5_year_growth"]
    m = day_clean.groupby("year")["cnt"].mean()
    assert np.isclose(r.details["percent_growth"], (m[2012] / m[2011] - 1) * 100)
    assert r.reject_null and r.ci[0] > 0


def test_registered_share_higher_on_working_days(inference_results):
    r = _by_id(inference_results)["T6_registered_share_daytype"]
    assert r.details["difference_of_means"] > 0 and r.reject_null and r.effect_magnitude == "large"


def test_results_are_reproducible(day_clean):
    a, b = inf.test_year_growth(day_clean), inf.test_year_growth(day_clean)
    assert a.ci == b.ci and a.p_value == b.p_value


def test_inference_does_not_modify_input(day_clean):
    before = day_clean.copy()
    inf.test_daytype_volume(day_clean)
    assert day_clean.equals(before)
