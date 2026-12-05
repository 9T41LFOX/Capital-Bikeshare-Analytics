import numpy as np

from src.analysis import eda


def test_hourly_profile_covers_all_observed_records(hour_clean):
    prof = eda.hourly_profile(hour_clean)
    assert len(prof) == 24
    assert prof["n_observed"].sum() == len(hour_clean)
    top = prof.loc[prof["mean_cnt"].idxmax()]
    assert int(top["hr"]) == 17 and int(top["n_observed"]) == 730


def test_correlation_matrices_valid(day_clean):
    for corr in eda.correlation_tables(day_clean).values():
        assert np.allclose(corr.to_numpy(), corr.to_numpy().T)
        assert np.allclose(np.diag(corr.to_numpy()), 1.0)
        assert corr.abs().to_numpy().max() <= 1.0 + 1e-12


def test_pooled_temperature_correlation_lower_than_within_year(day_clean):
    c = eda.temp_demand_correlation_by_year(day_clean).set_index("scope")["pearson_r"]
    assert c["pooled 2011-2012"] < c["2011"] and c["pooled 2011-2012"] < c["2012"]


def test_outlier_detection_annotates_but_never_removes(day_clean):
    before = len(day_clean)
    out = eda.daily_outliers(day_clean)
    summary = eda.daily_outlier_summary(day_clean, out)
    assert len(day_clean) == before
    assert summary["rows_removed"] == 0
    assert len(out) == summary["robust_flagged_days"] > 0
    assert out["likely_explanation"].notna().all()
    assert (out.loc[out["dteday"] == "2012-10-29", "cnt"] == 22).all()  # lowest day is flagged, not hidden


def test_seasonal_ordering_matches_expectation(day_clean):
    sp = eda.seasonal_profile(day_clean).set_index("season_label")["mean_daily_cnt"]
    assert sp.idxmax() == "Summer" and sp.idxmin() == "Winter"


def test_key_findings_are_generated_from_data(day_clean, hour_clean):
    out = eda.daily_outliers(day_clean)
    findings = eda.key_findings(day_clean, hour_clean, eda.daily_outlier_summary(day_clean, out))
    assert len(findings) == 7 and all(isinstance(f, str) and f for f in findings)
    assert "17:00" in findings[0]
