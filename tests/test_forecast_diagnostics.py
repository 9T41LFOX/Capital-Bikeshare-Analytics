import numpy as np
import pandas as pd

from src.forecasting import diagnostics as D


def _synthetic(n=364, seed=0):
    rng = np.random.default_rng(seed)
    t = np.arange(n)
    seasonal = np.tile(np.array([0.0, 0.1, 0.2, 0.3, 0.1, -0.3, -0.4]), n // 7)
    return pd.Series(np.exp(6 + 0.004 * t + seasonal + rng.normal(0, 0.01, n)), index=pd.date_range("2020-01-06", periods=n, freq="D"))


def test_decomposition_is_an_identity_and_detects_known_structure():
    dec = D.classical_decomposition(_synthetic())
    d = dec.dropna()
    assert np.allclose(d["observed"], d["trend"] + d["seasonal"] + d["remainder"])
    s = D.strengths(dec)
    assert s["weekly_seasonal_strength"] > 0.9 and s["trend_strength"] > 0.9


def test_real_data_has_strong_trend_and_very_weak_weekly_pattern(daily):
    s = D.strengths(D.classical_decomposition(daily))
    assert s["trend_strength"] > 0.5 and s["weekly_seasonal_strength"] < 0.1
    wi = D.weekday_index(daily)
    assert len(wi) == 7 and wi["index_mean"].between(0.9, 1.1).all() and wi["n"].sum() > 700


def test_acf_table_and_over_differencing_signal(daily):
    t = D.acf_table(daily, 35)
    assert len(t) == 35 and {"log_level", "log_diff1", "log_diff1_diff7"} <= set(t.columns)
    assert t.loc[t["lag"] == 1, "log_level"].iloc[0] > 0.5
    assert t.loc[t["lag"] == 7, "log_diff1_diff7"].iloc[0] < -0.3        # weekly differencing over-differences this series


def test_annual_evidence_reports_limits(daily):
    a = D.annual_pattern_evidence(daily)
    assert a["n_full_annual_cycles"] == 2 and -1 <= a["shape_correlation_2011_vs_2012"] <= 1
    assert a["growth_pct_max"] > a["growth_pct_min"] > 0 and "cannot" in a["caveat"]


def test_stationarity_table_has_documented_columns(daily):
    t = D.stationarity_tests(daily)
    assert {"series", "test", "statistic", "p_value", "note"} <= set(t.columns) and len(t) >= 1
