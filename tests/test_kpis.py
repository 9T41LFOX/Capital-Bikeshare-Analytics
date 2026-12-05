import numpy as np


def _primary(kpi_result):
    return {k["kpi_id"]: k for k in kpi_result["primary"]}


def _supporting(kpi_result):
    return {m["metric_id"]: m["value"] for m in kpi_result["supporting"]}


def test_kpi1_average_daily_rentals(kpi_result, day):
    k = _primary(kpi_result)["kpi_1_avg_daily_rentals"]
    assert np.isclose(k["value"], day["cnt"].sum() / 731)       # independent recomputation
    assert round(k["value"], 2) == 4504.35                       # Phase 0 audit value
    assert k["n"] == 731


def test_kpi2_registered_share(kpi_result, day):
    k = _primary(kpi_result)["kpi_2_registered_share"]
    assert np.isclose(k["value"], day["registered"].sum() / day["cnt"].sum() * 100)
    assert round(k["value"], 2) == 81.17
    assert "not of unique customers" in k["interpretation"]


def test_kpi3_peak_hour(kpi_result, hour):
    k = _primary(kpi_result)["kpi_3_peak_hour_demand"]
    manual = hour[hour["hr"] == 17]["cnt"]
    assert k["extra"]["peak_hour"] == 17
    assert np.isclose(k["value"], manual.sum() / len(manual))
    assert round(k["value"], 2) == 461.45
    assert k["extra"]["n_observed_at_peak"] == 730 == len(manual)
    assert k["extra"]["zero_filled_peak_hour"] == 17
    assert round(k["extra"]["zero_filled_peak_mean"], 2) == 460.82
    assert k["extra"]["peak_hour_working_day"] == 17 and k["extra"]["peak_hour_weekend"] == 13


def test_supporting_metrics_match_phase0_audit(kpi_result):
    s = _supporting(kpi_result)
    assert s["total_rentals"] == 3_292_679 and s["total_casual"] == 620_017 and s["total_registered"] == 2_672_662
    assert s["total_casual"] + s["total_registered"] == s["total_rentals"]
    assert round(s["avg_weekend_daily"], 2) == 4389.69
    assert round(s["avg_working_daily"], 2) == 4584.82
    assert round(s["avg_hourly_observed"], 2) == 189.46
    assert s["peak_daily"] == 8714 and s["lowest_daily"] == 22


def test_each_primary_kpi_is_fully_documented(kpi_result):
    for k in kpi_result["primary"]:
        for field in ("name", "business_definition", "formula", "formula_latex", "interpretation", "dashboard_representation", "unit"):
            assert isinstance(k[field], str) and k[field].strip(), (k["kpi_id"], field)
        assert k["source_columns"]


def test_hourly_table_conserves_totals(kpi_result, hour):
    t = kpi_result["hourly_demand_table"]
    assert len(t) == 24 and t["n_observed"].sum() == len(hour) and t["total_cnt"].sum() == hour["cnt"].sum()


def test_kpis_do_not_modify_inputs(day_clean, hour_clean, absent):
    from src.analysis import kpis
    d0, h0 = day_clean.copy(), hour_clean.copy()
    kpis.compute_all(day_clean, hour_clean, absent)
    assert day_clean.equals(d0) and hour_clean.equals(h0)
