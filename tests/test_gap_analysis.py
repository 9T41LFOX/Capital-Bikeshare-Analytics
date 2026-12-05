import pandas as pd

from src.data_processing import gap_analysis as ga


def test_absent_slot_counts_match_phase0_audit(absent):
    assert len(absent) == 165
    assert absent["dteday"].nunique() == 76
    assert absent["hr"].isin(range(0, 6)).sum() == 110


def test_absent_slots_not_in_observed_data(absent, hour):
    merged = absent.merge(hour[["dteday", "hr"]], on=["dteday", "hr"], how="inner")
    assert merged.empty


def test_observed_plus_absent_equals_full_grid(absent, hour, day):
    assert len(absent) + len(hour) == len(day) * 24


def test_runs_partition_all_absent_slots(absent):
    runs = ga.absent_runs(absent)
    assert runs["n_hours"].sum() == len(absent)
    assert len(runs) == 75
    assert sorted(runs.loc[runs["category"] == "extended (6h+)", "n_hours"]) == [6, 12, 13, 22, 36]


def test_run_crossing_midnight_is_one_run():
    ts = pd.to_datetime(["2020-01-01 22:00", "2020-01-01 23:00", "2020-01-02 00:00", "2020-01-02 05:00"])
    absent = pd.DataFrame({"dteday": ts.normalize(), "hr": ts.hour, "timestamp": ts})
    runs = ga.absent_runs(absent)
    assert list(runs["n_hours"]) == [3, 1]


def test_daily_hourly_reconciliation_has_no_mismatch(day, hour):
    diff, summary = ga.reconcile_daily_hourly(day, hour)
    assert summary["days_with_any_mismatch"] == 0
    assert (diff[["casual", "registered", "cnt"]] == 0).all().all()
    # The daily weather equals the mean of OBSERVED hourly rows -> reconciliation is circular.
    assert summary["daily_weather_equals_mean_of_observed_hours"] is True


def test_zero_filled_grid_properties(hour, day, absent):
    grid = ga.build_zero_filled_grid(hour, day, absent)
    assert len(grid) == 17544
    assert int(grid["is_absent"].sum()) == 165
    assert grid["cnt"].sum() == hour["cnt"].sum()              # filling zeros adds no rentals
    filled = grid[grid["is_absent"]]
    assert (filled["cnt"] == 0).all()
    assert filled["temp"].isna().all()                          # weather is never invented
    assert grid[["dteday", "hr"]].duplicated().sum() == 0


def test_peak_hour_robust_to_treatment(hour, day, absent):
    grid = ga.build_zero_filled_grid(hour, day, absent)
    cmp = ga.hourly_mean_comparison(hour, grid)
    assert cmp.loc[cmp["mean_observed"].idxmax(), "hr"] == 17
    assert cmp.loc[cmp["mean_zero_filled"].idxmax(), "hr"] == 17
    assert (cmp["mean_zero_filled"] <= cmp["mean_observed"]).all()
