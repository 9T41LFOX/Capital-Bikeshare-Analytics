import pandas as pd

from src.data_processing import validation as val


def _failed(results):
    return {r.name for r in results if not r.passed}


def test_real_data_passes_all_checks(day, hour):
    assert _failed(val.run_checks(day, "day")) == set()
    assert _failed(val.run_checks(hour, "hour")) == set()


def test_cnt_identity_violation_detected(day):
    bad = day.copy()
    bad.loc[0, "cnt"] += 1
    assert "cnt_equals_casual_plus_registered" in _failed(val.run_checks(bad, "day"))


def test_duplicate_row_detected(day):
    bad = pd.concat([day, day.iloc[[0]]], ignore_index=True)
    assert {"no_duplicate_rows", "unique_key"} <= _failed(val.run_checks(bad, "day"))


def test_missing_value_detected(day):
    bad = day.copy()
    bad.loc[5, "temp"] = None
    assert "no_missing_values" in _failed(val.run_checks(bad, "day"))


def test_season_rule_violation_detected(day):
    bad = day.copy()
    bad.loc[0, "season"] = 3
    assert "season_follows_date_rule" in _failed(val.run_checks(bad, "day"))


def test_invalid_kind_rejected(day):
    try:
        val.run_checks(day, "week")
    except ValueError:
        return
    raise AssertionError("expected ValueError")


def test_quality_flag_counts_match_phase0_audit(day, hour):
    assert val.quality_flag_counts(hour)["hum_equals_zero"] == 22
    assert val.quality_flag_counts(hour)["windspeed_equals_zero"] == 2180
    assert val.quality_flag_counts(day)["hum_equals_zero"] == 1
