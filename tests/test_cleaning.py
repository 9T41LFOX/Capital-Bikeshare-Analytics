import json

import numpy as np

from src import config
from src.data_processing import cleaning
from src.data_processing.integrity import verify_manifest


def test_no_rows_dropped(day, hour, day_clean, hour_clean):
    assert len(day_clean) == len(day) == 731
    assert len(hour_clean) == len(hour) == 17379


def test_original_columns_unchanged(day, day_clean, hour, hour_clean):
    for col in day.columns:
        assert day[col].equals(day_clean[col])
    for col in hour.columns:
        assert hour[col].equals(hour_clean[col])


def test_physical_unit_conversions(day_clean):
    div = config.NORMALISATION_DIVISORS
    assert np.allclose(day_clean["temp_c"], day_clean["temp"] * div["temp"])
    assert np.allclose(day_clean["atemp_c"], day_clean["atemp"] * div["atemp"])
    assert np.allclose(day_clean["hum_pct"], day_clean["hum"] * div["hum"])
    assert np.allclose(day_clean["windspeed_x67"], day_clean["windspeed"] * div["windspeed"])


def test_season_labels_follow_dates(day_clean):
    jan = day_clean[day_clean["dteday"] == "2011-01-15"].iloc[0]
    jul = day_clean[day_clean["dteday"] == "2011-07-15"].iloc[0]
    assert jan["season_label"] == "Winter" and jul["season_label"] == "Summer"


def test_daytype_partition(day_clean):
    counts = day_clean["daytype"].value_counts().to_dict()
    assert counts == {"Working day": 500, "Weekend": 210, "Holiday": 21}


def test_hour_flags_and_absent_day_marker(hour_clean):
    assert hour_clean["hum_zero_flag"].sum() == 22
    assert hour_clean.loc[hour_clean["dteday"] == "2012-10-29", "n_observed_hours_in_day"].iloc[0] == 1
    assert hour_clean["day_has_absent_hours"].max() == 1


def test_pipeline_writes_outputs_and_leaves_raw_data_intact(tmp_path):
    metrics = cleaning.run_pipeline(tmp_path)
    for rel in ["data/processed/day_clean.csv", "data/processed/hour_clean.csv", "data/processed/hour_grid_zero_filled.csv",
                "data/processed/absent_hourly_slots.csv", "reports/metrics/data_quality.json", "docs/DATA_QUALITY_REPORT.md"]:
        assert (tmp_path / rel).exists(), rel
    saved = json.loads((tmp_path / "reports/metrics/data_quality.json").read_text())
    assert saved["gaps"]["absent_slots"] == metrics["gaps"]["absent_slots"] == 165
    assert "circular" in (tmp_path / "docs/DATA_QUALITY_REPORT.md").read_text()
    assert verify_manifest() == []
