import pandas as pd

from src import config


def test_paths_exist():
    for path in (config.DAY_CSV, config.HOUR_CSV, config.README_TXT, config.CHECKSUM_FILE):
        assert path.exists(), f"missing: {path}"


def test_holdout_is_inside_data_range_and_ordered():
    start = pd.Timestamp(config.REGRESSION_HOLDOUT_START)
    assert pd.Timestamp(config.DATA_START) < start <= pd.Timestamp(config.REGRESSION_HOLDOUT_END)


def test_horizons_sorted_and_max():
    assert list(config.FORECAST_HORIZONS) == sorted(config.FORECAST_HORIZONS)
    assert config.FORECAST_MAX_HORIZON == 30


def test_leakage_columns_declared():
    assert set(config.LEAKAGE_COLUMNS) == {"casual", "registered"}


def test_normalisation_divisors_match_readme():
    assert config.NORMALISATION_DIVISORS == {"temp": 41.0, "atemp": 50.0, "hum": 100.0, "windspeed": 67.0}
