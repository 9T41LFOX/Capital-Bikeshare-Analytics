import pandas as pd

from src import config


def test_shapes_match_phase0_audit():
    assert pd.read_csv(config.DAY_CSV).shape == config.DAY_SHAPE
    assert pd.read_csv(config.HOUR_CSV).shape == config.HOUR_SHAPE


def test_cnt_equals_casual_plus_registered():
    for path in (config.DAY_CSV, config.HOUR_CSV):
        df = pd.read_csv(path)
        assert (df["cnt"] == df["casual"] + df["registered"]).all()
