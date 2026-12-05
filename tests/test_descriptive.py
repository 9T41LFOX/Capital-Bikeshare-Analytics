import numpy as np

from src.analysis import descriptive as desc


def test_descriptive_table_matches_pandas(day_clean):
    t = desc.descriptive_table(day_clean, ["cnt"]).iloc[0]
    x = day_clean["cnt"]
    assert t["n"] == 731 and np.isclose(t["mean"], x.mean()) and np.isclose(t["std"], x.std())
    assert np.isclose(t["variance"], x.var()) and np.isclose(t["iqr"], x.quantile(.75) - x.quantile(.25))
    assert t["mean_ci_low"] < t["mean"] < t["mean_ci_high"] and t["min"] == 22 and t["max"] == 8714


def test_frequency_distribution_accounts_for_every_value(day_clean, hour_clean):
    f = desc.frequency_distribution(day_clean["cnt"], desc.DAILY_CNT_EDGES, [f"{a}" for a in desc.DAILY_CNT_EDGES[:-1]])
    assert f["frequency"].sum() == 731 and np.isclose(f["cumulative_pct"].iloc[-1], 100)
    h = desc.frequency_distribution(hour_clean["cnt"], desc.HOURLY_CNT_EDGES, desc.HOURLY_CNT_LABELS)
    assert h["frequency"].sum() == len(hour_clean)      # hourly counts start at 1, so no value falls outside the classes


def test_categorical_modes(day_clean):
    m = desc.categorical_modes(day_clean, ["workingday", "weathersit"]).set_index("variable")
    assert m.loc["workingday", "mode"] == 1 and m.loc["workingday", "mode_count"] == 500
    assert m.loc["weathersit", "mode"] == 1 and m.loc["weathersit", "mode_count"] == 463


def test_group_descriptives_partition(day_clean):
    g = desc.group_descriptives(day_clean, "season_label", "cnt")
    assert g["n"].sum() == 731 and (g["ci_low"] < g["mean"]).all()
