import numpy as np
import pandas as pd

from src import config
from src.models import features as F


def test_leakage_guard_rejects_forbidden_columns():
    for bad in ("casual", "registered", "cnt", "instant", "dteday", "atemp"):
        try:
            F.assert_no_leakage(F.FEATURES + [bad])
        except F.LeakageError:
            continue
        raise AssertionError(f"{bad} should be rejected")


def test_configured_features_are_clean_and_complete():
    F.assert_no_leakage(F.FEATURES)
    assert len(F.FEATURES) == len(set(F.FEATURES)) == 11 and F.TARGET == "cnt"


def test_chronological_split_has_no_overlap_and_no_shuffling(hour_clean):
    train, test = F.chronological_split(hour_clean)
    assert (len(train), len(test)) == (14491, 2888)
    assert train["dteday"].max() < test["dteday"].min() == pd.Timestamp(config.REGRESSION_HOLDOUT_START)
    for part in (train, test):
        assert part["datetime"].is_monotonic_increasing
    assert len(train) + len(test) == len(hour_clean)


def test_expanding_window_folds_are_leak_free(hour_clean):
    train, _ = F.chronological_split(hour_clean)
    folds = F.expanding_window_folds(train)
    assert len(folds) == config.CV_FOLDS
    for f in folds:
        assert set(f.train_idx).isdisjoint(f.test_idx)
        assert train.loc[f.train_idx, "dteday"].max() < f.test_start <= train.loc[f.test_idx, "dteday"].min()
        assert train.loc[f.test_idx, "dteday"].max() <= f.test_end
    assert [len(f.train_idx) for f in folds] == sorted(len(f.train_idx) for f in folds)      # expanding
    for a, b in zip(folds, folds[1:]):
        assert a.test_end < b.test_start                                                      # windows do not overlap
    assert folds[-1].test_end == train["dteday"].max()


def test_design_columns():
    X = pd.DataFrame({"hr": [0, 17], "workingday": [0, 1], "temp": [0.5, 0.2]})
    out = F.add_design_columns(X)
    assert list(out["hr_wd"]) == [0, 41] and np.allclose(out["temp_sq"], [0.25, 0.04])
    assert "hr_wd" not in X.columns            # input untouched
