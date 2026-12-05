import numpy as np
import pandas as pd

from src.models import diagnostics as D
from src.models import predict as P


def _row(**kw):
    base = {"hr": 17, "season": 3, "yr": 1, "mnth": 7, "holiday": 0, "weekday": 3, "workingday": 1, "weathersit": 1,
            "temp": 0.6, "hum": 0.5, "windspeed": 0.2}
    base.update(kw)
    return pd.DataFrame([base])


def test_feature_ranges_exclude_flagged_humidity(hour_clean):
    r = D.feature_ranges(hour_clean)
    assert r["hum"]["min"] > 0                      # the 22 flagged zero readings are ignored
    assert 0 <= r["temp"]["min"] < r["temp"]["max"] <= 1
    assert r["allowed"]["hr"] == list(range(24))


def test_validate_inputs_accepts_valid_and_rejects_invalid(hour_clean):
    r = D.feature_ranges(hour_clean)
    P.validate_inputs(_row(), r)
    for bad in (_row(hr=24), _row(season=5), _row(weathersit=0), _row(temp=1.5), _row(hum=0.0), _row(windspeed=-0.1)):
        try:
            P.validate_inputs(bad, r)
        except P.InputRangeError:
            continue
        raise AssertionError("invalid input accepted")
    try:
        P.validate_inputs(_row().drop(columns=["hum"]), r)
    except P.InputRangeError:
        return
    raise AssertionError("missing column accepted")


def test_predict_demand_with_saved_model(quick_regression_run, hour_clean):
    root, _ = quick_regression_run
    model = P.load_model(root / "models/regression_final_full.joblib")
    r = D.feature_ranges(hour_clean)
    X = pd.concat([_row(hr=17), _row(hr=4)], ignore_index=True)
    pred = P.predict_demand(model, X, r)
    assert pred.shape == (2,) and np.isfinite(pred).all() and (pred >= 0).all()
    assert pred[0] > pred[1]                         # rush hour beats 4 am for identical weather


def test_predict_rejects_leaky_columns(quick_regression_run):
    root, _ = quick_regression_run
    model = P.load_model(root / "models/regression_final_full.joblib")
    try:
        P.predict_demand(model, _row().assign(casual=10))
    except Exception as exc:
        assert "casual" in str(exc)
        return
    raise AssertionError("leaky column accepted")
