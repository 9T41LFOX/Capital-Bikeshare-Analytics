import numpy as np
import pandas as pd

from src import config
from src.forecasting import models as FM
from src.forecasting import validation as V


class Probe(FM.Forecaster):
    name, family, complexity = "probe", "baseline", 0

    def __init__(self):
        self.lengths = []

    def fit_forecast(self, y, horizon, levels=FM.LEVELS):
        self.lengths.append(len(y))
        return FM.ForecastResult(np.full(horizon, float(y[-1])))


class Flaky(FM.Forecaster):
    name, family, complexity = "flaky", "baseline", 1

    def fit_forecast(self, y, horizon, levels=FM.LEVELS):
        if len(y) % 3 != 0:
            raise ValueError("boom")
        return FM.ForecastResult(np.full(horizon, float(y[-1])))


def _series(n=140, seed=1):
    rng = np.random.default_rng(seed)
    return pd.Series(500 + rng.normal(0, 30, n).cumsum() * 0 + rng.normal(0, 30, n), index=pd.date_range("2020-01-01", periods=n, freq="D"))


def test_origins_for_the_real_series():
    o = V.origin_indices(731, config.FORECAST_FIRST_ORIGIN_INDEX, config.FORECAST_ORIGIN_STEP, 30)
    assert len(o) == 45 and o[0] == 392 and o[-1] == 700 and o[-1] + 30 <= 731


def test_no_lookahead_models_only_see_data_before_each_origin():
    s, probe = _series(), Probe()
    fc, fails, origins = V.rolling_origin(s, [probe], horizon=10, first_origin=60, step=10)
    assert probe.lengths == origins and fails.empty
    y = s.to_numpy()
    for r in fc.itertuples():
        assert r.date == s.index[r.origin_index + r.h - 1] and np.isclose(r.actual, y[r.origin_index + r.h - 1])
        assert np.isclose(r.forecast, y[r.origin_index - 1])          # the forecast is exactly the last TRAINING value
        assert r.train_end < r.date


def test_failed_fits_are_recorded_not_fatal_and_reduce_completeness():
    s = _series()
    fc, fails, origins = V.rolling_origin(s, [Probe(), Flaky()], horizon=10, first_origin=60, step=1)
    assert len(fails) > 0 and (fails["model"] == "flaky").all() and fails["error"].str.contains("boom").all()
    m = V.evaluate(fc, s, len(origins), horizons=(7, 10))
    comp = m.groupby("model")["completeness"].first()
    assert comp["probe"] == 1.0 and comp["flaky"] < 0.9
    summ = V.model_summary(m, [Probe(), Flaky()])
    chosen, detail = V.select_model(summ)
    assert chosen == "probe" and "flaky" in detail["excluded_for_incompleteness"]


def test_evaluate_matches_hand_calculation():
    y = np.tile([100.0, 200.0], 40) + 0.5 * np.arange(80)        # not perfectly periodic, so the MASE scale is positive
    s = pd.Series(y, index=pd.date_range("2020-01-01", periods=80, freq="D"))
    T, H = 50, 4
    fc = pd.DataFrame({"model": "m", "origin_index": T, "train_end": s.index[T - 1], "h": np.arange(1, H + 1), "date": s.index[T:T + H],
                       "actual": y[T:T + H], "forecast": y[T:T + H] + 10.0, "converged": True})
    for lo, hi in (("lower80", "upper80"), ("lower95", "upper95")):
        fc[lo], fc[hi] = fc["forecast"] - 15, fc["forecast"] + 15
    m = V.evaluate(fc, s, 1, horizons=(2, 4), m=2).set_index("horizon")
    scale = np.abs(y[2:T] - y[:T - 2]).mean()
    assert np.isclose(m.loc[4, "mae"], 10) and np.isclose(m.loc[4, "rmse"], 10) and np.isclose(m.loc[4, "bias"], 10)
    assert np.isclose(m.loc[4, "mase"], 10 / scale) and m.loc[4, "coverage95"] == 1.0 and np.isclose(m.loc[2, "width80"], 30)
    assert m.loc[2, "n_forecasts"] == 2 and m.loc[4, "n_forecasts"] == 4


def test_selection_applies_parsimony_rule():
    summ = pd.DataFrame({"model": ["Seasonal naive (x)", "Simple", "Complex"], "avg_mase": [1.30, 1.02, 1.00], "completeness": [1, 1, 1],
                         "complexity": [0, 1, 4], "family": ["baseline", "ets", "sarima"]})
    chosen, d = V.select_model(summ, tolerance=0.05)
    assert chosen == "Simple" and d["best_model"] == "Complex" and d["improvement_vs_seasonal_naive_pct"] > 20
    assert V.select_model(summ.assign(avg_mase=[1.30, 1.20, 1.00]), tolerance=0.05)[0] == "Complex"


def test_calibration_recovers_known_error_distribution_and_brackets_forecasts():
    rng = np.random.default_rng(3)
    n_orig, H = 60, 30
    rows = []
    for T in range(n_orig):
        f = rng.uniform(3000, 6000, H)
        rows.append(pd.DataFrame({"origin_index": T, "h": np.arange(1, H + 1), "forecast": f, "actual": f * np.exp(rng.normal(0, 0.2, H)),
                                  "lower80": np.nan, "upper80": np.nan, "lower95": np.nan, "upper95": np.nan}))
    fc = pd.concat(rows, ignore_index=True)
    cal = V.fit_calibration(fc)
    assert abs(cal["1-7"]["80"][1] - 0.2 * 1.2816) < 0.06 and cal["1-7"]["n"] == n_orig * 7
    lo, hi = V.apply_calibration(np.array([4000.0, 4000.0]), np.array([1, 20]), cal, 95)
    assert (lo < 4000).all() and (hi > 4000).all()
    chk = V.calibration_check(fc)
    assert 0.74 < chk["calibrated_coverage80"] < 0.86 and 0.91 < chk["calibrated_coverage95"] < 0.99


def test_cache_roundtrip(tmp_path):
    s = _series()
    a, _, _ = V.rolling_origin(s, [Probe()], horizon=5, first_origin=60, step=20, cache_dir=tmp_path)
    b, _, _ = V.rolling_origin(s, [Probe()], horizon=5, first_origin=60, step=20, cache_dir=tmp_path)
    assert len(list(tmp_path.glob("*.csv"))) == 1 and np.allclose(a["forecast"], b["forecast"]) and len(a) == len(b)


def test_mase_is_nan_not_a_crash_when_the_series_is_perfectly_periodic():
    y = np.tile([100.0, 200.0], 40)
    s = pd.Series(y, index=pd.date_range("2020-01-01", periods=80, freq="D"))
    fc = pd.DataFrame({"model": "m", "origin_index": 50, "train_end": s.index[49], "h": [1, 2], "date": s.index[50:52], "actual": y[50:52],
                       "forecast": y[50:52] + 5.0, "converged": True, "lower80": np.nan, "upper80": np.nan, "lower95": np.nan, "upper95": np.nan})
    m = V.evaluate(fc, s, 1, horizons=(2,), m=2)
    assert np.isnan(m["mase"].iloc[0]) and np.isclose(m["mae"].iloc[0], 5.0)
