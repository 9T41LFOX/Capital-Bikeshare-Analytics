import numpy as np
import pandas as pd

from src import config
from src.dashboard import data as D
from src.dashboard import logic as L
from src.models import predict as P
from src.models.features import FEATURES, assert_no_leakage
from src.sensitivity import scenarios as S


def _future(quick_forecast_run):
    return D.Store(quick_forecast_run[0]).forecast_future_selected()


def _model(quick_regression_run):
    s = D.Store(quick_regression_run[0])
    return s.regression_model(), s.regression_ranges()


def test_horizons_are_consistent_prefixes_of_the_same_run(quick_forecast_run):
    f = _future(quick_forecast_run)
    s7, s14, s30 = (L.horizon_slice(f, h) for h in (7, 14, 30))
    assert (len(s7), len(s14), len(s30)) == (7, 14, 30)
    assert np.allclose(s14.head(7)["forecast"], s7["forecast"]) and np.allclose(s30.head(14)["forecast"], s14["forecast"])


def test_forecast_summary_matches_manual_calculation(quick_forecast_run):
    f = _future(quick_forecast_run)
    for h in (7, 14, 30):
        s, g = L.forecast_summary(f, h), f.head(h)
        assert np.isclose(s["mean_daily"], g["forecast"].mean()) and np.isclose(s["total"], g["forecast"].sum())
        assert s["max_daily"] == g["forecast"].max() and s["min_daily"] == g["forecast"].min()
        assert s["peak_date"] == str(g.loc[g["forecast"].idxmax(), "date"].date()) and s["last_date"] == str(g["date"].iloc[-1].date())
        assert np.isclose(s["calibrated_80_halfwidth_pct"], (g["calibrated_upper80"] - g["calibrated_lower80"]).mean() / 2 / g["forecast"].mean() * 100)


def test_export_has_expected_rows_columns_and_round_trips(quick_forecast_run):
    f = _future(quick_forecast_run)
    for h in (7, 30):
        e = L.forecast_export(f, h)
        assert len(e) == h and {"date", "days_ahead", "forecast_rentals", "calibrated_lower95", "calibrated_upper95", "model", "label"} <= set(e.columns)
        assert not e.isna().all().any() and e["date"].iloc[0] == "2013-01-01"
        back = pd.read_csv(pd.io.common.StringIO(e.to_csv(index=False)))
        assert np.allclose(back["forecast_rentals"], e["forecast_rentals"]) and "Not verified real-time demand" in back["label"].iloc[0]


def test_date_lookup_and_spread(quick_forecast_run):
    store = D.Store(quick_forecast_run[0])
    f, fa = store.forecast_future_selected(), store.forecast_future_all()
    row = L.date_row(f, "2013-01-10")
    assert int(row["h"]) == 10
    try:
        L.date_row(f, "2014-01-01")
    except KeyError:
        pass
    else:
        raise AssertionError("expected KeyError")
    sp = L.projection_spread(fa, 14)
    assert set(sp["model"]) == set(fa.columns) - {"date", "h"} and sp["mean_daily"].is_monotonic_increasing
    m = sp.iloc[0]["model"]
    assert np.isclose(sp.iloc[0]["mean_daily"], fa[fa["h"] <= 14][m].mean())


def test_regression_input_row_is_clean_and_complete(quick_regression_run):
    _, ranges = _model(quick_regression_run)
    row = L.build_row(17, 1, 20.0, 50.0, 2, True, ranges)
    assert list(row.columns) == FEATURES
    assert_no_leakage(list(row.columns))
    assert row.iloc[0]["mnth"] == S.SEASON_MONTH[1] and row.iloc[0]["weekday"] == 3 and row.iloc[0]["yr"] == 1 and row.iloc[0]["holiday"] == 0
    assert np.isclose(row.iloc[0]["temp"], 20 / 41) and np.isclose(row.iloc[0]["hum"], 0.5)
    assert L.build_row(8, 3, 20, 50, 1, False, ranges).iloc[0]["weekday"] == 6


def test_input_bounds_lie_inside_the_training_range(quick_regression_run):
    _, ranges = _model(quick_regression_run)
    b = L.input_bounds(ranges)
    assert 0 <= b["temp_c"][0] < b["temp_c"][2] < b["temp_c"][1] <= 41 and 0 < b["hum_pct"][0] < b["hum_pct"][2] < b["hum_pct"][1] <= 100


def test_predictor_is_sensible_and_rejects_out_of_range_inputs(quick_regression_run):
    model, ranges = _model(quick_regression_run)
    kw = dict(hour=17, season=3, temp_c=24.0, hum_pct=55.0, weather=1, workingday=True)
    assert L.predict_one(model, ranges, **kw) > L.predict_one(model, ranges, **{**kw, "hour": 4}) >= 0
    prof = L.day_profile(model, ranges, **{k: v for k, v in kw.items() if k != "hour"})
    assert len(prof) == 24 and (prof["predicted"] >= 0).all() and np.isclose(prof.loc[17, "predicted"], L.predict_one(model, ranges, **kw))
    for bad in (dict(temp_c=100.0), dict(hum_pct=0.0), dict(hour=24), dict(weather=0)):
        try:
            L.predict_one(model, ranges, **{**kw, **bad})
        except P.InputRangeError:
            continue
        raise AssertionError(f"accepted invalid input {bad}")


def test_explanation_is_consistent_with_the_predictions(quick_regression_run):
    model, ranges = _model(quick_regression_run)
    kw = dict(hour=17, season=3, temp_c=26.0, hum_pct=55.0, weather=1, workingday=True)
    p = L.predict_one(model, ranges, **kw)
    ex = L.explain_prediction(model, ranges, **kw).set_index("input")
    assert len(ex) == 6
    prof = L.day_profile(model, ranges, season=3, temp_c=26.0, hum_pct=55.0, weather=1, workingday=True)
    assert np.isclose(ex.loc["Hour of day", "effect of your choice"], p - prof["predicted"].mean())
    assert abs(ex.loc["Weather situation", "effect of your choice"]) < 1e-9          # clear weather IS the reference
    assert np.allclose(ex["effect of your choice"], p - ex["prediction with reference"])


def test_live_whatif_matches_the_saved_scenario_table(quick_regression_run, hour_clean):
    model, ranges = _model(quick_regression_run)
    ident = L.live_whatif(model, hour_clean, ranges, 3, 0, 0, None)
    assert ident["pct_change"] == 0 and ident["abs_change"] == 0 and len(ident["hourly"]) == 24
    live = L.live_whatif(model, hour_clean, ranges, 3, 5, 0, None)
    row = S.run_scenarios(model, S.baseline_profile(hour_clean, 3), ranges)
    assert np.isclose(live["pct_change"], row[row["scenario"] == "Temperature +5 C"]["pct_change"].iloc[0])
    assert live["scenario_inputs"]["temp_c"] - live["baseline_inputs"]["temp_c"] == 5.0 or abs(live["scenario_inputs"]["temp_c"] - live["baseline_inputs"]["temp_c"] - 5) < 1e-9
    assert L.live_whatif(model, hour_clean, ranges, 1, 0, 0, 3)["scenario_inputs"]["weather"] == 3


def test_strategy_view_curve_buffers_and_manual_override(quick_scenarios_run):
    frame = quick_scenarios_run[1]["frame"]
    v = L.strategy_view(frame, 0.8)
    assert len(v["curve"]) == 3 * len(L.FINE_BUFFERS) and len(v["at_buffers"]) == 3
    for _, g in v["curve"].groupby("strategy"):
        assert g["coverage"].is_monotonic_increasing
    hit = v["required"].dropna(subset=["buffer_needed"])
    assert (hit["coverage_achieved"] >= 0.8).all()
    manual = {n: 0.1 for n in v["buffers"].index}
    m = L.strategy_view(frame, 0.8, manual)
    assert (m["at_buffers"]["buffer"] == 0.1).all()
    assert np.isclose(m["at_buffers"].set_index("strategy").loc["B forecast-informed", "coverage"], np.mean(frame["plan_B"] * 1.1 >= frame["actual"]))


def test_hour_weekday_handles_filtered_subsets(hour_clean):
    full = L.hour_weekday(hour_clean)
    assert list(full.columns) == L.WEEKDAY_ORDER and full.shape == (24, 7)
    weekend = L.hour_weekday(hour_clean[hour_clean["is_weekend"] == 1])
    assert set(weekend.columns) == {"Sat", "Sun"} and len(weekend) == 24
