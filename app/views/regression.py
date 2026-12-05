"""Regression Analysis: model performance, actual vs predicted, residuals, importance and an interactive predictor."""
import math

import pandas as pd
import streamlit as st

from app import ui
from src import config
from src.dashboard import charts as CH
from src.dashboard import logic as L

META = {"datetime", "dteday", "hr", "workingday", "weathersit", "actual", "in_event_window"}


def _slider_bounds(lo: float, hi: float, med: float, step: float) -> tuple[float, float, float]:
    lo_r, hi_r = math.ceil(lo / step) * step, math.floor(hi / step) * step
    return float(lo_r), float(hi_r), float(min(max(round(med / step) * step, lo_r), hi_r))


def _predict_tab():
    st.markdown("Choose conditions and the saved regression model returns the predicted rentals for that hour. Inputs are limited to the ranges seen in 2011-2012.")
    ranges, mdl = ui.load("regression_ranges"), ui.model()
    b = L.input_bounds(ranges)
    t_lo, t_hi, t_md = _slider_bounds(*b["temp_c"], 0.5)
    h_lo, h_hi, h_md = _slider_bounds(*b["hum_pct"], 1.0)
    c = st.columns(3)
    hour = c[0].slider("Hour of day", 0, 23, 17, key="rg_hour")
    season = c[1].selectbox("Season", [1, 2, 3, 4], index=2, format_func=lambda s: config.SEASON_LABELS[s], key="rg_season")
    work = c[2].radio("Working day", ["Yes", "No"], horizontal=True, key="rg_work") == "Yes"
    c = st.columns(3)
    temp = c[0].slider("Temperature (degrees C)", t_lo, t_hi, t_md, 0.5, key="rg_temp")
    hum = c[1].slider("Humidity (%)", h_lo, h_hi, h_md, 1.0, key="rg_hum")
    weather = c[2].selectbox("Weather situation", [1, 2, 3], format_func=lambda w: config.WEATHER_LABELS[w], key="rg_weather")
    with st.expander("Advanced inputs and fixed assumptions"):
        wind = st.slider("Wind speed (% of the dataset maximum)", 0.0, float(math.floor(b["wind_pct"][1])), float(round(b["wind_pct"][2])), 1.0, key="rg_wind")
        st.markdown("Fixed at representative values: year 2012, month in the middle of the chosen season, Wednesday (working day) or Saturday (non-working day), no public holiday. "
                    "Weather situation code 4 is excluded because the data contain only 3 such hours.")
    kw = dict(hour=hour, season=season, temp_c=temp, hum_pct=hum, weather=weather, workingday=work, wind_pct=wind)
    pred = L.predict_one(mdl, ranges, **kw)
    reg = ui.load("metric", "regression_metrics")["holdout_selected"]["all hold-out days"]
    m1, m2 = st.columns(2)
    m1.metric("Predicted rentals in that hour", f"{pred:,.0f}", f"typical error about {reg['mae']:.0f} rentals", delta_color="off")
    m2.metric("Predicted for the whole day", f"{L.day_profile(mdl, ranges, season, temp, hum, weather, work, wind)['predicted'].sum():,.0f}", "same weather in every hour", delta_color="off")
    st.caption(f"On held-out hours the model's average absolute error was {reg['mae']:.0f} rentals and it under-predicted by {abs(reg['bias']):.0f} on average, so treat levels as approximate.")
    ui.plot(CH.prediction_profile(L.day_profile(mdl, ranges, season, temp, hum, weather, work, wind), hour), "rg_profile")
    st.subheader("How the model produced this prediction")
    st.markdown("The model is a gradient-boosted tree ensemble. It does not have a single equation, so the table shows a transparent what-if: each input is replaced by a neutral reference "
                "while the others stay as chosen. Effects overlap because the model combines inputs non-linearly, so they do not add up exactly.")
    ex = L.explain_prediction(mdl, ranges, **kw)
    ui.plot(CH.effects_bar(ex), "rg_effects")
    ui.table(ex.round(1))


@ui.guarded
def render():
    ui.header("Regression Analysis", "Hourly rentals predicted from hour, calendar and weather. Trained on 2011 to August 2012 and tested on September-December 2012.")
    m = ui.load("metric", "regression_metrics")
    t1, t2, t3, t4, t5 = st.tabs(["Model and performance", "Actual vs predicted", "Residuals", "Feature importance", "Predict demand"])
    with t1:
        h = m["holdout_selected"]["all hold-out days"]
        st.markdown(f"**Selected model: {m['selected_model']}** | training {m['training_period'][0]} to {m['training_period'][1]} ({m['n_train']:,} hours) | hold-out {m['test_period'][0]} to {m['test_period'][1]} ({m['n_test']:,} hours)")
        c = st.columns(5)
        for col, (lab, val) in zip(c, [("RMSE", f"{h['rmse']:.1f}"), ("MAE", f"{h['mae']:.1f}"), ("R²", f"{h['r2']:.3f}"), ("WAPE", f"{h['wape']:.1%}"), ("Bias", f"{h['bias']:+.1f}")]):
            col.metric(lab, val)
        st.caption(f"Selection rule: {m['selection']['rule']} (chosen using cross-validation inside the training period only). Bias is mean prediction minus actual: negative means under-prediction.")
        scope = st.radio("Hold-out scope", ["all hold-out days", "excluding event window"], horizontal=True, key="rg_scope")
        ho = ui.load("result", "regression_holdout_metrics")
        ho = ho[ho["scope"] == scope]
        ui.plot(CH.model_rmse_bars(ho), "rg_models")
        ui.table(ho[["model", "n", "mae", "rmse", "r2", "wape", "bias"]].round(3))
        st.markdown("**Cross-validation (training period only)**")
        ui.table(ui.load("result", "regression_cv_best_per_model")[["model", "params", "rmse_mean", "rmse_std", "mae_mean", "r2_mean"]].round(2))
    with t2:
        preds = ui.load("regression_predictions")
        models = [c for c in preds.columns if c not in META]
        sel = st.selectbox("Model", models, index=models.index(m["selected_model"]), key="rg_model")
        ui.plot(CH.regression_scatter(preds, sel), "rg_scatter")
        dmin, dmax = preds["dteday"].min().date(), preds["dteday"].max().date()
        rng = st.date_input("Date range for the hourly chart", value=(dmin, min(dmax, (pd.Timestamp(dmin) + pd.Timedelta(days=13)).date())), min_value=dmin, max_value=dmax, key="rg_range")
        lo, hi = (rng if isinstance(rng, (tuple, list)) and len(rng) == 2 else (dmin, dmax))
        cmp_models = st.multiselect("Models to overlay", models, default=[sel], key="rg_overlay") or [sel]
        sub = preds[(preds["dteday"] >= pd.Timestamp(lo)) & (preds["dteday"] <= pd.Timestamp(hi))]
        ui.plot(CH.regression_timeseries(sub, cmp_models), "rg_ts")
        ui.csv_download("Download hold-out predictions (CSV)", preds.assign(datetime=preds["datetime"].astype(str)).drop(columns=["dteday"]), "regression_holdout_predictions.csv", "rg_dl")
    with t3:
        preds = ui.load("regression_predictions")
        resid = preds["actual"] - preds[m["selected_model"]]
        r = m["residuals"]
        c = st.columns(4)
        c[0].metric("Mean residual", f"{r['mean_residual']:+.1f}")
        c[1].metric("Within 50 rentals", f"{r['share_within_50']:.0%}")
        c[2].metric("Within 100 rentals", f"{r['share_within_100']:.0%}")
        c[3].metric("Lag-1 autocorrelation", f"{r['acf_lag1']:.2f}")
        a, b = st.columns(2)
        with a:
            ui.plot(CH.residual_hist(resid), "rg_rh")
        with b:
            ui.plot(CH.residual_vs_pred(preds[m["selected_model"]], resid), "rg_rp")
        ui.plot(CH.error_by_hour(ui.load("table", "regression_error_by_hour")), "rg_eh")
        st.caption("Errors persist across neighbouring hours (autocorrelation) and grow with the level of demand, so uncertainty on any single day is larger than a per-hour error suggests.")
        for name, label in [("weathersit", "By weather situation"), ("month", "By month"), ("workingday", "By working day")]:
            st.markdown(f"**{label}**")
            ui.table(ui.load("table", f"regression_error_by_{name}").round(2))
    with t4:
        imp = ui.load("result", "regression_feature_importance")
        ui.plot(CH.importance_bar(imp), "rg_imp")
        ui.table(imp.round(2))
        st.caption("Importance is the increase in hold-out RMSE when a feature is shuffled. `yr` is constant in the hold-out, so it is measured by removing it and refitting. Importance describes what the model relies on, not causal effects.")
    with t5:
        _predict_tab()
