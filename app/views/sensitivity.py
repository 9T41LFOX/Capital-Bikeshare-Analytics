"""Sensitivity Analysis: interactive what-if on the saved regression model, plus the saved scenario tables, grids and curves."""
import streamlit as st

from app import ui
from src import config
from src.dashboard import charts as CH
from src.dashboard import logic as L

SEASON_OPTIONS = [1, 2, 3, 4]
WEATHER_OPTIONS = {"Unchanged (clear, code 1)": None, "Code 2: mist / cloudy": 2, "Code 3: light snow / rain": 3}
SEASON_NAMES = [config.SEASON_LABELS[i] for i in SEASON_OPTIONS]


@ui.guarded
def render():
    ui.header("Sensitivity Analysis", "How the trained model's predicted daily demand responds when weather inputs change. Model-based what-if analysis, not evidence of causal effects.")
    st.info("The baseline is a typical clear-weather 2012 working day in the chosen season. Changes are applied to every hour of that day and clipped to the range seen in training.")
    t1, t2, t3, t4, t5 = st.tabs(["Interactive what-if", "Scenario results", "Two-parameter grids", "Response curves", "Robustness and population check"])
    with t1:
        c = st.columns(4)
        season = c[0].selectbox("Season", SEASON_OPTIONS, index=2, format_func=lambda s: config.SEASON_LABELS[s], key="sn_season")
        dtemp = c[1].slider("Temperature change (degrees C)", -10, 10, 5, 1, key="sn_temp")
        dhum = c[2].slider("Humidity change (percentage points)", -30, 30, 0, 5, key="sn_hum")
        wlabel = c[3].selectbox("Weather situation", list(WEATHER_OPTIONS), key="sn_weather")
        r = L.live_whatif(ui.model(), ui.load("hour"), ui.load("regression_ranges"), season, dtemp, dhum, WEATHER_OPTIONS[wlabel])
        m = st.columns(4)
        m[0].metric("Baseline daily demand", f"{r['baseline_daily']:,.0f}")
        m[1].metric("Modified daily demand", f"{r['scenario_daily']:,.0f}")
        m[2].metric("Absolute change", f"{r['abs_change']:+,.0f}")
        m[3].metric("Percentage change", f"{r['pct_change']:+.1f}%")
        b, s = r["baseline_inputs"], r["scenario_inputs"]
        st.caption(f"Baseline mean inputs: {b['temp_c']:.1f} C, {b['hum_pct']:.0f}% humidity, weather code {b['weather']}  ->  modified: {s['temp_c']:.1f} C, {s['hum_pct']:.0f}% humidity, weather code {s['weather']}. "
                   "Absolute levels are approximate (the model under-predicts recent demand by about 10% and totals include hours the data often leave unrecorded); percentage changes are the more reliable quantity.")
        if r["clipped"]:
            st.warning("Some inputs were clipped to the range observed in the training data.")
        ui.plot(CH.whatif_hourly(r["hourly"]), "sn_hourly")
    with t2:
        scen = ui.load("table", "sensitivity_scenarios")
        season_name = st.selectbox("Season", SEASON_NAMES, index=2, key="sn_res_season")
        ui.plot(CH.scenario_bars(scen, season_name), "sn_bars")
        d = scen[scen["season_name"] == season_name]
        d = d.assign(baseline=d.apply(lambda x: f"{x['baseline_temp_c']:.1f} C, {x['baseline_hum_pct']:.0f}%, code {x['baseline_weather_code']}", axis=1),
                     modified=d.apply(lambda x: f"{x['scenario_temp_c']:.1f} C, {x['scenario_hum_pct']:.0f}%, code {x['scenario_weather_code']}", axis=1))
        ui.table(d[["scenario", "baseline", "modified", "baseline_daily", "scenario_daily", "abs_change", "pct_change", "peak_hour_pct_change", "models_agree_on_direction", "clipped"]].round(1))
        ui.csv_download("Download all scenario results (CSV)", scen, "sensitivity_scenarios.csv", "sn_dl")
        with st.expander("Interpretation of each scenario"):
            for row in d.itertuples():
                st.markdown(f"- **{row.scenario}:** {row.interpretation}")
    with t3:
        c = st.columns(2)
        season_name = c[0].selectbox("Season", SEASON_NAMES, index=2, key="sn_grid_season")
        kind = c[1].radio("Parameters", ["Temperature x weather situation", "Temperature x humidity"], horizontal=True, key="sn_grid_kind")
        if kind.startswith("Temperature x weather"):
            g = ui.load("table", "sensitivity_grid_temp_weather")
            m = g[g["season_name"] == season_name].pivot(index="dtemp_c", columns="weather_code", values="pct_change").sort_index(ascending=False)
            xt = "Weather situation code"
        else:
            g = ui.load("table", "sensitivity_grid_temp_humidity")
            m = g[g["season_name"] == season_name].pivot(index="dtemp_c", columns="dhum_pp", values="pct_change").sort_index(ascending=False)
            xt = "Humidity change (percentage points)"
        m.index = [f"{v:+d} C" for v in m.index]
        ui.plot(CH.heatmap(m, f"{season_name} working day: % change in model-implied daily demand", xt, "Temperature change", "% change", "RdYlGn", zmid=0, annotate=True, fmt="{:+.0f}%", height=520), "sn_grid")
    with t4:
        season_name = st.selectbox("Season", SEASON_NAMES, index=0, key="sn_curve_season")
        ui.plot(CH.response_curves(ui.load("table", "sensitivity_response_curves"), season_name), "sn_curve")
        st.caption("Demand versus temperature with every other input held at the baseline day. The shape differs by season: warmth helps in winter, while very hot summer days reduce demand in the model.")
    with t5:
        summ = ui.load("metric", "sensitivity_summary")
        st.markdown(f"All {len(summ['robustness_models']) + 1} model families agree on the direction of the change in **{summ['share_scenarios_all_models_agree_on_direction']:.0%}** of scenarios.")
        scen = ui.load("table", "sensitivity_scenarios")
        dis = scen[(scen["group"] != "baseline") & (~scen["models_agree_on_direction"])]
        st.markdown("**Scenarios where the model families disagree on direction** (treat these as unresolved; humidity is the least reliable input):")
        ui.table(dis[["season_name", "scenario", "pct_change", "pct_min_across_models", "pct_max_across_models"]].round(1))
        st.markdown("**Population-level check:** the same shifts applied to the real September-December 2012 inputs (train-only model).")
        ui.table(ui.load("table", "sensitivity_population").round(2))
        st.caption("Rows share_clipped > 0 mean some hours were already at the edge of the observed range and could not move further.")
