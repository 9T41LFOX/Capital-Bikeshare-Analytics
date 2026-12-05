"""Demand Analysis: trends, hourly patterns, seasonality, weather relationships and user types, with filters."""
import pandas as pd
import streamlit as st

from app import ui
from src import config
from src.analysis import descriptive as desc
from src.analysis import eda
from src.dashboard import charts as CH
from src.dashboard import logic as L

SEASONS = [config.SEASON_LABELS[i] for i in (1, 2, 3, 4)]
DAYTYPES = ["Working day", "Weekend", "Holiday"]
WEATHER_X = {"Temperature (degrees C)": "temp_c", "Humidity (%)": "hum_pct", "Wind speed (normalised x 67; unit not documented)": "windspeed_x67"}


@ui.guarded
def render():
    ui.header("Demand Analysis", "Filters apply to every chart on this page. Hourly charts use the observed hourly records (some overnight hours are absent from the source data).")
    day, hour = ui.load("day"), ui.load("hour")
    f1, f2, f3 = st.columns(3)
    years = f1.multiselect("Year", [2011, 2012], default=[2011, 2012], key="dm_year")
    daytypes = f2.multiselect("Day type", DAYTYPES, default=DAYTYPES, key="dm_daytype")
    seasons = f3.multiselect("Season", SEASONS, default=SEASONS, key="dm_season")
    d = day[day["year"].isin(years) & day["daytype"].isin(daytypes) & day["season_label"].isin(seasons)]
    h = hour[hour["year"].isin(years) & hour["daytype"].isin(daytypes) & hour["season_label"].isin(seasons)]
    if d.empty or h.empty:
        st.warning("No data matches these filters. Widen the selection.")
        return
    st.caption(f"{len(d):,} days and {len(h):,} observed hourly records selected | mean {d['cnt'].mean():,.0f} rentals per day")

    t1, t2, t3, t4, t5 = st.tabs(["Daily trend", "Hourly demand", "Monthly and seasonal", "Weather relationships", "Day type and user type"])
    with t1:
        rolling = st.checkbox("Show 7-day rolling mean", value=True, key="dm_rolling")
        ui.plot(CH.daily_demand(d, rolling), "dm_daily")
        st.caption("Drag the range slider or use the 1m/3m/6m/1y buttons to zoom. With filters applied, gaps between selected days are joined by a straight line.")
    with t2:
        ui.plot(CH.hourly_profile(eda.hourly_profile_by_daytype(h)), "dm_hourly")
        st.caption("Working days show two commuting peaks; weekends and holidays show one midday peak.")
        hw = L.hour_weekday(h)
        ui.plot(CH.heatmap(hw, "Average hourly rentals by hour and weekday", "Weekday", "Hour of day (0-23)", "Mean rentals per hour", "YlOrRd", reverse_y=True), "dm_heat")
    with t3:
        ui.plot(CH.monthly_bars(eda.monthly_profile(d)), "dm_monthly")
        s = desc.group_descriptives(d, "season_label", "cnt")
        s = s.set_index("season_label").reindex([x for x in SEASONS if x in set(s["season_label"])]).reset_index()
        ui.plot(CH.group_means(s, "season_label", "Mean daily rentals by season (95% CI; intervals assume independent days)", "Season"), "dm_season_chart")
    with t4:
        xlab = st.selectbox("Weather variable", list(WEATHER_X), key="dm_wx")
        ui.plot(CH.weather_scatter(d, WEATHER_X[xlab], xlab.split(" (")[0]), "dm_scatter")
        w = desc.group_descriptives(d, "weather_label", "cnt").sort_values("weather_label")
        ui.plot(CH.group_means(w, "weather_label", "Mean daily rentals by weather situation (95% CI)", "Weather situation (Readme codes)"), "dm_weather")
        st.caption("Weather code 3 (light snow or rain) occurs on only 21 days in the whole dataset, so its estimate is imprecise. Associations are not causal effects.")
    with t5:
        ui.table(eda.daytype_profile(d).round(2))
        prof = eda.hourly_profile_by_daytype(h)
        choice = st.selectbox("Registered vs casual rentals by hour for", [x for x in DAYTYPES if x in set(prof["daytype"])], key="dm_user")
        ui.plot(CH.user_type_hourly(prof, choice), "dm_users")
