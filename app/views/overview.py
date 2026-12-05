"""Executive Overview: three KPIs, the daily demand chart and computed headline findings."""
import streamlit as st

from app import ui
from src.dashboard import charts as CH


@ui.guarded
def render():
    ui.header("Executive Overview", "Capital Bikeshare, Washington D.C. | historical data 2011-2012 | every number on this page is computed from the saved analysis results")
    k = ui.load("metric", "kpis")
    prim = {p["kpi_id"]: p for p in k["primary"]}
    sup = {m["metric_id"]: m for m in k["supporting"]}
    p1, p2, p3 = prim["kpi_1_avg_daily_rentals"], prim["kpi_2_registered_share"], prim["kpi_3_peak_hour_demand"]
    a, b, c = st.columns(3)
    a.metric("Average daily rentals", f"{p1['value']:,.0f}", help=p1["formula"])
    b.metric("Registered rental share", f"{p2['value']:.1f}%", help=p2["formula"] + ". A share of rental transactions, not of unique customers.")
    c.metric("Peak-hour average demand", f"{p3['value']:,.0f} per hour", f"{p3['extra']['peak_hour']}:00 | {p3['extra']['n_observed_at_peak']} observed records", delta_color="off", help=p3["formula"])
    st.caption(f"Total rentals {sup['total_rentals']['value']:,} (casual {sup['total_casual']['value']:,}, registered {sup['total_registered']['value']:,}) | "
               f"average working day {sup['avg_working_daily']['value']:,.0f}, weekend day {sup['avg_weekend_daily']['value']:,.0f} | "
               f"peak {sup['peak_daily']['name'].split('(')[1].rstrip(')')}: {sup['peak_daily']['value']:,} | lowest {sup['lowest_daily']['name'].split('(')[1].rstrip(')')}: {sup['lowest_daily']['value']:,}")
    day = ui.load("day")
    rolling = st.checkbox("Show 7-day rolling mean", value=True, key="ov_rolling")
    ui.plot(CH.daily_demand(day, rolling), "ov_daily")

    st.subheader("Key findings")
    for line in ui.load("eda_findings"):
        st.markdown(f"- {line}")
    try:
        reg = ui.load("metric", "regression_metrics")
        h = reg["holdout_selected"]["all hold-out days"]
        st.markdown(f"- **Hourly regression** ({reg['selected_model']}): on the held-out September-December 2012 hours, RMSE {h['rmse']:.1f}, MAE {h['mae']:.1f}, R² {h['r2']:.2f}; "
                    f"it under-predicts by {abs(h['bias']):.0f} rentals/hour on average.")
    except ui.D.MissingArtifact:
        st.info("Regression results not available yet (python main.py train-regression).")
    try:
        fc = ui.load("metric", "forecast_metrics")
        st.markdown(f"- **Daily forecasting**: {fc['selected_model']} was selected over {fc['n_origins']} walk-forward origins (average MASE {fc['selection']['chosen_avg_mase']:.2f}).")
        rel = fc.get("reliability")
        if rel and rel.get("flag"):
            st.warning(rel["note"])
    except ui.D.MissingArtifact:
        st.info("Forecasting results not available yet (python main.py forecast).")
    st.caption(ui.PROJECTION_NOTE)
