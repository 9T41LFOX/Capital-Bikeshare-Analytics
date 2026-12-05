"""Time-Series Forecasting: the large interactive projection chart, summary metrics, model comparison and validation."""
import pandas as pd
import streamlit as st

from app import ui
from src.dashboard import charts as CH
from src.dashboard import logic as L

INTERVALS = {"Backtest-calibrated bands": "calibrated", "Model-based intervals": "model", "Both": "both", "No intervals": "none"}


@ui.guarded
def render():
    ui.header("Time-Series Forecasting", "Daily rentals: historical actuals and a model-generated projection from the end of the 2011-2012 data.")
    info, fut, fa, day = ui.load("metric", "forecast_metrics"), ui.load("forecast_future_selected"), ui.load("forecast_future_all"), ui.load("day")
    chosen = info["selected_model"]
    st.info(ui.PROJECTION_NOTE)
    rel = info.get("reliability")
    if rel and rel.get("flag"):
        st.warning(f"**Reliability warning.** {rel['note']} Treat the projection as a lower bound for the level of demand.")

    c = st.columns([1.1, 1.6, 1, 1.4])
    horizon = c[0].radio("Forecast horizon (days)", list(L.HORIZONS), index=2, horizontal=True, key="fc_horizon")
    interval = INTERVALS[c[1].radio("Prediction interval", list(INTERVALS), index=0, horizontal=True, key="fc_interval")]
    hist = c[2].selectbox("History shown (days)", [60, 120, 365, "All"], index=1, key="fc_hist")
    other_models = [m for m in fa.columns if m not in ("date", "h", chosen)]
    overlay = c[3].multiselect("Overlay other models", other_models, default=other_models, key="fc_overlay")
    others = fa[["date", "h"] + overlay] if overlay else None
    ui.plot(CH.forecast_chart(day, fut, horizon, interval, others, chosen, None if hist == "All" else int(hist)), "fc_main")

    s = L.forecast_summary(fut, horizon)
    m = st.columns(6)
    m[0].metric("Expected average daily rentals", f"{s['mean_daily']:,.0f}")
    m[1].metric(f"Expected total ({horizon} days)", f"{s['total']:,.0f}")
    m[2].metric("Maximum predicted day", f"{s['max_daily']:,.0f}")
    m[3].metric("Minimum predicted day", f"{s['min_daily']:,.0f}")
    m[4].metric("Peak forecast date", s["peak_date"])
    if "calibrated_80_halfwidth_pct" in s:
        m[5].metric("Uncertainty (80% band)", f"±{s['calibrated_80_halfwidth_pct']:.0f}%", f"{s['calibrated_80_lower_mean']:,.0f} to {s['calibrated_80_upper_mean']:,.0f}", delta_color="off")
    else:
        m[5].metric("Uncertainty (80% band)", "not available")
    st.caption(f"Projection {s['first_date']} to {s['last_date']} from {chosen}. The 7 and 14-day views are the first days of the same 30-day run. Uncertainty is the average half-width of the backtest-calibrated 80% band relative to the mean forecast.")

    t1, t2, t3, t4, t5 = st.tabs(["Forecast table and download", "Model comparison", "Validation: actual vs predicted", "Uncertainty", "Post-holiday stress test"])
    with t1:
        export = L.forecast_export(fut, horizon)
        ui.table(export)
        ui.csv_download("Download this forecast (CSV)", export, f"bikeshare_projection_{horizon}d.csv", "fc_dl")
        dates = [str(d.date()) for d in L.horizon_slice(fut, horizon)["date"]]
        pick = st.selectbox("Explore one forecast date", dates, key="fc_date")
        row = L.date_row(fut, pick)
        st.markdown(f"**{pick}** (day {int(row['h'])} ahead): projection **{row['forecast']:,.0f}** rentals; calibrated 80% band {row['calibrated_lower80']:,.0f} to {row['calibrated_upper80']:,.0f}; 95% band {row['calibrated_lower95']:,.0f} to {row['calibrated_upper95']:,.0f}.")
        same_day = fa[fa["date"] == pd.Timestamp(pick)].drop(columns=["date", "h"]).T.reset_index()
        same_day.columns = ["model", "projected rentals"]
        ui.table(same_day.round(0))
        st.markdown("**Mean projection by model over this horizon**")
        ui.table(L.projection_spread(fa, horizon).round(0))
    with t2:
        sel = info["selection"]
        st.markdown(f"**Selected: {chosen}.** Rule fixed in advance: {sel['rule']}. Best average MASE: {sel['best_model']} ({sel['best_avg_mase']:.3f}); eligible within the tolerance: {', '.join(e['model'] for e in sel['eligible'])}.")
        ui.plot(CH.forecast_model_bars(ui.load("result", "forecast_metrics")), "fc_bars")
        ui.table(ui.load("result", "forecast_model_summary")[["model", "family", "avg_mase", "avg_mae", "avg_rmse", "completeness"]].round(3))
        mt = ui.load("result", "forecast_metrics")
        hz = st.radio("Metrics for horizon (days)", [7, 14, 30], index=2, horizontal=True, key="fc_metric_h")
        ui.table(mt[mt["horizon"] == hz][["model", "mae", "rmse", "mase", "smape", "bias", "n_origins"]].round(3))
        st.caption("MASE below 1 would beat the in-sample seasonal naive forecast; all models are above 1, so daily demand without weather is hard to forecast precisely. Differences between the top models are small.")
    with t3:
        fc = ui.load("forecast_validation")
        origins = fc.groupby("origin_index")["train_end"].first().sort_index()
        labels = {int(i): f"made after {t:%d %b %Y}" for i, t in origins.items()}
        origin = st.selectbox("Forecast origin", list(labels), index=len(labels) // 2, format_func=lambda i: labels[i], key="fc_origin")
        all_models = sorted(fc["model"].unique())
        default = [m for m in (chosen, "Seasonal naive (same weekday last week)") if m in all_models]
        models = st.multiselect("Models", all_models, default=default, key="fc_val_models") or default
        ui.plot(CH.validation_chart(L.validation_window(fc, int(origin), models), models), "fc_val")
        st.caption("Each forecast was produced using only data before its origin, then compared with what actually happened. These are validation forecasts, not the future projection.")
        mt = ui.load("result", "forecast_metrics")
        ui.table(mt[mt["model"].isin(models)][["model", "horizon", "mae", "rmse", "mase", "smape", "bias"]].round(3))
    with t4:
        mt = ui.load("result", "forecast_metrics")
        cm = mt[mt["model"] == chosen][["horizon", "mae", "smape", "coverage80", "coverage95", "width80", "width95"]]
        ui.table(cm.round(3))
        chk = info.get("calibration_check")
        if chk:
            st.markdown(f"**Honest check of the calibrated bands:** calibrated on the first {chk['calibrated_on_origins']} origins, tested on the later {chk['evaluated_on_origins']}: "
                        f"the 80% band covered {chk['calibrated_coverage80']:.0%} and the 95% band {chk['calibrated_coverage95']:.0%} of days.")
        st.caption("Coverage is the share of actual days inside the interval (nominal 80% and 95%). Errors are autocorrelated and demand was growing, so neither interval type is a guarantee.")
        ui.plot(CH.error_by_step(ui.load("result", "forecast_error_by_step"), chosen), "fc_steps")
    with t5:
        st.markdown("A single-case supplementary check, **not used for model selection**: forecasts made from data through 31 December 2011 for the following 30 days, compared with what happened.")
        ui.table(ui.load("forecast_stress").round(1))
        st.caption("This illustrates that level-based models carry the holiday-period slump into the following weeks. With one case it is a failure mode, not a statistical result.")
