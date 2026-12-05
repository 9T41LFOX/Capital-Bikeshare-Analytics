"""Data Quality and Limitations: dataset summary, the missing-hour investigation, assumptions and model limitations."""
import pandas as pd
import streamlit as st

from app import ui
from src.dashboard import charts as CH


@ui.guarded
def render():
    ui.header("Data Quality and Limitations", "What the data can and cannot support. Every figure is computed from the saved data-quality results.")
    q = ui.load("metric", "data_quality")
    d, h = q["datasets"]["day"], q["datasets"]["hour"]
    g, ev, rc, zf = q["gaps"], q["gap_evidence"], q["reconciliation"], q["zero_fill_sensitivity"]
    t1, t2, t3, t4 = st.tabs(["Dataset and validation", "Missing hourly records", "Assumptions and treatment", "Model limitations and risks"])
    with t1:
        ui.table(pd.DataFrame([{"file": "day.csv", "rows": d["rows"], "columns": d["columns"], "first date": d["date_min"], "last date": d["date_max"]},
                               {"file": "hour.csv", "rows": h["rows"], "columns": h["columns"], "first date": h["date_min"], "last date": h["date_max"]}]))
        st.markdown("**Validation checks**")
        for kind in ("day", "hour"):
            st.markdown(f"*{kind}.csv*")
            ui.table(pd.DataFrame(q["validation"][kind]).assign(result=lambda x: x["passed"].map({True: "PASS", False: "FAIL"}))[["name", "result", "detail"]])
        st.markdown("**Flagged values (kept, never altered)**")
        ui.table(pd.DataFrame([{"flag": k, "day.csv": q["quality_flags"]["day"][k], "hour.csv": q["quality_flags"]["hour"][k]} for k in q["quality_flags"]["hour"]]))
        with st.expander("Data classification"):
            st.markdown("Structured, tabular, secondary and publicly available data from the Capital Bikeshare system with weather from an external source; aggregated rental counts; "
                        "daily and hourly historical time series covering 2011-2012. Weather variables are normalised using the Readme divisors. Counts are rental transactions, not unique customers.")
    with t2:
        c = st.columns(4)
        c[0].metric("Absent hourly slots", f"{g['absent_slots']}", f"{g['absent_share_pct']:.1f}% of {g['expected_slots']:,}", delta_color="off")
        c[1].metric("Dates affected", f"{g['dates_with_absent_slots']}")
        c[2].metric("Runs of consecutive hours", f"{g['n_runs']}")
        c[3].metric("Extended runs (6h+)", f"{len(g['extended_runs'])}", f"{g['extended_run_share_pct']:.0f}% of absent slots", delta_color="off")
        a, b = st.columns(2)
        with a:
            ui.plot(CH.gap_by_hour(ui.load("table", "gap_by_hour")), "dq_hour")
        with b:
            ui.plot(CH.gap_timeline(ui.load("table", "gap_by_date", ("dteday",))), "dq_dates")
        st.markdown("**Extended runs of absent hours**")
        ui.table(pd.DataFrame(g["extended_runs"]))
        st.markdown("**What the evidence says about the cause**")
        st.markdown(f"- No observed hourly row has zero rentals (smallest count: {ev['min_observed_cnt_in_hourly_file']}), and hours next to a gap have a median demand of {ev['neighbour_cnt_vs_typical_median']:.2f}x the typical value.")
        st.markdown(f"- Days with at least one absent slot average {ev['mean_daily_cnt_days_with_gaps']:,.0f} rentals, against {ev['mean_daily_cnt_days_without_gaps']:,.0f} on other days.")
        circular = rc.get("daily_weather_equals_mean_of_observed_hours")
        st.markdown(f"- Daily totals match the sum of observed hourly rows on all but {rc['days_with_any_mismatch']} of {rc['days_compared']} days. "
                    + ("However, daily weather equals the mean of the *observed* hourly rows, so the daily file appears derived from the hourly file: **the match is circular and cannot prove that absent hours were zero.**" if circular else ""))
        st.warning("The documentation does not say why slots are absent: zero-rental hours not being recorded and a logging or service outage are both consistent with the data. This remains unresolved.")
        st.markdown(f"**Sensitivity of the hourly KPI:** peak hour is {zf['peak_hour_observed_only']}:00 ({zf['peak_mean_observed_only']:.1f} rentals/hour) using observed records and "
                    f"{zf['peak_hour_zero_filled']}:00 ({zf['peak_mean_zero_filled']:.1f}) if absent slots are set to zero.")
    with t3:
        st.markdown("**Treatment decisions**")
        for t in q["treatment_decisions"]:
            st.markdown(f"- {t}")
        st.markdown("**Assumptions**")
        for t in ["Weather variables are normalised; physical units use the Readme divisors (wind speed has no documented unit).",
                  "The Readme's season labels contradict the dates; labels here follow the dates (code 1 = December 21 to March 20).",
                  "Hourly models use observed hours only; the daily series is complete and is used for forecasting.",
                  "Forecasts are projections from 2011-2012 data; the dataset ends on 31 December 2012.",
                  "Planning levels are in rentals per day; no fleet, cost or revenue data exist."]:
            st.markdown(f"- {t}")
    with t4:
        st.markdown("**Model limitations**")
        try:
            reg = ui.load("metric", "regression_metrics")["holdout_selected"]["all hold-out days"]
            st.markdown(f"- Regression under-predicts recent hours by {abs(reg['bias']):.0f} rentals on average (hold-out), consistent with continuing growth the model could not anticipate; errors persist across neighbouring hours.")
        except ui.D.MissingArtifact:
            st.info("Regression metrics not available yet.")
        try:
            fc = ui.load("metric", "forecast_metrics")
            st.markdown("- Daily forecasts use no weather and have coarse accuracy; annual seasonality cannot be established from two years.")
            rel = fc.get("reliability")
            if rel and rel.get("flag"):
                st.markdown(f"- {rel['note']}")
        except ui.D.MissingArtifact:
            st.info("Forecast metrics not available yet.")
        for t in ["Sensitivity results are model-based associations, not causal weather effects; humidity results in particular are unreliable.",
                  "The business scenario backtest covers one year (2012) of unusually strong growth; buffers calibrated on one period can fail in another.",
                  "Correlation is not causation; significance tests assume independence that daily data do not satisfy, so block-bootstrap intervals accompany them."]:
            st.markdown(f"- {t}")
        st.markdown("**Risks and mitigation**")
        for t in ["Data quality: validate incoming data and monitor model error regularly (re-run the checks whenever new data arrive).",
                  "Over-reliance on model output: keep human review and independent verification before operational decisions.",
                  "Privacy: this dataset is aggregated and holds no customer identities; any future customer-level data would need access controls and privacy review.",
                  "Transparency: documentation, saved metrics and fixed selection rules make results reproducible."]:
            st.markdown(f"- {t}")
        st.markdown("**Status of saved results**")
        ui.table(ui.store.status())
