"""Statistical Analysis: descriptive statistics, correlations and hypothesis tests with interpretations."""
import pandas as pd
import streamlit as st

from app import ui
from src.dashboard import charts as CH


@ui.guarded
def render():
    ui.header("Statistical Analysis", "Descriptive statistics, correlations and hypothesis tests. Results describe associations in a 2011-2012 sample and are not causal claims.")
    t1, t2, t3, t4 = st.tabs(["Descriptive statistics", "Correlation", "Hypothesis tests", "KPI definitions"])
    with t1:
        which = st.radio("Dataset", ["Daily (day.csv)", "Hourly (observed records)"], horizontal=True, key="st_dataset")
        name = "descriptive_day" if which.startswith("Daily") else "descriptive_hour"
        cols = ["variable", "n", "mean", "mean_ci_low", "mean_ci_high", "median", "std", "variance", "cv", "min", "q1", "q3", "iqr", "max", "skewness", "excess_kurtosis"]
        ui.table(ui.load("table", name)[cols].round(3))
        c1, c2 = st.columns(2)
        with c1:
            st.markdown("**Mode of categorical variables**")
            ui.table(ui.load("table", "categorical_modes").round(2))
        with c2:
            st.markdown("**Frequency distribution of daily rentals**")
            ui.table(ui.load("table", "frequency_daily_cnt").round(1))
        day = ui.load("day")
        ui.plot(CH.histogram(day["cnt"], "Distribution of daily rentals", "Rentals per day (count)", 30), "st_hist")
    with t2:
        c1, c2 = st.columns(2)
        method = c1.radio("Method", ["Pearson", "Spearman"], horizontal=True, key="st_corr_method")
        dataset = c2.radio("Data", ["day", "hour"], horizontal=True, key="st_corr_data")
        m = ui.load("table", f"eda_correlation_{dataset}_{method.lower()}", ())
        m = m.set_index(m.columns[0])
        ui.plot(CH.heatmap(m, f"{method} correlation matrix ({dataset} data; weather variables are normalised)", "Variable", "Variable", f"{method} r", "RdBu", zmid=0, zmin=-1, zmax=1, annotate=True, fmt="{:.2f}", height=600), "st_corr")
        st.markdown("**Temperature-demand correlation by period**")
        ui.table(ui.load("table", "eda_temp_demand_correlation_by_year").round(3))
        st.caption("The pooled correlation is lower than within each year because demand grew between the two years.")
    with t3:
        res = ui.load("table", "inferential_results")
        show = res[["test_id", "method", "statistic", "p_value", "p_value_holm_across_all", "effect_size_name", "effect_size", "effect_magnitude", "reject_h0_at_0.05"]]
        ui.table(show.round(4))
        st.info("Consecutive days are strongly autocorrelated, so p-values are approximate. Each test is therefore also shown with a block-bootstrap interval; prefer those intervals.")
        details = {r["test_id"]: r for r in ui.load("metric", "inferential_results")}
        pick = st.selectbox("Show full detail for", list(details), key="st_test")
        r = details[pick]
        st.markdown(f"**Question.** {r['research_question']}")
        st.markdown(f"**H0:** {r['null_hypothesis']}  \n**H1:** {r['alternative_hypothesis']}")
        st.markdown(f"**Method.** {r['primary_method']}. {r['why_appropriate']}")
        c = st.columns(3)
        c[0].metric(r["statistic_name"], f"{r['statistic']:,.3f}")
        c[1].metric("p-value", f"{r['p_value']:.3g}")
        c[2].metric(r["effect_size_name"], f"{r['effect_size']:,.3f}", r["effect_magnitude"], delta_color="off")
        if r.get("ci"):
            st.markdown(f"**{r['ci_description']}:** [{r['ci'][0]:,.3f}, {r['ci'][1]:,.3f}]")
        st.markdown(f"**Interpretation.** {r['interpretation']}")
        st.markdown(f"**Business relevance.** {r['business_relevance']}")
        st.markdown("**Caveats**")
        for cv in r["caveats"]:
            st.markdown(f"- {cv}")
    with t4:
        for p in ui.load("metric", "kpis")["primary"]:
            with st.expander(f"{p['name']}: {p['value']:,.2f} {p['unit']}"):
                st.markdown(f"**Business definition.** {p['business_definition']}")
                st.markdown(f"**Formula.** {p['formula']}")
                st.latex(p["formula_latex"])
                st.markdown(f"**Source columns.** {', '.join(p['source_columns'])}")
                st.markdown(f"**Interpretation.** {p['interpretation']}")
