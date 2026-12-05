"""Streamlit entry point. Run from the project root:  python -m streamlit run app/dashboard.py"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import streamlit as st  # noqa: E402

st.set_page_config(page_title="Capital Bikeshare Analytics", layout="wide", initial_sidebar_state="expanded")

from app import ui  # noqa: E402
from app.views import demand, forecasting, overview, quality, regression, scenarios, sensitivity, statistics  # noqa: E402

PAGES = [("Executive Overview", overview, "overview"), ("Demand Analysis", demand, "demand"), ("Statistical Analysis", statistics, "statistics"),
         ("Regression Analysis", regression, "regression"), ("Time-Series Forecasting", forecasting, "forecasting"), ("Sensitivity Analysis", sensitivity, "sensitivity"),
         ("Business Scenarios", scenarios, "scenarios"), ("Data Quality and Limitations", quality, "quality")]

with st.sidebar:
    st.markdown("### Capital Bikeshare Analytics")
    st.caption("Demand analysis, forecasting and decision support. Historical data: Washington D.C., 2011-2012.")
    status = ui.store.status()
    missing = int((~status["available"]).sum())
    st.caption("All saved results found." if not missing else f"{missing} saved result(s) missing; see the Data Quality page.")

ui.theme_switcher()

st.navigation([st.Page(mod.render, title=title, url_path=url, default=(i == 0)) for i, (title, mod, url) in enumerate(PAGES)]).run()
