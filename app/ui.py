"""Shared Streamlit helpers: cached loading, chart/table rendering with API fallbacks, friendly messages for missing results."""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import pandas as pd  # noqa: E402
import streamlit as st  # noqa: E402

from src.dashboard import charts, data as D  # noqa: E402

store = D.Store()
PROJECTION_NOTE = ("Forecasts and projections are **model-generated from 2011-2012 historical data**. They are not verified real-time demand "
                   "(the data end on 31 December 2012).")


@st.cache_data(show_spinner=False)
def _load(kind: str, name: str, dates: tuple, stamp: float):
    kw = {"parse_dates": list(dates)} if dates else {}
    if kind == "table":
        return store.table(name, **kw)
    if kind == "result":
        return store.result(name, **kw)
    if kind == "metric":
        return store.metric(name)
    return getattr(store, kind)()


def load(kind: str, name: str = "", dates: tuple = ()):
    """Load a saved result (cached; refreshed automatically when a pipeline command re-creates the files)."""
    return _load(kind, name, tuple(dates), store.stamp())


@st.cache_resource(show_spinner=False)
def _model(stamp: float):
    return store.regression_model()


def model():
    return _model(store.stamp())


@st.cache_data(show_spinner=False)
def backtest_frame(model_name: str, stamp: float) -> pd.DataFrame:
    from src.evaluation import strategies as ST
    from src.forecasting.data import daily_series
    return ST.build_backtest_frame(store.forecast_validation(), daily_series(store.day()), model_name)


THEMES = {"dark": {"base": "dark", "primaryColor": "#4cc9f0", "backgroundColor": "#0e1117", "secondaryBackgroundColor": "#161b22", "textColor": "#e6edf3"},
          "light": {"base": "light", "primaryColor": "#1c7ed6", "backgroundColor": "#ffffff", "secondaryBackgroundColor": "#f0f2f6", "textColor": "#1f2328"}}


def set_mode(mode: str) -> None:
    """Switch the whole app (Streamlit theme options) and the chart colours between 'dark' and 'light'."""
    st.session_state["theme_mode"] = mode
    st.session_state["theme_error"] = ""
    try:
        for key, value in THEMES[mode].items():
            st._config.set_option(f"theme.{key}", value)
    except Exception as exc:  # noqa: BLE001 - never break the dashboard because theming is unavailable
        st.session_state["theme_error"] = f"{type(exc).__name__}: {exc}"
    charts.set_theme(mode)


def theme_switcher() -> None:
    """Sun and moon buttons at the top right: the sun selects light mode, the moon selects dark mode (the active one is highlighted)."""
    if "theme_mode" not in st.session_state:
        set_mode("dark")
    mode = st.session_state["theme_mode"]
    charts.set_theme(mode)
    _, sun, moon = st.columns([0.88, 0.06, 0.06])
    sun.button("\u2600\ufe0f", key="theme_light", help="Light mode", type="primary" if mode == "light" else "secondary", on_click=set_mode, args=("light",))
    moon.button("\U0001F319", key="theme_dark", help="Dark mode", type="primary" if mode == "dark" else "secondary", on_click=set_mode, args=("dark",))
    if st.session_state.get("theme_error"):
        st.caption("Theme switching is not supported by this Streamlit version. Use the menu at the top right (three dots) > Settings > Theme instead.")


def plot(spec: dict, key: str) -> None:
    fig = charts.to_figure(spec)
    try:
        st.plotly_chart(fig, width="stretch", key=key)
    except TypeError:  # older Streamlit releases
        st.plotly_chart(fig, use_container_width=True, key=key)


def table(df: pd.DataFrame, **kw) -> None:
    try:
        st.dataframe(df, width="stretch", hide_index=True, **kw)
    except TypeError:
        st.dataframe(df, use_container_width=True, hide_index=True, **kw)


def csv_download(label: str, df: pd.DataFrame, filename: str, key: str) -> None:
    st.download_button(label, df.to_csv(index=False).encode("utf-8"), file_name=filename, mime="text/csv", key=key)


def header(title: str, caption: str = "") -> None:
    st.title(title)
    if caption:
        st.caption(caption)


def guarded(render):
    """Wrap a page so a missing saved result shows which command creates it, instead of an error or invented numbers."""
    def wrapper():
        try:
            render()
        except D.MissingArtifact as exc:
            st.warning(f"Some results this page needs have not been created yet.\n\n{exc}")
            st.caption("Run the commands in the order given in README.md, then refresh this page.")
    wrapper.__name__ = render.__name__
    return wrapper
