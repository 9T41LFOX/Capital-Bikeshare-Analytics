"""Theme and layout tests that need neither Streamlit nor Plotly."""
import pytest

from src.analysis import eda
from src.dashboard import charts as CH
from src.dashboard import checks
from src.dashboard import data as D


def _lum(h: str) -> float:
    h = h.lstrip("#")
    r, g, b = [int(h[i:i + 2], 16) / 255 for i in (0, 2, 4)]
    f = lambda v: v / 12.92 if v <= 0.03928 else ((v + 0.055) / 1.055) ** 2.4
    return 0.2126 * f(r) + 0.7152 * f(g) + 0.0722 * f(b)


def _contrast(a: str, b: str) -> float:
    hi, lo = sorted([_lum(a), _lum(b)], reverse=True)
    return (hi + 0.05) / (lo + 0.05)


def test_every_palette_colour_is_readable_on_its_background():
    try:
        for mode in ("dark", "light"):
            CH.set_theme(mode)
            colours = {**CH.C, **{f"model{i}": c for i, c in enumerate(CH.MODEL_COLORS)}}
            weak = {k: round(_contrast(v, CH.BACKGROUND[mode]), 2) for k, v in colours.items() if _contrast(v, CH.BACKGROUND[mode]) < 3.0}
            assert not weak, (mode, weak)                           # WCAG: at least 3:1 for graphics
    finally:
        CH.set_theme("dark")


def test_switching_theme_changes_template_and_colours(day_clean):
    try:
        CH.set_theme("dark")
        dark = CH.daily_demand(day_clean)
        CH.set_theme("light")
        light = CH.daily_demand(day_clean)
        assert (dark["layout"]["template"], light["layout"]["template"]) == ("plotly_dark", "plotly_white")
        assert dark["data"][0]["line"]["color"] != light["data"][0]["line"]["color"] and CH.theme_mode() == "light"
        assert CH.STRAT_COLORS["B forecast-informed"] == CH.LIGHT_C["orange"] and CH.MODEL_COLORS[0] == CH.LIGHT_C["blue"]
        assert not CH.validate_spec(dark) and not CH.validate_spec(light)
    finally:
        CH.set_theme("dark")
    assert CH.theme_mode() == "dark" and CH.C["text"] == CH.DARK_C["text"]


def test_unknown_theme_is_rejected():
    with pytest.raises(ValueError):
        CH.set_theme("blue")


def test_every_chart_is_valid_in_both_themes():
    store = D.Store()
    if not store.status()["available"].all():
        pytest.skip("saved results missing; run the pipeline commands first")
    try:
        for mode in ("dark", "light"):
            CH.set_theme(mode)
            bad = {k: CH.validate_spec(v) for k, v in checks.build_all_specs(store).items() if CH.validate_spec(v)}
            assert not bad, (mode, bad)
    finally:
        CH.set_theme("dark")


# ---- header geometry: title, legend and range buttons must occupy separate rows ---------------
TITLE_H, LEGEND_H, BUTTON_H, GAP = 26, 24, 30, 4


def _header_rows(spec: dict) -> dict[str, tuple[float, float]]:
    """Pixel rows (distance from the top of the figure) taken by the title, the legend and the range buttons."""
    lay = spec["layout"]
    H, mt, mb = lay["height"], lay["margin"]["t"], lay["margin"]["b"]
    plot_h = H - mt - mb
    top = (1 - lay["title"]["y"]) * H
    rows = {"title": (top, top + TITLE_H)}
    bottom = mt - (lay["legend"]["y"] - 1) * plot_h
    rows["legend"] = (bottom - LEGEND_H, bottom)
    sel = lay.get("xaxis", {}).get("rangeselector")
    if sel:
        b = mt - (sel["y"] - 1) * plot_h
        rows["buttons"] = (b - BUTTON_H, b)
    return rows


def _assert_separate(name: str, rows: dict) -> None:
    ordered = sorted(rows.items(), key=lambda kv: kv[1][0])
    for (n1, (_, end)), (n2, (start, _)) in zip(ordered, ordered[1:]):
        assert end + GAP <= start, f"{name}: {n1} (ends {end:.0f}px) overlaps {n2} (starts {start:.0f}px)"


def test_charts_with_range_buttons_do_not_overlap_their_legend_and_title(day_clean, quick_forecast_run, quick_regression_run):
    fut = D.Store(quick_forecast_run[0]).forecast_future_selected()
    preds = D.Store(quick_regression_run[0]).regression_predictions()
    model = [c for c in preds.columns if c not in {"datetime", "dteday", "hr", "workingday", "weathersit", "actual", "in_event_window"}][0]
    charts = {"daily_demand": CH.daily_demand(day_clean), "forecast_chart": CH.forecast_chart(day_clean, fut, 30, "both", None, "m"),
              "regression_timeseries": CH.regression_timeseries(preds.head(200), [model])}
    for name, spec in charts.items():
        rows = _header_rows(spec)
        assert set(rows) == {"title", "legend", "buttons"}, name
        _assert_separate(name, rows)
        assert rows["buttons"][1] < spec["layout"]["margin"]["t"], f"{name}: buttons must sit above the plot area"
        assert spec["layout"]["xaxis"]["rangeselector"]["yanchor"] == "bottom"


def test_ordinary_charts_keep_title_and_legend_apart(day_clean, hour_clean):
    for spec in (CH.hourly_profile(eda.hourly_profile_by_daytype(hour_clean)), CH.histogram(day_clean["cnt"], "t", "Rentals")):
        _assert_separate("ordinary chart", _header_rows(spec))
