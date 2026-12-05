"""Chart specifications for the dashboard, built as plain Plotly figure dictionaries ({"data": [...], "layout": {...}}).

Keeping charts as dictionaries means their DATA can be unit-tested without Plotly; `to_figure` turns a spec into a real
plotly.graph_objects.Figure (which validates every property) on the machine that runs the dashboard.
"""
from __future__ import annotations

import json
import math
from typing import Any

import numpy as np
import pandas as pd

DARK_C = {"blue": "#4cc9f0", "orange": "#f4a261", "green": "#80ed99", "red": "#ff6b6b", "grey": "#9aa0a6", "purple": "#b388eb", "yellow": "#ffd166", "text": "#e6edf3"}
LIGHT_C = {"blue": "#1c7ed6", "orange": "#e8590c", "green": "#2b8a3e", "red": "#e03131", "grey": "#868e96", "purple": "#7048e8", "yellow": "#a67c00", "text": "#1f2328"}
DARK_EXTRA = ["#f78fb3", "#63e6be", "#a5d8ff", "#ffa94d", "#d0bfff"]
LIGHT_EXTRA = ["#d6336c", "#0b7285", "#364fc7", "#c2410c", "#5f3dc4"]
BACKGROUND = {"dark": "#0e1117", "light": "#ffffff"}
_THEME = {"mode": "dark"}
C: dict[str, str] = {}                 # the active palette (filled by set_theme)
MODEL_COLORS: list[str] = []
STRAT_COLORS: dict[str, str] = {}


def set_theme(mode: str) -> None:
    """Switch the chart palette and Plotly template between 'dark' and 'light'. Charts built afterwards use the new colours."""
    if mode not in ("dark", "light"):
        raise ValueError("mode must be 'dark' or 'light'")
    c, extra = (DARK_C, DARK_EXTRA) if mode == "dark" else (LIGHT_C, LIGHT_EXTRA)
    _THEME["mode"] = mode
    C.clear()
    C.update(c)
    MODEL_COLORS[:] = [c["blue"], c["orange"], c["green"], c["purple"], c["yellow"], c["red"], *extra]
    STRAT_COLORS.clear()
    STRAT_COLORS.update({"A1 historical weekday average": c["blue"], "A2 same month last year": c["green"], "B forecast-informed": c["orange"]})


def theme_mode() -> str:
    return _THEME["mode"]


set_theme("dark")
MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
# Charts with range buttons stack three rows above the plot, so nothing overlaps: title (top), legend, then the buttons.
LEGEND_ABOVE_SELECTOR = {"y": 1.14}
MARGIN_WITH_SELECTOR = {"t": 150}
RANGE_BUTTONS = [{"count": 1, "label": "1m", "step": "month", "stepmode": "backward"}, {"count": 3, "label": "3m", "step": "month", "stepmode": "backward"},
                 {"count": 6, "label": "6m", "step": "month", "stepmode": "backward"}, {"count": 1, "label": "1y", "step": "year", "stepmode": "backward"}, {"step": "all", "label": "All"}]
RANGE_SELECTOR = {"buttons": RANGE_BUTTONS, "x": 0, "y": 1.02, "yanchor": "bottom"}
RANGE_SELECTOR_SHORT = {**RANGE_SELECTOR, "buttons": RANGE_BUTTONS[:3] + [RANGE_BUTTONS[-1]]}


# ---- helpers ---------------------------------------------------------------------------------
def _num(a) -> list:
    arr = np.asarray(a, dtype=float)
    return [None if (isinstance(v, float) and (math.isnan(v) or math.isinf(v))) else float(v) for v in arr.tolist()]


def _day(s) -> list[str]:
    return [pd.Timestamp(v).strftime("%Y-%m-%d") for v in s]


def _ts(s) -> list[str]:
    return [pd.Timestamp(v).strftime("%Y-%m-%d %H:%M:%S") for v in s]


def _rgba(hex_color: str, alpha: float) -> str:
    h = hex_color.lstrip("#")
    return f"rgba({int(h[0:2], 16)},{int(h[2:4], 16)},{int(h[4:6], 16)},{alpha})"


def _layout(title: str, xtitle: str | None = None, ytitle: str | None = None, height: int = 520, **extra) -> dict[str, Any]:
    lay: dict[str, Any] = {"template": "plotly_dark" if _THEME["mode"] == "dark" else "plotly_white", "title": {"text": title, "y": 0.97, "yanchor": "top"}, "height": height, "paper_bgcolor": "rgba(0,0,0,0)", "plot_bgcolor": "rgba(0,0,0,0)",
                           "margin": {"l": 70, "r": 30, "t": 80, "b": 60}, "legend": {"orientation": "h", "yanchor": "bottom", "y": 1.02, "x": 0},
                           "hovermode": "x unified"}
    if xtitle is not None:
        lay["xaxis"] = {"title": {"text": xtitle}}
    if ytitle is not None:
        lay["yaxis"] = {"title": {"text": ytitle}}
    for k, v in extra.items():
        if isinstance(v, dict) and isinstance(lay.get(k), dict):
            lay[k] = {**lay[k], **v}
        else:
            lay[k] = v
    return lay


def _line(x, y, name, color, width=2, dash=None, mode="lines", hover=None, **kw) -> dict[str, Any]:
    t: dict[str, Any] = {"type": "scatter", "mode": mode, "x": x, "y": _num(y), "name": name, "line": {"color": color, "width": width}}
    if dash:
        t["line"]["dash"] = dash
    if hover:
        t["hovertemplate"] = hover
    t.update(kw)
    return t


def _band(x, lower, upper, name, color, alpha, group) -> list[dict[str, Any]]:
    up = {"type": "scatter", "mode": "lines", "x": x, "y": _num(upper), "line": {"width": 0}, "showlegend": False, "hoverinfo": "skip", "legendgroup": group}
    lo = {"type": "scatter", "mode": "lines", "x": x, "y": _num(lower), "line": {"width": 0}, "fill": "tonexty", "fillcolor": _rgba(color, alpha), "name": name,
          "legendgroup": group, "customdata": _num(upper), "hovertemplate": name + ": %{y:,.0f} to %{customdata:,.0f}<extra></extra>"}
    return [up, lo]


def _vline(x: str, label: str) -> tuple[dict, dict]:
    return ({"type": "line", "xref": "x", "yref": "paper", "x0": x, "x1": x, "y0": 0, "y1": 1, "line": {"color": C["grey"], "dash": "dot", "width": 1}},
            {"x": x, "y": 1, "xref": "x", "yref": "paper", "text": label, "showarrow": False, "xanchor": "left", "yanchor": "top", "font": {"color": C["grey"]}})


def spec(data: list[dict], layout: dict) -> dict[str, Any]:
    return {"data": data, "layout": layout}


def to_figure(s: dict[str, Any]):
    """Build a real Plotly figure (validates all properties). Requires plotly, imported lazily."""
    import plotly.graph_objects as go
    return go.Figure(s)


# ---- demand analysis -------------------------------------------------------------------------
def daily_demand(day: pd.DataFrame, rolling: bool = True, height: int = 620) -> dict:
    d = day.sort_values("dteday")
    x = _day(d["dteday"])
    data = [_line(x, d["cnt"], "Daily rentals", C["blue"], 1.2, hover="%{y:,.0f} rentals<extra>Daily</extra>")]
    if rolling:
        data.append(_line(x, d["cnt"].rolling(7, center=True).mean(), "7-day rolling mean", C["orange"], 2.5, hover="%{y:,.0f}<extra>7-day mean</extra>"))
    return spec(data, _layout("Daily bike rentals", "Date", "Rentals per day (count)", height, xaxis={"type": "date", "rangeslider": {"visible": True}, "rangeselector": RANGE_SELECTOR}, legend=LEGEND_ABOVE_SELECTOR, margin=MARGIN_WITH_SELECTOR))


def hourly_profile(prof: pd.DataFrame, height: int = 520) -> dict:
    data = []
    for i, (name, g) in enumerate(prof.groupby("daytype")):
        data.append(_line(g["hr"].tolist(), g["mean_cnt"], str(name), MODEL_COLORS[i], 2.5, mode="lines+markers", hover="%{y:,.0f} rentals/hour<extra>" + str(name) + "</extra>"))
    return spec(data, _layout("Average rentals by hour of day and day type", "Hour of day (0-23)", "Mean rentals per observed hour (count)", height, xaxis={"dtick": 2}))


def monthly_bars(monthly: pd.DataFrame, height: int = 480) -> dict:
    data = []
    for i, (year, g) in enumerate(monthly.groupby("year")):
        g = g.sort_values("mnth")
        data.append({"type": "bar", "x": [MONTHS[m - 1] for m in g["mnth"]], "y": _num(g["mean_daily_cnt"]), "name": str(year), "marker": {"color": MODEL_COLORS[i]},
                     "hovertemplate": "%{x} " + str(year) + ": %{y:,.0f} rentals/day<extra></extra>"})
    return spec(data, _layout("Average daily rentals by month and year", "Month", "Mean rentals per day (count)", height, barmode="group", hovermode="closest"))


def group_means(g: pd.DataFrame, label_col: str, title: str, xtitle: str, height: int = 480) -> dict:
    """Bar of group means with 95% CI error bars. g needs: label_col, n, mean, ci_low, ci_high."""
    labels = [f"{a} (n={int(n)})" for a, n in zip(g[label_col], g["n"])]
    err = (g["ci_high"] - g["mean"]).to_numpy()
    return spec([{"type": "bar", "x": labels, "y": _num(g["mean"]), "marker": {"color": C["blue"]}, "name": "Mean daily rentals",
                  "error_y": {"type": "data", "array": _num(err), "visible": True, "color": C["text"]}, "hovertemplate": "%{x}: %{y:,.0f} rentals/day<extra></extra>"}],
                _layout(title, xtitle, "Mean rentals per day, 95% CI (count)", height, hovermode="closest"))


def heatmap(m: pd.DataFrame, title: str, xtitle: str, ytitle: str, ztitle: str, colorscale: str = "YlOrRd", zmid: float | None = None, zmin: float | None = None,
            zmax: float | None = None, annotate: bool = False, fmt: str = "{:.0f}", height: int = 560, reverse_y: bool = False) -> dict:
    z = [_num(r) for r in m.to_numpy()]
    tr: dict[str, Any] = {"type": "heatmap", "z": z, "x": [str(c) for c in m.columns], "y": [str(i) for i in m.index], "colorscale": colorscale,
                          "colorbar": {"title": {"text": ztitle}}, "hovertemplate": "%{y} / %{x}: %{z:,.1f}<extra></extra>"}
    if zmid is not None:
        tr["zmid"] = zmid
    if zmin is not None:
        tr["zmin"] = zmin
    if zmax is not None:
        tr["zmax"] = zmax
    if annotate:
        tr["text"] = [[("" if v is None else fmt.format(v)) for v in row] for row in z]
        tr["texttemplate"] = "%{text}"
    lay = _layout(title, xtitle, ytitle, height, hovermode="closest")
    if reverse_y:
        lay["yaxis"]["autorange"] = "reversed"
    return spec([tr], lay)


def histogram(values, title: str, xtitle: str, bins: int = 30, height: int = 440) -> dict:
    return spec([{"type": "histogram", "x": _num(values), "nbinsx": bins, "marker": {"color": C["blue"]}, "name": xtitle}], _layout(title, xtitle, "Count", height, hovermode="closest"))


def user_type_hourly(prof: pd.DataFrame, daytype: str, height: int = 460) -> dict:
    g = prof[prof["daytype"] == daytype].sort_values("hr")
    return spec([_line(g["hr"].tolist(), g["mean_registered"], "Registered", C["blue"], 2.5, mode="lines+markers"), _line(g["hr"].tolist(), g["mean_casual"], "Casual", C["orange"], 2.5, mode="lines+markers")],
                _layout(f"Registered vs casual rentals by hour: {daytype}", "Hour of day (0-23)", "Mean rentals per observed hour (count)", height, xaxis={"dtick": 2}))


def gap_by_hour(gap: pd.DataFrame, height: int = 420) -> dict:
    return spec([{"type": "bar", "x": gap["hr"].tolist(), "y": _num(gap["n_absent"]), "marker": {"color": C["red"]}, "name": "Absent slots"}],
                _layout("Absent hourly slots by hour of day", "Hour of day (0-23)", "Absent slots (count, 2011-2012 total)", height, hovermode="closest", xaxis={"dtick": 2}))


def gap_timeline(gap_dates: pd.DataFrame, height: int = 420) -> dict:
    return spec([{"type": "bar", "x": _day(gap_dates["dteday"]), "y": _num(gap_dates["n_absent"]), "marker": {"color": C["red"]}, "name": "Absent slots on that date",
                  "hovertemplate": "%{x}: %{y} absent hours<extra></extra>"}], _layout("Absent hourly slots per date", "Date", "Absent slots on that date (count)", height, hovermode="closest"))


def weather_scatter(d: pd.DataFrame, xcol: str, xtitle: str, height: int = 520) -> dict:
    data = []
    for i, (year, g) in enumerate(d.groupby("year")):
        data.append({"type": "scatter", "mode": "markers", "x": _num(g[xcol]), "y": _num(g["cnt"]), "name": str(year), "marker": {"size": 6, "color": MODEL_COLORS[i], "opacity": 0.6},
                     "text": _day(g["dteday"]), "hovertemplate": "%{text}<br>" + xtitle + ": %{x:.1f}<br>%{y:,.0f} rentals<extra>" + str(year) + "</extra>"})
    return spec(data, _layout(f"Daily rentals versus {xtitle.lower()}", xtitle, "Rentals per day (count)", height, hovermode="closest"))


def model_rmse_bars(holdout: pd.DataFrame, height: int = 440) -> dict:
    d = holdout.sort_values("rmse", ascending=False)
    return spec([{"type": "bar", "orientation": "h", "y": d["model"].tolist(), "x": _num(d["rmse"]), "marker": {"color": [C["grey"] if b else C["blue"] for b in d["baseline"]]},
                  "hovertemplate": "%{y}: RMSE %{x:,.1f}<extra></extra>", "name": "Hold-out RMSE"}],
                _layout("Hold-out error by model (RMSE; grey = simple baselines)", "RMSE (rentals per hour)", "", height, hovermode="closest", margin={"l": 300}))


# ---- forecasting -----------------------------------------------------------------------------
def forecast_chart(hist: pd.DataFrame, future: pd.DataFrame, horizon: int, interval: str = "calibrated", others: pd.DataFrame | None = None,
                   chosen: str = "selected model", history_days: int | None = 120, height: int = 700) -> dict:
    """Historical actuals + projection. interval in {'calibrated','model','both','none'}. Others: wide frame (date,h,<model>...)."""
    f = future[future["h"] <= horizon]
    h = hist.sort_values("dteday")
    if history_days:
        h = h.tail(history_days)
    hx, fx = _day(h["dteday"]), _day(f["date"])
    data: list[dict] = [_line(hx, h["cnt"], "Historical actual", C["text"], 1.8, hover="%{y:,.0f} rentals<extra>Actual</extra>")]
    if others is not None:
        o = others[others["h"] <= horizon]
        for i, col in enumerate([c for c in o.columns if c not in ("date", "h", chosen)]):
            data.append(_line(fx, o[col], col, C["grey"], 1, dash="dot", opacity=0.55, hover="%{y:,.0f}<extra>" + col + "</extra>", legendgroup="others", showlegend=(i == 0), visible=True))
            if i == 0:
                data[-1]["name"] = "Other models (spread)"
    if interval in ("calibrated", "both") and "calibrated_lower95" in f:
        data += _band(fx, f["calibrated_lower95"], f["calibrated_upper95"], "Calibrated 95% band", C["orange"], 0.15, "cal95")
        data += _band(fx, f["calibrated_lower80"], f["calibrated_upper80"], "Calibrated 80% band", C["orange"], 0.30, "cal80")
    if interval in ("model", "both") and "model_lower95" in f and f["model_lower95"].notna().all():
        data.append(_line(fx, f["model_lower95"], "Model-based 95% interval", C["blue"], 1.2, dash="dash", legendgroup="mb95", hover="%{y:,.0f}<extra>model 95% low</extra>"))
        data.append(_line(fx, f["model_upper95"], "Model-based 95% (upper)", C["blue"], 1.2, dash="dash", legendgroup="mb95", showlegend=False, hover="%{y:,.0f}<extra>model 95% high</extra>"))
    data.append(_line(fx, f["forecast"], f"Projection: {chosen}", C["orange"], 3, mode="lines+markers", marker={"size": 6}, hover="%{y:,.0f} rentals<extra>Projection</extra>"))
    shape, ann = _vline(hx[-1], "projection starts")
    x_range = [hx[max(0, len(hx) - 90)], fx[-1]]
    return spec(data, _layout(f"Historical demand and {horizon}-day projection (model-generated, from 2011-2012 data; not real-time demand)", "Date", "Rentals per day (count)", height,
                              xaxis={"type": "date", "range": x_range, "rangeslider": {"visible": True}, "rangeselector": RANGE_SELECTOR}, legend=LEGEND_ABOVE_SELECTOR, margin=MARGIN_WITH_SELECTOR, shapes=[shape], annotations=[ann]))


def validation_chart(window: pd.DataFrame, models: list[str], height: int = 520) -> dict:
    first = window[window["model"] == models[0]].sort_values("h")
    data = [_line(_day(first["date"]), first["actual"], "Actual", C["text"], 2.5, hover="%{y:,.0f}<extra>Actual</extra>")]
    for i, m in enumerate(models):
        g = window[window["model"] == m].sort_values("h")
        data.append(_line(_day(g["date"]), g["forecast"], m, MODEL_COLORS[i % len(MODEL_COLORS)], 2, hover="%{y:,.0f}<extra>" + m + "</extra>"))
    g0 = window[window["model"] == models[0]].sort_values("h")
    if g0["lower95"].notna().all():
        data += _band(_day(g0["date"]), g0["lower95"], g0["upper95"], f"{models[0]}: model 95% interval", MODEL_COLORS[0], 0.15, "val95")
    return spec(data, _layout("Validation: forecasts made from earlier data only, versus what actually happened", "Date", "Rentals per day (count)", height))


def forecast_model_bars(metrics: pd.DataFrame, height: int = 560) -> dict:
    order = metrics.groupby("model")["mase"].mean().sort_values(ascending=False).index.tolist()
    data = []
    for i, hz in enumerate(sorted(metrics["horizon"].unique())):
        g = metrics[metrics["horizon"] == hz].set_index("model").reindex(order)
        data.append({"type": "bar", "orientation": "h", "y": order, "x": _num(g["mase"]), "name": f"{hz}-day horizon", "marker": {"color": MODEL_COLORS[i]},
                     "hovertemplate": "%{y}: MASE %{x:.3f}<extra>" + f"{hz}-day" + "</extra>"})
    return spec(data, _layout("Walk-forward forecast error by model and horizon (MASE, lower is better)", "Mean absolute scaled error (MASE)", "", height, barmode="group", hovermode="closest",
                              margin={"l": 280}))


def error_by_step(steps: pd.DataFrame, chosen: str, height: int = 460) -> dict:
    data = []
    for i, (m, g) in enumerate(steps.groupby("model", sort=False)):
        g = g.sort_values("h")
        data.append(_line(g["h"].tolist(), g["mae"], m + (" (selected)" if m == chosen else ""), MODEL_COLORS[i % len(MODEL_COLORS)], 3 if m == chosen else 1.2))
    return spec(data, _layout("Forecast error grows with the horizon", "Days ahead (h)", "Mean absolute error (rentals per day)", height))


# ---- regression ------------------------------------------------------------------------------
def regression_scatter(preds: pd.DataFrame, model: str, height: int = 600) -> dict:
    y, p = preds["actual"].to_numpy(float), preds[model].to_numpy(float)
    lim = float(max(y.max(), p.max()) * 1.03)
    return spec([{"type": "scatter", "mode": "markers", "x": _num(p), "y": _num(y), "name": "Hold-out hours", "marker": {"size": 5, "color": C["blue"], "opacity": 0.35},
                  "text": _ts(preds["datetime"]), "hovertemplate": "%{text}<br>predicted %{x:,.0f}, actual %{y:,.0f}<extra></extra>"},
                 _line([0, lim], [0, lim], "Perfect prediction", C["red"], 1.5, dash="dash")],
                _layout(f"Hold-out: actual vs predicted rentals per hour ({model})", "Predicted rentals per hour", "Actual rentals per hour", height, hovermode="closest",
                        xaxis={"range": [0, lim]}, yaxis={"range": [0, lim]}))


def regression_timeseries(preds: pd.DataFrame, models: list[str], height: int = 580) -> dict:
    p = preds.sort_values("datetime")
    x = _ts(p["datetime"])
    data = [_line(x, p["actual"], "Actual", C["text"], 1.8)] + [_line(x, p[m], m, MODEL_COLORS[i % len(MODEL_COLORS)], 1.4) for i, m in enumerate(models)]
    return spec(data, _layout("Hold-out: hourly actual vs predicted rentals", "Date and hour", "Rentals per hour (count)", height,
                              xaxis={"type": "date", "rangeslider": {"visible": True}, "rangeselector": RANGE_SELECTOR_SHORT}, legend=LEGEND_ABOVE_SELECTOR, margin=MARGIN_WITH_SELECTOR))


def residual_hist(resid, height: int = 440) -> dict:
    return histogram(resid, "Residual distribution (actual - predicted)", "Residual (rentals per hour)", 60, height)


def residual_vs_pred(pred, resid, height: int = 440) -> dict:
    return spec([{"type": "scatter", "mode": "markers", "x": _num(pred), "y": _num(resid), "marker": {"size": 4, "color": C["blue"], "opacity": 0.3}, "name": "Hours"},
                 _line([0, float(np.nanmax(pred))], [0, 0], "Zero error", C["red"], 1.2)],
                _layout("Residuals grow with predicted demand", "Predicted rentals per hour", "Residual = actual - predicted (rentals per hour)", height, hovermode="closest"))


def error_by_hour(by_hour: pd.DataFrame, height: int = 440) -> dict:
    return spec([{"type": "bar", "x": by_hour["hr"].tolist(), "y": _num(by_hour["mae"]), "name": "Selected model MAE", "marker": {"color": C["blue"]}},
                 {"type": "bar", "x": by_hour["hr"].tolist(), "y": _num(by_hour["baseline_mae"]), "name": "Baseline MAE", "marker": {"color": C["grey"]}}],
                _layout("Mean absolute error by hour of day", "Hour of day (0-23)", "MAE (rentals per hour)", height, barmode="group", hovermode="x", xaxis={"dtick": 2}))


def importance_bar(imp: pd.DataFrame, height: int = 460) -> dict:
    d = imp.sort_values("rmse_increase")
    colors = [C["red"] if str(m).startswith("ablation") else C["blue"] for m in d["method"]]
    return spec([{"type": "bar", "orientation": "h", "y": d["feature"].tolist(), "x": _num(d["rmse_increase"]), "marker": {"color": colors}, "name": "Increase in RMSE",
                  "hovertemplate": "%{y}: +%{x:,.1f} RMSE<extra></extra>"}],
                _layout("Feature importance: increase in hold-out RMSE (red = measured by removing the feature)", "Increase in RMSE (rentals per hour)", "", height, hovermode="closest"))


def prediction_profile(profile: pd.DataFrame, hour: int, height: int = 420) -> dict:
    sel = profile[profile["hr"] == hour]
    return spec([_line(profile["hr"].tolist(), profile["predicted"], "Predicted rentals", C["blue"], 2.5, mode="lines+markers"),
                 {"type": "scatter", "mode": "markers", "x": sel["hr"].tolist(), "y": _num(sel["predicted"]), "name": "Selected hour", "marker": {"size": 14, "color": C["orange"]}}],
                _layout("Predicted rentals across the day under the chosen conditions", "Hour of day (0-23)", "Predicted rentals per hour", height, xaxis={"dtick": 2}))


def effects_bar(expl: pd.DataFrame, height: int = 400) -> dict:
    d = expl.iloc[::-1]
    return spec([{"type": "bar", "orientation": "h", "y": d["input"].tolist(), "x": _num(d["effect of your choice"]), "name": "Effect on prediction",
                  "marker": {"color": [C["green"] if v >= 0 else C["red"] for v in d["effect of your choice"]]},
                  "hovertemplate": "%{y}: %{x:+,.0f} rentals/hour vs reference<extra></extra>"}],
                _layout("How each input moves the prediction relative to a neutral reference", "Change in predicted rentals per hour", "", height, hovermode="closest"))


# ---- sensitivity -----------------------------------------------------------------------------
def scenario_bars(scen: pd.DataFrame, season_name: str, height: int = 560) -> dict:
    d = scen[(scen["season_name"] == season_name) & (scen["group"] != "baseline")].iloc[::-1]
    lo, hi = d["pct_min_across_models"].to_numpy(), d["pct_max_across_models"].to_numpy()
    x = d["pct_change"].to_numpy()
    return spec([{"type": "bar", "orientation": "h", "y": d["scenario"].tolist(), "x": _num(x), "marker": {"color": [C["red"] if v < 0 else C["green"] for v in x]}, "name": "Main model",
                  "error_x": {"type": "data", "symmetric": False, "array": _num(hi - x), "arrayminus": _num(x - lo), "visible": True, "color": C["text"]},
                  "hovertemplate": "%{y}: %{x:+.1f}%<extra>main model</extra>"}],
                _layout(f"{season_name} working day: change in model-implied daily demand (whiskers = range across 3 model families)", "Change in daily demand (%)", "", height, hovermode="closest", margin={"l": 270}))


def whatif_hourly(hourly: pd.DataFrame, height: int = 440) -> dict:
    return spec([_line(hourly["hr"].tolist(), hourly["baseline"], "Baseline day", C["grey"], 2.5, mode="lines+markers"),
                 _line(hourly["hr"].tolist(), hourly["scenario"], "Modified scenario", C["orange"], 2.5, mode="lines+markers")],
                _layout("Predicted rentals across the day: baseline versus modified weather", "Hour of day (0-23)", "Predicted rentals per hour", height, xaxis={"dtick": 2}))


def response_curves(curves: pd.DataFrame, season_name: str, height: int = 480) -> dict:
    names = {1: "1 clear", 2: "2 mist/cloudy", 3: "3 light snow/rain"}
    d = curves[curves["season_name"] == season_name]
    return spec([_line(g.sort_values("mean_temp_c")["mean_temp_c"].tolist(), g.sort_values("mean_temp_c")["daily"], names[int(code)], MODEL_COLORS[int(code) - 1], 2.5)
                 for code, g in d.groupby("weather_code")],
                _layout(f"{season_name} working day: demand versus temperature, other inputs at baseline", "Mean daily temperature after shift (degrees C)", "Model-implied rentals per day", height))


# ---- business scenarios ----------------------------------------------------------------------
# STRAT_COLORS is filled by set_theme() above


def tradeoff(curve: pd.DataFrame, y: str = "mean_excess", height: int = 520) -> dict:
    ylab = {"mean_excess": "Mean excess: readiness above actual demand (rentals per day)", "mean_shortfall": "Mean shortfall: unmet demand (rentals per day)"}[y]
    data = [_line((g["coverage"] * 100).tolist(), g[y], name, STRAT_COLORS[name], 2.5, hover="coverage %{x:.0f}%: %{y:,.0f}<extra>" + name + "</extra>") for name, g in curve.groupby("strategy", sort=False)]
    return spec(data, _layout("Strategy trade-off at equal coverage (lower is better)", "Days whose demand was fully covered (%)", ylab, height, hovermode="closest"))


def required_buffer_bars(required: pd.DataFrame, height: int = 480) -> dict:
    data = []
    for name, g in required.groupby("strategy", sort=False):
        g = g.sort_values("target_coverage")
        data.append({"type": "bar", "x": [f"{int(t * 100)}% of days" for t in g["target_coverage"]], "y": _num(g["mean_excess"]), "name": name, "marker": {"color": STRAT_COLORS[name]},
                     "text": [("not reachable" if np.isnan(v) else f"+{b:.0%}") for v, b in zip(g["mean_excess"], g["buffer_needed"])], "textposition": "outside",
                     "hovertemplate": "%{x}: mean excess %{y:,.0f}<extra>" + name + "</extra>"})
    return spec(data, _layout("Over-preparation needed to reach each coverage target (labels = buffer used)", "Coverage target", "Mean excess (rentals per day)", height, barmode="group", hovermode="closest"))


def backtest_window(frame: pd.DataFrame, origin_index: int, buffers: dict[str, float], height: int = 480) -> dict:
    g = frame[frame["origin_index"] == origin_index].sort_values("h")
    x = _day(g["date"])
    data = [_line(x, g["actual"], "Actual demand", C["text"], 2.5)]
    for name, col in (("A1 historical weekday average", "plan_A1"), ("A2 same month last year", "plan_A2"), ("B forecast-informed", "plan_B")):
        b = buffers.get(name, 0.0)
        data.append(_line(x, g[col] * (1 + b), name + (f" (+{b:.0%})" if b else ""), STRAT_COLORS[name], 2, dash=None if col == "plan_B" else "dash"))
    return spec(data, _layout("One backtest window: plans versus actual demand", "Date", "Rentals per day", height))


# ---- validation of specs (used by tests and dashboard-check) -------------------------------------
TRACE_TYPES = {"scatter", "bar", "heatmap", "histogram"}


def validate_spec(s: dict) -> list[str]:
    """Structural and data-integrity problems of a chart spec (empty list = fine). Plotly's own schema check happens in to_figure."""
    problems: list[str] = []
    if not isinstance(s, dict) or "data" not in s or "layout" not in s:
        return ["spec must be a dict with 'data' and 'layout'"]
    if not s["data"]:
        problems.append("no traces")
    for i, t in enumerate(s["data"]):
        kind = t.get("type")
        if kind not in TRACE_TYPES:
            problems.append(f"trace {i}: unsupported type {kind!r}")
            continue
        if kind in ("scatter", "bar"):
            x, y = t.get("x"), t.get("y")
            if x is None or y is None or len(x) != len(y):
                problems.append(f"trace {i} ({t.get('name')}): x/y missing or different lengths")
            for key in ("x", "y"):
                for v in t.get(key, []):
                    if isinstance(v, float) and (math.isnan(v) or math.isinf(v)):
                        problems.append(f"trace {i}: NaN/inf in {key} (use null)")
                        break
        if kind == "heatmap":
            z = t.get("z", [])
            if not z or len(z) != len(t.get("y", [])) or any(len(r) != len(t.get("x", [])) for r in z):
                problems.append(f"trace {i}: heatmap z does not match x/y")
    lay = s["layout"]
    if not lay.get("title", {}).get("text"):
        problems.append("missing title")
    for ax in ("xaxis", "yaxis"):
        if ax not in lay or "title" not in lay[ax] or lay[ax]["title"].get("text") is None:
            problems.append(f"missing {ax} title")
    try:
        json.dumps(s, allow_nan=False)
    except (TypeError, ValueError) as exc:
        problems.append(f"not JSON-serialisable: {exc}")
    return problems
