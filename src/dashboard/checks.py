"""Dashboard self-checks: build every chart from the saved results, validate it, and (where installed) run each page under Streamlit's AppTest."""
from __future__ import annotations

from pathlib import Path

import pandas as pd

from src.analysis import descriptive as desc
from src.analysis import eda
from src.dashboard import charts as CH
from src.dashboard import logic as L
from src.dashboard.data import Store

PAGE_MODULES = ["overview", "demand", "statistics", "regression", "forecasting", "sensitivity", "scenarios", "quality"]


def build_all_specs(store: Store) -> dict[str, dict]:
    """One instance of every chart type, built from the saved results (raises MissingArtifact if something has not been created)."""
    from src.evaluation import strategies as ST
    from src.forecasting.data import daily_series
    day, hour = store.day(), store.hour()
    fut, fa, fc = store.forecast_future_selected(), store.forecast_future_all(), store.forecast_validation()
    info, preds = store.metric("forecast_metrics"), store.regression_predictions()
    chosen, reg = info["selected_model"], store.metric("regression_metrics")["selected_model"]
    model, ranges = store.regression_model(), store.regression_ranges()
    frame = ST.build_backtest_frame(fc, daily_series(day), chosen)
    view = L.strategy_view(frame, 0.8)
    hp = eda.hourly_profile_by_daytype(hour)
    origin = int(fc["origin_index"].unique()[len(fc["origin_index"].unique()) // 2])
    val_models = [chosen] if chosen in set(fc["model"]) else [fc["model"].iloc[0]]
    grid = store.table("sensitivity_grid_temp_weather").query("season_name == 'Summer'").pivot(index="dtemp_c", columns="weather_code", values="pct_change")
    return {
        "daily_demand": CH.daily_demand(day), "hourly_profile": CH.hourly_profile(hp), "monthly_bars": CH.monthly_bars(eda.monthly_profile(day)),
        "group_means": CH.group_means(desc.group_descriptives(day, "season_label", "cnt"), "season_label", "Season", "Season"),
        "hour_weekday_heatmap": CH.heatmap(L.hour_weekday(hour), "t", "Weekday", "Hour", "Mean", reverse_y=True),
        "correlation_heatmap": CH.heatmap(eda.correlation_tables(day)["pearson"], "t", "x", "y", "r", "RdBu", zmid=0, zmin=-1, zmax=1, annotate=True, fmt="{:.2f}"),
        "histogram": CH.histogram(day["cnt"], "t", "Rentals"), "user_types": CH.user_type_hourly(hp, "Working day"),
        "weather_scatter": CH.weather_scatter(day, "temp_c", "Temperature (degrees C)"),
        "forecast_all_options": CH.forecast_chart(day, fut, 30, "both", fa, chosen), "forecast_7_none": CH.forecast_chart(day, fut, 7, "none", None, chosen, None),
        "forecast_14_model": CH.forecast_chart(day, fut, 14, "model", None, chosen, 60),
        "validation": CH.validation_chart(L.validation_window(fc, origin, val_models), val_models),
        "forecast_model_bars": CH.forecast_model_bars(store.result("forecast_metrics")), "forecast_error_by_step": CH.error_by_step(store.result("forecast_error_by_step"), chosen),
        "regression_scatter": CH.regression_scatter(preds, reg), "regression_timeseries": CH.regression_timeseries(preds.head(500), [reg]),
        "residual_hist": CH.residual_hist(preds["actual"] - preds[reg]), "residual_vs_pred": CH.residual_vs_pred(preds[reg], preds["actual"] - preds[reg]),
        "error_by_hour": CH.error_by_hour(store.table("regression_error_by_hour")), "importance": CH.importance_bar(store.result("regression_feature_importance")),
        "model_rmse_bars": CH.model_rmse_bars(store.result("regression_holdout_metrics").query("scope == 'all hold-out days'")),
        "prediction_profile": CH.prediction_profile(L.day_profile(model, ranges, 3, 26, 55, 1, True), 17),
        "effects_bar": CH.effects_bar(L.explain_prediction(model, ranges, 17, 3, 26, 55, 1, True)),
        "scenario_bars": CH.scenario_bars(store.table("sensitivity_scenarios"), "Summer"),
        "whatif_hourly": CH.whatif_hourly(L.live_whatif(model, hour, ranges, 3, 5, 0, None)["hourly"]),
        "response_curves": CH.response_curves(store.table("sensitivity_response_curves"), "Winter"),
        "sensitivity_heatmap": CH.heatmap(grid, "t", "Weather code", "Temp change", "% change", "RdYlGn", zmid=0, annotate=True, fmt="{:+.0f}%"),
        "tradeoff_excess": CH.tradeoff(view["curve"]), "tradeoff_shortfall": CH.tradeoff(view["curve"], "mean_shortfall"),
        "required_buffer": CH.required_buffer_bars(view["required"]), "backtest_window": CH.backtest_window(frame, origin, view["buffers"].to_dict()),
        "gap_by_hour": CH.gap_by_hour(store.table("gap_by_hour")), "gap_timeline": CH.gap_timeline(store.table("gap_by_date", parse_dates=["dteday"])),
    }


def check_specs(specs: dict[str, dict]) -> list[dict]:
    """Validate structure/data of each spec; if plotly is installed, let Plotly validate every property of every chart.

    The 'plotly' column says 'skipped' (never 'OK') for every chart when plotly is not installed.
    """
    try:
        import plotly.graph_objects  # noqa: F401
        have_plotly = True
    except ImportError:
        have_plotly = False
    rows = []
    for name, s in specs.items():
        problems = CH.validate_spec(s)
        if not have_plotly:
            plotly_status = "skipped (plotly not installed)"
        else:
            try:
                CH.to_figure(s)
                plotly_status = "OK"
            except Exception as exc:  # noqa: BLE001
                plotly_status = f"{type(exc).__name__}: {str(exc).splitlines()[0][:160]}"
        rows.append({"chart": name, "traces": len(s["data"]), "structure": "OK" if not problems else "; ".join(problems[:2]), "plotly": plotly_status})
    return rows


def check_pages(root: Path, timeout: int = 180) -> list[dict]:
    """Run every page under Streamlit's AppTest (requires streamlit). Returns one row per page."""
    from streamlit.testing.v1 import AppTest
    rows = []
    for mod in PAGE_MODULES:
        script = f"import sys\nsys.path.insert(0, {str(root)!r})\nfrom app.views import {mod}\n{mod}.render()\n"
        at = AppTest.from_string(script, default_timeout=timeout)
        at.run()
        errs = [str(e.value)[:200] for e in at.exception]
        rows.append({"page": mod, "result": "OK" if not errs else "FAILED", "charts": len(at.get("plotly_chart")), "metrics": len(at.metric), "detail": " | ".join(errs[:2])})
    return rows
