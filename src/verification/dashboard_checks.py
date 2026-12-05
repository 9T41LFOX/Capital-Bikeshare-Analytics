"""Verification of dashboard functionality: pages render, and the numbers the dashboard DISPLAYS equal independent recalculations.

The expected values are computed here from the raw data or saved results (not with dashboard code). Streamlit's AppTest runs the real
pages; where Streamlit is not installed these checks are reported as SKIP (never as PASS)."""
from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from src.verification.checks import Ctx
from src.verification.framework import SkipCheck, Verifier

PAGES = ["overview", "demand", "statistics", "regression", "forecasting", "sensitivity", "scenarios", "quality"]
SEASON_MONTH = {1: 2, 2: 5, 3: 8, 4: 11}


# ---- expected values (independent of dashboard code) -----------------------------------------------
def expected_overview(c: Ctx) -> dict[str, str]:
    day, hour = c.rows("day"), c.rows("hour")
    total = sum(r["cnt"] for r in day)
    agg: dict[int, list[float]] = {}
    for r in hour:
        a = agg.setdefault(int(r["hr"]), [0.0, 0])
        a[0] += r["cnt"]
        a[1] += 1
    best = max(agg, key=lambda h: agg[h][0] / agg[h][1])
    return {"Average daily rentals": f"{total / len(day):,.0f}", "Registered rental share": f"{sum(r['registered'] for r in day) / total * 100:.1f}%",
            "Peak-hour average demand": f"{agg[best][0] / agg[best][1]:,.0f} per hour"}


def expected_forecast(c: Ctx, horizon: int) -> dict[str, str]:
    fut = pd.read_csv(c.results / "forecast_future_selected.csv", parse_dates=["date"])
    f = fut[fut["h"] <= horizon]
    return {"Expected average daily rentals": f"{f['forecast'].mean():,.0f}", f"Expected total ({horizon} days)": f"{f['forecast'].sum():,.0f}",
            "Maximum predicted day": f"{f['forecast'].max():,.0f}", "Minimum predicted day": f"{f['forecast'].min():,.0f}",
            "Peak forecast date": str(f.loc[f["forecast"].idxmax(), "date"].date())}


def expected_prediction(c: Ctx, hour: int, season: int, temp_c: float, hum_pct: float, weather: int, workingday: bool) -> str:
    meta = json.loads((c.models / "regression_metadata.json").read_text())
    ranges = json.loads((c.results / "regression_feature_ranges.json").read_text())
    wind = float(round(ranges["windspeed"]["median"] * 100)) / 100          # the page's default wind slider value
    row = {"hr": hour, "season": season, "yr": 1, "mnth": SEASON_MONTH[season], "holiday": 0, "weekday": 3 if workingday else 6, "workingday": int(workingday),
           "weathersit": weather, "temp": temp_c / 41, "hum": hum_pct / 100, "windspeed": wind}
    model = joblib.load(c.models / "regression_final_full.joblib")
    pred = float(np.clip(model.predict(pd.DataFrame([row])[meta["features"]]), 0, None)[0])
    return f"{pred:,.0f}"


def expected_whatif_summer_plus5(c: Ctx) -> dict[str, str]:
    t = pd.read_csv(c.tables / "sensitivity_scenarios.csv")
    r = t[(t["season"] == 3) & (t["scenario"] == "Temperature +5 C")].iloc[0]
    return {"Baseline daily demand": f"{r['baseline_daily']:,.0f}", "Percentage change": f"{r['pct_change']:+.1f}%"}


# ---- AppTest helpers -------------------------------------------------------------------------------
def _app(root: Path, module: str):
    try:
        from streamlit.testing.v1 import AppTest
    except ImportError as exc:
        raise SkipCheck("streamlit is not installed") from exc
    script = f"import sys\nsys.path.insert(0, {str(root)!r})\nfrom app.views import {module}\n{module}.render()\n"
    at = AppTest.from_string(script, default_timeout=180)
    at.run()
    return at


def _metrics(at) -> dict[str, str]:
    return {m.label: m.value for m in at.metric}


def _compare_metrics(at, expected: dict[str, str]) -> tuple[bool, str, str, str]:
    shown = _metrics(at)
    errs = [f"{k}: shown {shown.get(k)!r}, expected {v!r}" for k, v in expected.items() if shown.get(k) != v]
    return not errs, "; ".join(f"{k}={v}" for k, v in expected.items()), "; ".join(f"{k}={shown.get(k)}" for k in expected), " | ".join(errs)


def dashboard_checks(v: Verifier, c: Ctx) -> None:
    C = "Dashboard"
    from src.dashboard import checks as dash
    from src.dashboard.data import Store

    def artifacts():
        s = Store(c.root).status()
        missing = s[~s["available"]]["result"].tolist()
        return not missing, "all saved results present", "all present" if not missing else f"missing: {missing}", ""
    v.run(C, "All saved results the dashboard reads are present", artifacts)

    def specs():
        built = dash.build_all_specs(Store(c.root))
        bad = [r for r in dash.check_specs(built) if r["structure"] != "OK"]
        return not bad, f"{len(built)} charts with valid structure", f"{len(built) - len(bad)} valid", "; ".join(f"{r['chart']}: {r['structure']}" for r in bad)
    v.run(C, "Every chart is built from saved results and passes the structural check", specs)

    def plotly_valid():
        try:
            import plotly.graph_objects  # noqa: F401
        except ImportError as exc:
            raise SkipCheck("plotly is not installed") from exc
        rows = dash.check_specs(dash.build_all_specs(Store(c.root)))
        bad = [r for r in rows if r["plotly"] != "OK"]
        return not bad, f"{len(rows)} charts accepted by Plotly", f"{len(rows) - len(bad)} accepted", "; ".join(f"{r['chart']}: {r['plotly']}" for r in bad)
    v.run(C, "Plotly itself accepts every chart specification", plotly_valid)

    for module in PAGES:
        def page(module=module):
            at = _app(c.root, module)
            errs = [str(e.value)[:160] for e in at.exception]
            return not errs, "page renders without error", "no error" if not errs else errs[0], f"{len(at.get('plotly_chart'))} charts, {len(at.metric)} metrics"
        v.run(C, f"Page '{module}' renders without errors", page)

    v.run(C, "Overview KPI cards equal the independently computed KPIs", lambda: _compare_metrics(_app(c.root, "overview"), expected_overview(c)))

    def horizons():
        at = _app(c.root, "forecasting")
        problems = []
        for h in (30, 7, 14):
            at.radio(key="fc_horizon").set_value(h).run()
            ok, exp, act, detail = _compare_metrics(at, expected_forecast(c, h))
            if not ok:
                problems.append(f"{h}-day: {detail}")
        return not problems, "7, 14 and 30-day summaries match the saved projection", "all match" if not problems else "mismatch", " | ".join(problems)
    v.run(C, "Forecast page: horizon selector changes the summary to the correct values", horizons)

    def predictor():
        at = _app(c.root, "regression")
        at.slider(key="rg_hour").set_value(8)
        at.selectbox(key="rg_season").set_value(2)
        at.radio(key="rg_work").set_value("No")
        at.slider(key="rg_temp").set_value(18.0)
        at.slider(key="rg_hum").set_value(60.0)
        at.selectbox(key="rg_weather").set_value(2)
        at.run()
        exp = expected_prediction(c, 8, 2, 18.0, 60.0, 2, False)
        shown = _metrics(at).get("Predicted rentals in that hour")
        return shown == exp, exp, shown, "prediction recomputed by loading the saved model directly"
    v.run(C, "Regression predictor shows the saved model's own prediction", predictor)
    v.run(C, "Sensitivity what-if matches the saved scenario table (summer, +5 C)", lambda: _compare_metrics(_app(c.root, "sensitivity"), expected_whatif_summer_plus5(c)))
