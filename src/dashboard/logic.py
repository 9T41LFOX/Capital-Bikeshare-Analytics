"""Dashboard logic: pure pandas/NumPy functions behind the interactive controls (testable without Streamlit or Plotly)."""
from __future__ import annotations

import numpy as np
import pandas as pd

from src import config
from src.evaluation import strategies as ST
from src.models.features import FEATURES
from src.models.predict import predict_demand
from src.sensitivity import scenarios as S

DIV = config.NORMALISATION_DIVISORS
HORIZONS = config.FORECAST_HORIZONS


# ================= demand analysis =================
WEEKDAY_ORDER = [config.WEEKDAY_LABELS[i] for i in range(7)]


def hour_weekday(hour_df: pd.DataFrame) -> pd.DataFrame:
    """Mean rentals by hour and weekday for any filtered subset (weekdays absent from the subset are simply left out)."""
    m = hour_df.pivot_table(index="hr", columns="weekday_label", values="cnt", aggfunc="mean")
    return m.reindex(columns=[w for w in WEEKDAY_ORDER if w in m.columns])


# ================= forecasting =================
def horizon_slice(future: pd.DataFrame, horizon: int) -> pd.DataFrame:
    """The first `horizon` days of the saved projection. 7 and 14-day views are prefixes of the 30-day run, so they are consistent."""
    return future[future["h"] <= horizon].copy().reset_index(drop=True)


def forecast_summary(future: pd.DataFrame, horizon: int) -> dict[str, float | str]:
    f = horizon_slice(future, horizon)
    peak = f.loc[f["forecast"].idxmax()]
    mean = float(f["forecast"].mean())
    out: dict[str, float | str] = {"horizon": horizon, "first_date": str(f["date"].min().date()), "last_date": str(f["date"].max().date()),
                                   "mean_daily": mean, "total": float(f["forecast"].sum()), "max_daily": float(f["forecast"].max()),
                                   "min_daily": float(f["forecast"].min()), "peak_date": str(peak["date"].date())}
    for kind in ("calibrated", "model"):
        lo, hi = f"{kind}_lower80", f"{kind}_upper80"
        if lo in f and f[lo].notna().all():
            out[f"{kind}_80_lower_mean"], out[f"{kind}_80_upper_mean"] = float(f[lo].mean()), float(f[hi].mean())
            out[f"{kind}_80_halfwidth_pct"] = float((f[hi] - f[lo]).mean() / 2 / mean * 100)
    return out


def forecast_export(future: pd.DataFrame, horizon: int) -> pd.DataFrame:
    """Rows of the selected horizon, ready to download as CSV. Columns that are entirely empty are dropped."""
    f = horizon_slice(future, horizon).rename(columns={"h": "days_ahead", "forecast": "forecast_rentals"})
    keep = ["date", "days_ahead", "forecast_rentals"] + [c for c in f.columns if c.startswith(("model_lower", "model_upper", "calibrated_lower", "calibrated_upper"))] + ["model", "label"]
    out = f[[c for c in keep if c in f.columns]].dropna(axis=1, how="all")
    out["date"] = out["date"].dt.strftime("%Y-%m-%d")
    return out.round({c: 1 for c in out.columns if out[c].dtype.kind == "f"})


def date_row(future: pd.DataFrame, date) -> pd.Series:
    d = pd.Timestamp(date)
    hit = future[future["date"] == d]
    if hit.empty:
        raise KeyError(f"{d.date()} is outside the projection period")
    return hit.iloc[0]


def projection_spread(future_all: pd.DataFrame, horizon: int) -> pd.DataFrame:
    f = future_all[future_all["h"] <= horizon]
    models = [c for c in f.columns if c not in ("date", "h")]
    return pd.DataFrame({"model": models, "mean_daily": [f[m].mean() for m in models], "total": [f[m].sum() for m in models],
                         "min_daily": [f[m].min() for m in models], "max_daily": [f[m].max() for m in models]}).sort_values("mean_daily").reset_index(drop=True)


def validation_window(fc: pd.DataFrame, origin_index: int, models: list[str]) -> pd.DataFrame:
    return fc[(fc["origin_index"] == origin_index) & (fc["model"].isin(models))].sort_values(["model", "h"]).reset_index(drop=True)


# ================= regression predictor =================
def input_bounds(ranges: dict) -> dict[str, tuple[float, float, float]]:
    """(min, max, median) of each adjustable input in display units (degrees C, percent)."""
    t, h, w = ranges["temp"], ranges["hum"], ranges["windspeed"]
    return {"temp_c": (t["min"] * DIV["temp"], t["max"] * DIV["temp"], t["median"] * DIV["temp"]),
            "hum_pct": (h["min"] * DIV["hum"], h["max"] * DIV["hum"], h["median"] * DIV["hum"]),
            "wind_pct": (w["min"] * 100, w["max"] * 100, w["median"] * 100)}


def build_row(hour: int, season: int, temp_c: float, hum_pct: float, weather: int, workingday: bool, ranges: dict, wind_pct: float | None = None) -> pd.DataFrame:
    """One model input row. Inputs the user does not set take representative values: year 2012, mid-season month, Wednesday or Saturday, no holiday, median wind."""
    wind = ranges["windspeed"]["median"] if wind_pct is None else wind_pct / 100
    return pd.DataFrame([{"hr": int(hour), "season": int(season), "yr": 1, "mnth": S.SEASON_MONTH[int(season)], "holiday": 0, "weekday": 3 if workingday else 6,
                          "workingday": int(bool(workingday)), "weathersit": int(weather), "temp": temp_c / DIV["temp"], "hum": hum_pct / DIV["hum"], "windspeed": wind}])[FEATURES]


def predict_one(model, ranges: dict, **inputs) -> float:
    return float(predict_demand(model, build_row(ranges=ranges, **inputs), ranges)[0])


def day_profile(model, ranges: dict, season: int, temp_c: float, hum_pct: float, weather: int, workingday: bool, wind_pct: float | None = None) -> pd.DataFrame:
    rows = pd.concat([build_row(h, season, temp_c, hum_pct, weather, workingday, ranges, wind_pct) for h in range(24)], ignore_index=True)
    return pd.DataFrame({"hr": range(24), "predicted": predict_demand(model, rows, ranges)})


def explain_prediction(model, ranges: dict, hour: int, season: int, temp_c: float, hum_pct: float, weather: int, workingday: bool, wind_pct: float | None = None) -> pd.DataFrame:
    """Replace one input at a time by a neutral reference and report how the prediction changes.

    effect = prediction(your inputs) - prediction(that input at its reference). It is a transparent what-if, not an additive decomposition:
    effects can overlap because the model combines inputs non-linearly.
    """
    base_kw = dict(hour=hour, season=season, temp_c=temp_c, hum_pct=hum_pct, weather=weather, workingday=workingday, wind_pct=wind_pct)
    p = predict_one(model, ranges, **base_kw)
    b = input_bounds(ranges)

    def alt(**over) -> float:
        return predict_one(model, ranges, **{**base_kw, **over})

    ref_hour = float(np.mean([alt(hour=h) for h in range(24)]))
    ref_season = float(np.mean([alt(season=s) for s in (1, 2, 3, 4)]))
    ref_work = float(np.mean([alt(workingday=w) for w in (True, False)]))
    rows = [("Hour of day", f"{hour}:00", "average over all 24 hours", ref_hour),
            ("Season", config.SEASON_LABELS[season], "average over the four seasons", ref_season),
            ("Temperature", f"{temp_c:.1f} C", f"typical ({b['temp_c'][2]:.1f} C)", alt(temp_c=b["temp_c"][2])),
            ("Humidity", f"{hum_pct:.0f}%", f"typical ({b['hum_pct'][2]:.0f}%)", alt(hum_pct=b["hum_pct"][2])),
            ("Weather situation", config.WEATHER_LABELS[weather], "clear (code 1)", alt(weather=1)),
            ("Working day", "yes" if workingday else "no", "average of working and non-working day", ref_work)]
    return pd.DataFrame([{"input": n, "your value": v, "reference": r, "prediction with reference": pr, "effect of your choice": p - pr} for n, v, r, pr in rows])


# ================= sensitivity (live) =================
def live_whatif(model, hour_df: pd.DataFrame, ranges: dict, season: int, dtemp_c: float, dhum_pp: float, weather: int | None) -> dict:
    prof = S.baseline_profile(hour_df, season)
    X, clipped = S.apply_scenario(prof, S.Scenario("what-if", dtemp_c=dtemp_c, dhum_pp=dhum_pp, weather=weather), ranges)
    base, scen = predict_demand(model, prof[FEATURES], ranges), predict_demand(model, X[FEATURES], ranges)
    b, s = float(base.sum()), float(scen.sum())
    return {"hourly": pd.DataFrame({"hr": prof["hr"].to_numpy(), "baseline": base, "scenario": scen}), "baseline_daily": b, "scenario_daily": s,
            "abs_change": s - b, "pct_change": (s / b - 1) * 100, "clipped": clipped,
            "baseline_inputs": {"temp_c": float(prof["temp"].mean() * DIV["temp"]), "hum_pct": float(prof["hum"].mean() * DIV["hum"]), "weather": 1},
            "scenario_inputs": {"temp_c": float(X["temp"].mean() * DIV["temp"]), "hum_pct": float(X["hum"].mean() * DIV["hum"]), "weather": int(X["weathersit"].iloc[0])}}


# ================= business scenarios (live) =================
FINE_BUFFERS = np.round(np.arange(0.0, 1.5001, 0.01), 2)


def strategy_view(frame: pd.DataFrame, target: float, manual_buffers: dict[str, float] | None = None) -> dict[str, pd.DataFrame]:
    """Strategy results at a chosen coverage target (or manual buffers), plus the full trade-off curve."""
    curve = ST.tradeoff_curve(frame, FINE_BUFFERS)
    required = ST.required_buffer(curve, (target,))
    buffers = manual_buffers or {r.strategy: (0.0 if np.isnan(r.buffer_needed) else float(r.buffer_needed)) for r in required.itertuples()}
    rows = []
    for name, col in ST.STRATEGIES.items():
        rows.append({"strategy": name, "buffer": buffers[name], **ST.plan_metrics(frame["actual"], frame[col] * (1 + buffers[name]))})
    return {"curve": curve, "required": required, "at_buffers": pd.DataFrame(rows), "buffers": pd.Series(buffers)}
