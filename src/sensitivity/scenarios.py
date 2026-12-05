"""Model-based sensitivity (what-if) analysis on the saved hourly regression model.

Everything here describes how the MODEL's predictions respond to changed inputs. It is not evidence that weather causes
the same change in real demand: inputs are correlated in reality (rain comes with humidity, cold with season), and the
model learned associations from 2011-2012 only.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from src import config
from src.models.features import FEATURES
from src.models.predict import predict_demand

SEASON_MONTH = {1: 2, 2: 5, 3: 8, 4: 11}          # representative month inside each season code (Feb, May, Aug, Nov)
SEASON_NAME = config.SEASON_LABELS
PEAK_HOUR = 17
DIV = config.NORMALISATION_DIVISORS
MIN_CELL_ROWS = 8


@dataclass(frozen=True)
class Scenario:
    name: str
    dtemp_c: float = 0.0          # change in temperature, degrees Celsius
    dhum_pp: float = 0.0          # change in humidity, percentage points
    weather: int | None = None    # replace the weather situation code (None = keep clear weather, code 1)
    group: str = "single"


SCENARIOS: list[Scenario] = [
    Scenario("Baseline", group="baseline"),
    Scenario("Temperature -5 C", dtemp_c=-5), Scenario("Temperature +5 C", dtemp_c=5),
    Scenario("Humidity -20 pp", dhum_pp=-20), Scenario("Humidity +20 pp", dhum_pp=20),
    Scenario("Weather: mist/cloudy (code 2)", weather=2), Scenario("Weather: light snow/rain (code 3)", weather=3),
    Scenario("Cold and humid (-5 C, +20 pp)", dtemp_c=-5, dhum_pp=20, group="combined"),
    Scenario("Warm and humid (+5 C, +20 pp)", dtemp_c=5, dhum_pp=20, group="combined"),
    Scenario("Warm and dry (+5 C, -20 pp)", dtemp_c=5, dhum_pp=-20, group="combined"),
    Scenario("Cold and misty (-5 C, code 2)", dtemp_c=-5, weather=2, group="combined"),
    Scenario("Adverse (-5 C, +20 pp, code 3)", dtemp_c=-5, dhum_pp=20, weather=3, group="combined"),
]


def baseline_profile(hour: pd.DataFrame, season: int) -> pd.DataFrame:
    """A typical clear-weather 2012 working day in `season`: for each hour the median observed temp, hum and windspeed.

    Falls back to wider samples (both years, then all weather) only for hours with fewer than MIN_CELL_ROWS records.
    """
    base = hour[(hour["workingday"] == 1) & (hour["season"] == season)]
    tiers = [base[(base["yr"] == 1) & (base["weathersit"] == 1)], base[base["weathersit"] == 1], base]
    rows = []
    for hr in range(24):
        for level, sub in enumerate(tiers):
            cell = sub[sub["hr"] == hr]
            if len(cell) >= MIN_CELL_ROWS:
                rows.append({"hr": hr, "temp": cell["temp"].median(), "hum": cell["hum"].median(), "windspeed": cell["windspeed"].median(),
                             "n_rows": len(cell), "fallback_level": level})
                break
        else:
            raise ValueError(f"not enough data for season {season}, hour {hr}")
    prof = pd.DataFrame(rows)
    prof["season"], prof["yr"], prof["mnth"] = season, 1, SEASON_MONTH[season]
    prof["holiday"], prof["weekday"], prof["workingday"], prof["weathersit"] = 0, 3, 1, 1
    return prof


def apply_scenario(profile: pd.DataFrame, sc: Scenario, ranges: dict) -> tuple[pd.DataFrame, bool]:
    """Modified inputs (clipped to the range seen in training) and whether any value had to be clipped."""
    out = profile.copy()
    t_raw = out["temp"] + sc.dtemp_c / DIV["temp"]
    h_raw = out["hum"] + sc.dhum_pp / DIV["hum"]
    out["temp"] = t_raw.clip(ranges["temp"]["min"], ranges["temp"]["max"])
    out["hum"] = h_raw.clip(ranges["hum"]["min"], ranges["hum"]["max"])
    if sc.weather is not None:
        out["weathersit"] = sc.weather
    clipped = bool((out["temp"] != t_raw).any() or (out["hum"] != h_raw).any())
    return out, clipped


def day_predictions(model, X: pd.DataFrame, ranges: dict) -> tuple[float, float]:
    """(model-implied rentals over the 24 hours, rentals in the 17:00 hour) for the input profile X."""
    pred = predict_demand(model, X[FEATURES], ranges)
    return float(pred.sum()), float(pred[X["hr"].to_numpy() == PEAK_HOUR][0])


def _label(pct: float) -> str:
    a = abs(pct)
    return "negligible" if a < 2 else "small" if a < 10 else "moderate" if a < 25 else "large"


def _describe(sc: Scenario, pct: float, abs_change: float, clipped: bool) -> str:
    direction = "no change" if abs(pct) < 0.05 else ("higher" if pct > 0 else "lower")
    txt = f"Model-implied daily demand is {direction} ({pct:+.1f}%, {abs_change:+,.0f} rentals): a {_label(pct)} response."
    return txt + (" Some inputs were clipped to the observed range." if clipped else "")


def run_scenarios(model, profile: pd.DataFrame, ranges: dict, scenarios: list[Scenario] = SCENARIOS,
                  alt_models: dict | None = None) -> pd.DataFrame:
    """One row per scenario with baseline and modified parameters, predictions, absolute and percentage change."""
    season = int(profile["season"].iloc[0])
    base_day, base_peak = day_predictions(model, profile, ranges)
    alt_base = {k: day_predictions(m, profile, ranges)[0] for k, m in (alt_models or {}).items()}
    rows = []
    for sc in scenarios:
        X, clipped = apply_scenario(profile, sc, ranges)
        day, peak = day_predictions(model, X, ranges)
        alt_pct = {k: (day_predictions(m, X, ranges)[0] / alt_base[k] - 1) * 100 for k, m in (alt_models or {}).items()}
        pct = (day / base_day - 1) * 100
        all_pct = [pct, *alt_pct.values()]
        rows.append({
            "season": season, "season_name": SEASON_NAME[season], "scenario": sc.name, "group": sc.group,
            "baseline_temp_c": profile["temp"].mean() * DIV["temp"], "scenario_temp_c": X["temp"].mean() * DIV["temp"],
            "baseline_hum_pct": profile["hum"].mean() * DIV["hum"], "scenario_hum_pct": X["hum"].mean() * DIV["hum"],
            "baseline_weather_code": 1, "scenario_weather_code": int(X["weathersit"].iloc[0]),
            "baseline_daily": base_day, "scenario_daily": day, "abs_change": day - base_day, "pct_change": pct,
            "baseline_peak_hour": base_peak, "scenario_peak_hour": peak, "peak_hour_pct_change": (peak / base_peak - 1) * 100,
            "clipped": clipped, **{f"pct_change_{k}": v for k, v in alt_pct.items()},
            "pct_min_across_models": min(all_pct), "pct_max_across_models": max(all_pct),
            "models_agree_on_direction": bool(len({np.sign(round(v, 1)) for v in all_pct}) == 1),
            "response": _label(pct), "interpretation": _describe(sc, pct, day - base_day, clipped)})
    return pd.DataFrame(rows)


def run_grid(model, profile: pd.DataFrame, ranges: dict, kind: str) -> pd.DataFrame:
    """Percentage change in daily demand over a two-parameter grid (relative to the unmodified baseline)."""
    season = int(profile["season"].iloc[0])
    base_day, _ = day_predictions(model, profile, ranges)
    rows = []
    dts = [-10, -5, 0, 5, 10]
    others = [1, 2, 3] if kind == "temp_weather" else [-20, -10, 0, 10, 20]
    for dt in dts:
        for o in others:
            sc = Scenario("grid", dtemp_c=dt, weather=None if kind == "temp_hum" else (None if o == 1 else o), dhum_pp=o if kind == "temp_hum" else 0)
            X, clipped = apply_scenario(profile, sc, ranges)
            day, _ = day_predictions(model, X, ranges)
            rows.append({"season": season, "season_name": SEASON_NAME[season], "grid": kind, "dtemp_c": dt, "weather_code" if kind == "temp_weather" else "dhum_pp": o,
                         "daily": day, "pct_change": (day / base_day - 1) * 100, "clipped": clipped})
    return pd.DataFrame(rows)


def response_curves(model, profile: pd.DataFrame, ranges: dict) -> pd.DataFrame:
    """Daily demand against a temperature shift (-15..+15 C), one curve per weather code (ceteris paribus)."""
    season = int(profile["season"].iloc[0])
    rows = []
    for code in (1, 2, 3):
        for dt in range(-15, 16):
            X, clipped = apply_scenario(profile, Scenario("curve", dtemp_c=dt, weather=None if code == 1 else code), ranges)
            day, _ = day_predictions(model, X, ranges)
            rows.append({"season": season, "season_name": SEASON_NAME[season], "weather_code": code, "dtemp_c": dt,
                         "mean_temp_c": X["temp"].mean() * DIV["temp"], "daily": day, "clipped": clipped})
    return pd.DataFrame(rows)


def population_sensitivity(model, holdout: pd.DataFrame, ranges: dict) -> pd.DataFrame:
    """Shift the real hold-out inputs and compare mean predicted demand (uses actual mixture of hours, days and weather)."""
    X = holdout[FEATURES].copy()
    base = predict_demand(model, X, ranges)
    rows = [{"scenario": "Baseline (actual inputs)", "mean_predicted": base.mean(), "pct_change": 0.0, "n_hours": len(X), "share_clipped": 0.0}]
    for name, dt, dh in [("Temperature -5 C", -5, 0), ("Temperature +5 C", 5, 0), ("Humidity -20 pp", 0, -20), ("Humidity +20 pp", 0, 20),
                         ("Cold and humid (-5 C, +20 pp)", -5, 20), ("Warm and dry (+5 C, -20 pp)", 5, -20)]:
        Y = X.copy()
        t_raw, h_raw = Y["temp"] + dt / DIV["temp"], Y["hum"] + dh / DIV["hum"]
        Y["temp"], Y["hum"] = t_raw.clip(ranges["temp"]["min"], ranges["temp"]["max"]), h_raw.clip(ranges["hum"]["min"], ranges["hum"]["max"])
        shared = float(((Y["temp"] != t_raw) | (Y["hum"] != h_raw)).mean())
        # inputs outside the training range for hum (e.g. the flagged zero readings) would be rejected, so clip before predicting
        pred = predict_demand(model, Y, ranges)
        rows.append({"scenario": name, "mean_predicted": pred.mean(), "pct_change": (pred.mean() / base.mean() - 1) * 100, "n_hours": len(Y), "share_clipped": shared})
    return pd.DataFrame(rows)
