"""Independent verification of model outputs: regression, forecasting, sensitivity analysis and business scenarios.

Metrics are recomputed from the SAVED PREDICTIONS and the raw data; the saved models are reloaded to reproduce their predictions."""
from __future__ import annotations

import json

import joblib
import numpy as np
import pandas as pd

from src.verification.checks import Ctx
from src.verification.framework import SkipCheck, Verifier

FORBIDDEN = {"cnt", "casual", "registered", "instant", "dteday", "atemp"}
HOLDOUT = ("2012-09-01", "2012-12-31")
COMPLEXITY = {"Linear Regression": 1, "Poisson GLM": 2, "HistGradientBoosting": 3, "HistGradientBoosting (Poisson loss)": 3, "Random Forest": 4}


# ============================================================ regression
def regression_checks(v: Verifier, c: Ctx) -> None:
    C = "Regression"
    m = c.j("regression_metrics")
    meta = json.loads((c.models / "regression_metadata.json").read_text())
    sel, feats = m["selected_model"], meta["features"]
    preds = pd.read_csv(c.results / "regression_holdout_predictions.csv", parse_dates=["datetime", "dteday"])
    hour = c.df("hour").sort_values(["dteday", "hr"]).reset_index(drop=True)
    train, test = hour[hour["dteday"] < HOLDOUT[0]], hour[(hour["dteday"] >= HOLDOUT[0]) & (hour["dteday"] <= HOLDOUT[1])]

    v.run(C, "No leakage: features exclude cnt, casual, registered, instant, dteday and atemp", lambda: (set(feats).isdisjoint(FORBIDDEN), "no forbidden feature", ", ".join(sorted(set(feats) & FORBIDDEN)) or "none", ""))
    v.run(C, "The target variable is cnt", lambda: (meta["target"] == "cnt", "cnt", meta["target"], ""))
    v.compare(C, "Training rows: independent count vs saved", lambda: len(train), lambda: m["n_train"], 0)
    v.compare(C, "Hold-out rows: independent count vs saved", lambda: len(test), lambda: m["n_test"], 0)
    v.run(C, "Chronological split: training ends before the hold-out starts", lambda: (m["training_period"][1] < m["test_period"][0], f"< {m['test_period'][0]}", m["training_period"][1], ""))
    v.run(C, "Hold-out predictions span exactly 2012-09-01 to 2012-12-31", lambda: (str(preds["dteday"].min().date()) == HOLDOUT[0] and str(preds["dteday"].max().date()) == HOLDOUT[1] and preds["datetime"].is_monotonic_increasing,
                                                                                     "2012-09-01..2012-12-31, in time order", f"{preds['dteday'].min().date()}..{preds['dteday'].max().date()}", ""))

    y, p = preds["actual"].to_numpy(float), preds[sel].to_numpy(float)
    saved = m["holdout_selected"]["all hold-out days"]
    mets = {"mae": np.mean(np.abs(y - p)), "rmse": np.sqrt(np.mean((y - p) ** 2)), "r2": 1 - np.sum((y - p) ** 2) / np.sum((y - y.mean()) ** 2),
            "wape": np.sum(np.abs(y - p)) / np.sum(y), "bias": np.mean(p - y), "median_ae": np.median(np.abs(y - p))}
    for k, val in mets.items():
        v.compare(C, f"Hold-out {k.upper()} recomputed from saved predictions", lambda val=val: val, lambda k=k: saved[k])
    keep = ~preds["in_event_window"].astype(bool).to_numpy()
    ex = m["holdout_selected"]["excluding event window"]
    v.compare(C, "Hold-out RMSE excluding the event window", lambda: np.sqrt(np.mean((y[keep] - p[keep]) ** 2)), lambda: ex["rmse"])
    v.compare(C, "Rows excluded for the event window", lambda: int((~keep).sum()), lambda: m["n_test_in_event_window"], 0)

    def reproduce():
        model = joblib.load(c.models / "regression_final_trainonly.joblib")
        out = np.clip(np.asarray(model.predict(test[feats]), float), 0, None)
        gap = float(np.max(np.abs(out - p)))
        same_actual = bool(np.array_equal(test["cnt"].to_numpy(float), y))
        return gap < 1e-6 and same_actual, "saved predictions", f"max difference {gap:.2e}", "model reloaded from disk and applied to raw hold-out rows"
    v.run(C, "Reloaded model reproduces every saved hold-out prediction", reproduce)

    ho = pd.read_csv(c.results / "regression_holdout_metrics.csv")
    ho = ho[ho["scope"] == "all hold-out days"].set_index("model")
    base = ho[ho["baseline"].astype(bool)]["rmse"].min()
    v.run(C, "Selected model beats the best baseline on the hold-out (RMSE)", lambda: (ho.loc[sel, "rmse"] < base, f"< {base:.1f}", f"{ho.loc[sel, 'rmse']:.1f}", ""))

    def rule():
        cv = pd.read_csv(c.results / "regression_cv_best_per_model.csv")
        cand = cv[~cv["model"].str.startswith("Baseline")]
        best = cand["rmse_mean"].min()
        elig = cand[cand["rmse_mean"] <= best * 1.05].assign(cx=lambda d: d["model"].map(COMPLEXITY)).sort_values(["cx", "rmse_mean"])
        return elig.iloc[0]["model"] == sel, elig.iloc[0]["model"], sel, "simplest model within 5% of the best cross-validation RMSE"
    v.run(C, "Model-selection rule re-applied to the saved cross-validation results", rule)
    v.run(C, "Selection used cross-validation windows that all end inside the training period", lambda: (all(f["label"].split(" to ")[1] <= m["training_period"][1] for f in m["cv_folds"]), True, True, ""))
    imp = pd.read_csv(c.results / "regression_feature_importance.csv")
    v.run(C, "Feature importance covers every model input", lambda: (set(imp["feature"]) == set(feats), sorted(feats), sorted(imp["feature"]), ""))
    v.run(C, "Deployed model was refit on data through 2012-12-31", lambda: (meta["deployed_model_trained_on"][1] == "2012-12-31", "2012-12-31", meta["deployed_model_trained_on"][1], ""))


# ============================================================ forecasting
def _mase(y: np.ndarray, g: pd.DataFrame, horizon: int) -> float:
    vals = []
    for T, rows in g[g["h"] <= horizon].groupby("origin_index"):
        T = int(T)
        scale = np.mean(np.abs(y[7:T] - y[:T - 7]))
        vals.append(np.mean(np.abs(rows["actual"] - rows["forecast"])) / scale)
    return float(np.mean(vals))


def forecast_checks(v: Verifier, c: Ctx) -> None:
    C = "Forecasting"
    info = c.j("forecast_metrics")
    sel = info["selected_model"]
    s = c.series()
    y = s.to_numpy()
    val = pd.read_csv(c.results / "forecast_validation_forecasts.csv", parse_dates=["train_end", "date"])
    metrics = pd.read_csv(c.results / "forecast_metrics.csv")
    summary = pd.read_csv(c.results / "forecast_model_summary.csv")
    fut = pd.read_csv(c.results / "forecast_future_selected.csv", parse_dates=["date"])

    v.run(C, "Daily series has 731 consecutive days", lambda: (len(s) == 731 and (s.index.to_series().diff().dropna() == pd.Timedelta(days=1)).all(), 731, len(s), ""))
    v.run(C, "Every validation 'actual' equals the observed demand on that date", lambda: (bool(np.allclose(s.reindex(val["date"]).to_numpy(), val["actual"].to_numpy())), True, True, f"{len(val):,} validation rows"))
    v.run(C, "No leakage: every forecast is made from data that ends before the forecast date", lambda: (bool((val["train_end"] < val["date"]).all()), True, True, ""))
    v.run(C, "Days ahead (h) equals the gap between forecast date and training end", lambda: (bool(((val["date"] - val["train_end"]).dt.days == val["h"]).all()), True, True, ""))
    v.run(C, "Training end matches the origin index in the observed series", lambda: (bool((s.index[val["origin_index"].to_numpy() - 1] == val["train_end"]).all()), True, True, ""))
    v.run(C, "Walk-forward origins are exactly one week apart", lambda: (set(np.diff(np.sort(val["origin_index"].unique()))) == {7}, {7}, set(np.diff(np.sort(val["origin_index"].unique()))), ""))
    v.run(C, "Validation never overlaps the projection period", lambda: (val["date"].max() <= s.index[-1] < fut["date"].min(), f"<= {s.index[-1].date()}", str(val["date"].max().date()), ""))

    names = [sel] + [m for m in val["model"].unique() if m.startswith("Seasonal naive")][:1]
    for name in dict.fromkeys(names):
        g = val[val["model"] == name]
        for H in (7, 14, 30):
            row = metrics[(metrics["model"] == name) & (metrics["horizon"] == H)].iloc[0]
            gh = g[g["h"] <= H]
            e = gh["actual"] - gh["forecast"]
            tag = f"{name[:28]}, {H}-day"
            v.compare(C, f"MAE recomputed ({tag})", lambda e=e: np.mean(np.abs(e)), lambda row=row: row["mae"])
            v.compare(C, f"RMSE recomputed ({tag})", lambda e=e: np.sqrt(np.mean(e ** 2)), lambda row=row: row["rmse"])
            v.compare(C, f"MASE recomputed ({tag})", lambda g=g, H=H: _mase(y, g, H), lambda row=row: row["mase"])

    def rule():
        pool = summary[summary["completeness"] >= 0.9]
        best = pool["avg_mase"].min()
        chosen = pool[pool["avg_mase"] <= best * 1.05].sort_values(["complexity", "avg_mase"]).iloc[0]["model"]
        return chosen == sel, chosen, sel, "simplest model within 5% of the best average MASE"
    v.run(C, "Model-selection rule re-applied to the saved comparison table", rule)

    def coverage():
        g = val[(val["model"] == sel) & val["lower95"].notna()]
        if g.empty:
            raise SkipCheck("selected model provides no model-based intervals")
        mine = float(((g["actual"] >= g["lower95"]) & (g["actual"] <= g["upper95"])).mean())
        saved = float(metrics[(metrics["model"] == sel) & (metrics["horizon"] == 30)]["coverage95"].iloc[0])
        return abs(mine - saved) < 1e-9, mine, saved, "share of actual days inside the nominal 95% interval"
    v.run(C, "95% interval coverage recomputed for the selected model", coverage)

    def calibration():
        g = val[val["model"] == sel]
        lg = np.log(g[g["h"] <= 7]["actual"] / g[g["h"] <= 7]["forecast"])
        lo, hi = np.quantile(lg, [0.10, 0.90])
        saved = info["calibration"]["1-7"]["80"]
        return abs(lo - saved[0]) < 1e-9 and abs(hi - saved[1]) < 1e-9, f"[{lo:.4f}, {hi:.4f}]", f"[{saved[0]:.4f}, {saved[1]:.4f}]", "log(actual / forecast) quantiles, days 1-7"
    v.run(C, "Calibrated 80% band (days 1-7) recomputed from backtest errors", calibration)

    last = s.index[-1]
    v.run(C, "Projection has 30 consecutive days starting the day after the last observation",
          lambda: (len(fut) == 30 and fut["date"].iloc[0] == last + pd.Timedelta(days=1) and (fut["date"].diff().dropna() == pd.Timedelta(days=1)).all(), "2013-01-01 + 30 days", f"{fut['date'].iloc[0].date()} + {len(fut)} days", ""))
    v.run(C, "Projection values are positive and calibrated bands bracket the forecast",
          lambda: (bool((fut["forecast"] > 0).all() and (fut["calibrated_lower80"] <= fut["forecast"]).all() and (fut["forecast"] <= fut["calibrated_upper80"]).all()), True, True, ""))
    v.run(C, "The 95% band contains the 80% band on every projected day",
          lambda: (bool(((fut["calibrated_lower95"] <= fut["calibrated_lower80"]) & (fut["calibrated_upper80"] <= fut["calibrated_upper95"])).all()), True, True, ""))
    v.run(C, "Projection is labelled as model-generated, not real-time demand", lambda: (bool(fut["label"].str.contains("Not verified real-time demand").all()), True, True, ""))
    v.run(C, "Projection uses the selected model", lambda: ((fut["model"] == sel).all(), sel, fut["model"].iloc[0], ""))


# ============================================================ sensitivity
SEASON_MONTH = {1: 2, 2: 5, 3: 8, 4: 11}


def sensitivity_checks(v: Verifier, c: Ctx) -> None:
    C = "Sensitivity"
    scen = pd.read_csv(c.tables / "sensitivity_scenarios.csv")
    ranges = json.loads((c.results / "regression_feature_ranges.json").read_text())
    feats = json.loads((c.models / "regression_metadata.json").read_text())["features"]
    model = joblib.load(c.models / "regression_final_full.joblib")
    hour = c.df("hour")

    def profile(season: int) -> pd.DataFrame:
        base = hour[(hour["workingday"] == 1) & (hour["season"] == season)]
        tiers = [base[(base["yr"] == 1) & (base["weathersit"] == 1)], base[base["weathersit"] == 1], base]
        rows = []
        for hr in range(24):
            for t in tiers:
                cell = t[t["hr"] == hr]
                if len(cell) >= 8:
                    rows.append({"hr": hr, "temp": cell["temp"].median(), "hum": cell["hum"].median(), "windspeed": cell["windspeed"].median()})
                    break
        p = pd.DataFrame(rows)
        for k, val in {"season": season, "yr": 1, "mnth": SEASON_MONTH[season], "holiday": 0, "weekday": 3, "workingday": 1, "weathersit": 1}.items():
            p[k] = val
        return p

    def day_total(p: pd.DataFrame, dtemp=0.0, dhum=0.0, weather=None) -> float:
        x = p.copy()
        x["temp"] = (x["temp"] + dtemp / 41).clip(ranges["temp"]["min"], ranges["temp"]["max"])
        x["hum"] = (x["hum"] + dhum / 100).clip(ranges["hum"]["min"], ranges["hum"]["max"])
        if weather:
            x["weathersit"] = weather
        return float(np.clip(model.predict(x[feats]), 0, None).sum())

    cases = {"Temperature -5 C": dict(dtemp=-5), "Temperature +5 C": dict(dtemp=5), "Humidity -20 pp": dict(dhum=-20), "Humidity +20 pp": dict(dhum=20),
             "Weather: mist/cloudy (code 2)": dict(weather=2), "Weather: light snow/rain (code 3)": dict(weather=3), "Adverse (-5 C, +20 pp, code 3)": dict(dtemp=-5, dhum=20, weather=3)}
    for season in (1, 3):
        prof = profile(season)
        base = day_total(prof)
        v.compare(C, f"Season {season}: baseline daily demand recomputed with the saved model", lambda base=base, season=season: base,
                  lambda season=season: scen[(scen["season"] == season) & (scen["scenario"] == "Baseline")]["baseline_daily"].iloc[0], 1e-6)
        for name, kw in cases.items():
            sc = day_total(prof, **kw)
            row = lambda season=season, name=name: scen[(scen["season"] == season) & (scen["scenario"] == name)].iloc[0]
            v.compare(C, f"Season {season}, {name}: % change recomputed independently", lambda sc=sc, base=base: (sc / base - 1) * 100, lambda row=row: row()["pct_change"], 1e-6)
    v.run(C, "Baseline scenario changes nothing in every season", lambda: (bool((scen[scen["scenario"] == "Baseline"][["abs_change", "pct_change"]] == 0).all().all()), True, True, ""))
    v.run(C, "Table arithmetic: absolute and percentage change match the daily totals", lambda: (bool(np.allclose(scen["abs_change"], scen["scenario_daily"] - scen["baseline_daily"]) and np.allclose(scen["pct_change"], (scen["scenario_daily"] / scen["baseline_daily"] - 1) * 100)), True, True, ""))
    v.run(C, "Weather code 3 lowers modelled demand in every season", lambda: (bool((scen[scen["scenario"] == "Weather: light snow/rain (code 3)"]["pct_change"] < 0).all()), True, True, ""))
    for name, col in [("grid_temp_weather", "weather_code"), ("grid_temp_humidity", "dhum_pp")]:
        g = pd.read_csv(c.tables / f"sensitivity_{name}.csv")
        centre = g[(g["dtemp_c"] == 0) & (g[col] == (1 if col == "weather_code" else 0))]
        v.run(C, f"Two-parameter grid ({name}): the unchanged cell is 0%", lambda centre=centre: (bool(np.allclose(centre["pct_change"], 0)), 0.0, float(centre["pct_change"].abs().max()), ""))
    shifts = {"Baseline": (0, 0), "Temperature -5 C": (-5, 0), "Temperature +5 C": (5, 0), "Humidity -20 pp": (0, -20), "Humidity +20 pp": (0, 20),
              "Weather: mist/cloudy (code 2)": (0, 0), "Weather: light snow/rain (code 3)": (0, 0), "Cold and humid (-5 C, +20 pp)": (-5, 20),
              "Warm and humid (+5 C, +20 pp)": (5, 20), "Warm and dry (+5 C, -20 pp)": (5, -20), "Cold and misty (-5 C, code 2)": (-5, 0), "Adverse (-5 C, +20 pp, code 3)": (-5, 20)}

    def clipping():
        wrong = []
        for season in (1, 2, 3, 4):
            prof = profile(season)
            for name, (dt, dh) in shifts.items():
                t, h = prof["temp"] + dt / 41, prof["hum"] + dh / 100
                mine = bool(((t < ranges["temp"]["min"]) | (t > ranges["temp"]["max"]) | (h < ranges["hum"]["min"]) | (h > ranges["hum"]["max"])).any())
                saved = bool(scen[(scen["season"] == season) & (scen["scenario"] == name)]["clipped"].iloc[0])
                if mine != saved:
                    wrong.append((season, name))
        return not wrong, "saved 'clipped' flags match", "all match" if not wrong else f"mismatch: {wrong}", "48 season-scenario combinations; a flag marks inputs pushed outside the training range"
    v.run(C, "The saved 'clipped' flag matches an independent range check (all 48 scenarios)", clipping)
    v.run(C, "All 12 scenarios exist for each of the 4 seasons", lambda: (len(scen) == 48 and set(scen["scenario"]) == set(shifts), 48, len(scen), ""))


# ============================================================ business scenarios
def scenario_checks(v: Verifier, c: Ctx) -> None:
    C = "Business scenarios"
    summ = c.j("scenario_summary")
    model = summ["model"]
    s = c.series()
    val = pd.read_csv(c.results / "forecast_validation_forecasts.csv", parse_dates=["train_end", "date"])
    g = val[val["model"] == model].copy()
    a1, a2 = [], []
    for T, rows in g.groupby("origin_index"):
        hist = s[s.index <= rows["train_end"].iloc[0]]
        wk = hist.groupby(hist.index.day_of_week).mean()
        mm = hist.groupby([hist.index.year, hist.index.month]).mean()
        a1 += [(T, d, wk[d.day_of_week]) for d in rows["date"]]
        a2 += [(T, d, mm.get((d.year - 1, d.month), np.nan)) for d in rows["date"]]
    g = g.merge(pd.DataFrame(a1, columns=["origin_index", "date", "A1"]), on=["origin_index", "date"]).merge(pd.DataFrame(a2, columns=["origin_index", "date", "A2"]), on=["origin_index", "date"])
    g = g.dropna(subset=["A2"]).rename(columns={"forecast": "B"})
    plans = {"A1 historical weekday average": "A1", "A2 same month last year": "A2", "B forecast-informed": "B"}

    v.run(C, "Plans use only data available at each origin (training end before the planned day)", lambda: (bool((g["train_end"] < g["date"]).all()), True, True, ""))
    v.compare(C, "Backtest rows: independent count vs saved", lambda: len(g), lambda: summ["n_rows"], 0)
    v.compare(C, "Default buffer = quantile of (actual / forecast - 1) at the coverage target", lambda: max(0.0, np.quantile(g["actual"] / g["B"] - 1, summ["target_coverage"])), lambda: summ["default_buffer"], 1e-9)

    comp = pd.read_csv(c.results / "scenario_strategy_comparison.csv").set_index("strategy")
    for name, col in plans.items():
        b = float(comp.loc[name, "buffer"])
        plan = g[col].to_numpy() * (1 + b)
        act = g["actual"].to_numpy()
        peak = act >= np.quantile(act, 0.8)
        for k, val in {"coverage": np.mean(plan >= act), "peak_day_coverage": np.mean(plan[peak] >= act[peak]), "mean_shortfall": np.mean(np.clip(act - plan, 0, None)),
                       "mean_excess": np.mean(np.clip(plan - act, 0, None)), "mean_plan": plan.mean()}.items():
            v.compare(C, f"{name[:2]} {k} recomputed (buffer {b:.0%})", lambda val=val: val, lambda name=name, k=k: comp.loc[name, k], 1e-6)

    req = pd.read_csv(c.results / "scenario_required_buffer.csv").dropna(subset=["buffer_needed"])

    def required():
        bad = []
        for r in req.itertuples():
            col = plans[r.strategy]
            cov = float(np.mean(g[col].to_numpy() * (1 + r.buffer_needed) >= g["actual"].to_numpy()))
            below = float(np.mean(g[col].to_numpy() * (1 + r.buffer_needed - 0.05) >= g["actual"].to_numpy())) if r.buffer_needed >= 0.05 else 0.0
            if not (abs(cov - r.coverage_achieved) < 1e-9 and cov >= r.target_coverage and below < r.target_coverage):
                bad.append((r.strategy, r.target_coverage))
        return not bad, "every buffer reaches its target and is the smallest on the 5% grid", "all consistent" if not bad else f"inconsistent: {bad}", f"{len(req)} strategy-target pairs"
    v.run(C, "Required buffers reach their coverage target and are the smallest that do", required)
