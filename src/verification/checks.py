"""Independent verification of calculations. Nothing here imports the project's analysis, model or forecasting code:
each check reads the RAW csv files and recomputes the quantity with plain Python, NumPy, pandas or SciPy."""
from __future__ import annotations

import csv
import hashlib
import json
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

from src.verification.framework import Verifier

P_REL = dict(tol=0.0, rel=1e-6)           # p-values can be tiny, so compare them relatively


class Ctx:
    """File locations and lazily loaded raw data."""

    def __init__(self, root: Path):
        self.root = Path(root)
        self.raw, self.processed = self.root / "data" / "raw", self.root / "data" / "processed"
        self.metrics, self.tables = self.root / "reports" / "metrics", self.root / "reports" / "tables"
        self.results, self.models = self.root / "reports" / "model_results", self.root / "models"
        self._cache: dict = {}

    def j(self, name: str):
        return json.loads((self.metrics / f"{name}.json").read_text(encoding="utf-8"))

    def rows(self, which: str) -> list[dict]:
        if which not in self._cache:
            with (self.raw / f"{which}.csv").open(newline="", encoding="utf-8") as f:
                self._cache[which] = [{k: (v if k == "dteday" else float(v)) for k, v in r.items()} for r in csv.DictReader(f)]
        return self._cache[which]

    def df(self, which: str) -> pd.DataFrame:
        if ("df", which) not in self._cache:
            self._cache[("df", which)] = pd.read_csv(self.raw / f"{which}.csv", parse_dates=["dteday"])
        return self._cache[("df", which)]

    def series(self) -> pd.Series:
        return self.df("day").sort_values("dteday").set_index("dteday")["cnt"].astype(float)


def data_checks(v: Verifier, c: Ctx) -> None:
    C = "Raw data"
    day, hour = c.rows("day"), c.rows("hour")
    v.run(C, "day.csv has 731 rows", lambda: (len(day) == 731, 731, len(day), ""))
    v.run(C, "hour.csv has 17,379 rows", lambda: (len(hour) == 17379, 17379, len(hour), ""))
    v.run(C, "cnt = casual + registered in every daily row", lambda: (all(r["cnt"] == r["casual"] + r["registered"] for r in day), True, True, ""))
    v.run(C, "cnt = casual + registered in every hourly row", lambda: (all(r["cnt"] == r["casual"] + r["registered"] for r in hour), True, True, ""))

    def calendar():
        d = [date.fromisoformat(r["dteday"]) for r in day]
        ok = all((b - a) == timedelta(days=1) for a, b in zip(d, d[1:])) and d[0] == date(2011, 1, 1) and d[-1] == date(2012, 12, 31)
        return ok, "2011-01-01..2012-12-31 consecutive", f"{d[0]}..{d[-1]}", ""
    v.run(C, "Daily calendar is complete and consecutive", calendar)

    observed = {(r["dteday"], int(r["hr"])) for r in hour}
    absent = [(r["dteday"], h) for r in day for h in range(24) if (r["dteday"], h) not in observed]
    v.compare(C, "Absent hourly slots: independent count vs saved file", lambda: len(absent), lambda: len(pd.read_csv(c.processed / "absent_hourly_slots.csv")), 0)
    v.run(C, "Absent slots = 165 (Phase 0 audit)", lambda: (len(absent) == 165, 165, len(absent), ""))
    v.run(C, "Dates with absent slots = 76", lambda: (len({a[0] for a in absent}) == 76, 76, len({a[0] for a in absent}), ""))
    v.compare(C, "Dates with absent slots vs saved data-quality metrics", lambda: len({a[0] for a in absent}), lambda: c.j("data_quality")["gaps"]["dates_with_absent_slots"], 0)

    def checksums():
        manifest = json.loads((c.raw / "checksums.json").read_text())
        bad = [n for n, i in manifest.items() if hashlib.sha256((c.raw / n).read_bytes()).hexdigest() != i["sha256"]]
        return not bad, "all match", "all match" if not bad else f"changed: {bad}", ""
    v.run(C, "Raw files match their recorded SHA-256 checksums", checksums)

    def per_date():
        counts = pd.Series([r["dteday"] for r in hour]).value_counts()
        return int(counts.max()) <= 24, "<= 24", int(counts.max()), ""
    v.run(C, "No date has more than 24 hourly records", per_date)


def kpi_checks(v: Verifier, c: Ctx) -> None:
    C = "KPIs"
    day, hour = c.rows("day"), c.rows("hour")
    kp = c.j("kpis")
    prim = {p["kpi_id"]: p for p in kp["primary"]}
    sup = {m["metric_id"]: m for m in kp["supporting"]}
    cnt = [r["cnt"] for r in day]
    v.compare(C, "KPI 1: average daily rentals = total / days", lambda: sum(cnt) / len(cnt), lambda: prim["kpi_1_avg_daily_rentals"]["value"])
    v.compare(C, "KPI 2: registered share (%) = registered / total x 100", lambda: sum(r["registered"] for r in day) / sum(cnt) * 100, lambda: prim["kpi_2_registered_share"]["value"])

    agg: dict[int, list[float]] = {}
    for r in hour:
        a = agg.setdefault(int(r["hr"]), [0.0, 0])
        a[0] += r["cnt"]
        a[1] += 1
    best = max(agg, key=lambda h: agg[h][0] / agg[h][1])
    k3 = prim["kpi_3_peak_hour_demand"]
    v.run(C, "KPI 3: peak hour", lambda: (best == k3["extra"]["peak_hour"], best, k3["extra"]["peak_hour"], ""))
    v.compare(C, "KPI 3: peak-hour average demand", lambda: agg[best][0] / agg[best][1], lambda: k3["value"])
    v.compare(C, "KPI 3: observed records at the peak hour", lambda: agg[best][1], lambda: k3["extra"]["n_observed_at_peak"], 0)

    weekend = [r["cnt"] for r in day if int(r["weekday"]) in (0, 6)]
    working = [r["cnt"] for r in day if r["workingday"] == 1]
    nonwork = [r["cnt"] for r in day if r["workingday"] == 0]
    peak, low = max(day, key=lambda r: r["cnt"]), min(day, key=lambda r: r["cnt"])
    for key, val in [("total_rentals", sum(cnt)), ("total_casual", sum(r["casual"] for r in day)), ("total_registered", sum(r["registered"] for r in day)),
                     ("avg_hourly_observed", sum(r["cnt"] for r in hour) / len(hour)), ("avg_hourly_all_slots", sum(cnt) / (731 * 24)),
                     ("avg_weekend_daily", sum(weekend) / len(weekend)), ("avg_working_daily", sum(working) / len(working)),
                     ("avg_nonworking_daily", sum(nonwork) / len(nonwork)), ("peak_daily", peak["cnt"]), ("lowest_daily", low["cnt"])]:
        v.compare(C, f"Supporting metric: {key}", lambda val=val: val, lambda key=key: sup[key]["value"])
    v.run(C, "Peak and lowest day dates are labelled correctly", lambda: (peak["dteday"] in sup["peak_daily"]["name"] and low["dteday"] in sup["lowest_daily"]["name"],
                                                                         f"{peak['dteday']}, {low['dteday']}", f"{sup['peak_daily']['name']} | {sup['lowest_daily']['name']}", ""))


def stats_checks(v: Verifier, c: Ctx) -> None:
    C = "Statistics"
    d = c.df("day")
    cnt = d["cnt"].to_numpy(float)
    desc = pd.read_csv(c.tables / "descriptive_day.csv").set_index("variable").loc["cnt"]
    q = np.percentile(cnt, [25, 50, 75])
    for label, col, val in [("mean", "mean", cnt.mean()), ("standard deviation (n-1)", "std", cnt.std(ddof=1)), ("median", "median", q[1]), ("Q1", "q1", q[0]), ("Q3", "q3", q[2]),
                            ("minimum", "min", cnt.min()), ("maximum", "max", cnt.max()), ("skewness", "skewness", stats.skew(cnt, bias=False)),
                            ("excess kurtosis", "excess_kurtosis", stats.kurtosis(cnt, bias=False))]:
        v.compare(C, f"Descriptive: daily rentals {label}", lambda val=val: val, lambda col=col: desc[col])

    res = {r["test_id"]: r for r in c.j("inferential_results")}
    work, non = cnt[d["workingday"] == 1], cnt[d["workingday"] == 0]

    def cohens_d(a, b):
        sp = np.sqrt(((len(a) - 1) * a.var(ddof=1) + (len(b) - 1) * b.var(ddof=1)) / (len(a) + len(b) - 2))
        return (a.mean() - b.mean()) / sp
    t1 = res["T1_daytype_daily_volume"]
    v.compare(C, "T1 Welch t-test p-value (working vs non-working days)", lambda: stats.ttest_ind(work, non, equal_var=False).pvalue, lambda: t1["p_value"], **P_REL)
    v.compare(C, "T1 Cohen's d", lambda: cohens_d(work, non), lambda: t1["details"]["cohens_d"])
    v.compare(C, "T1 difference of means", lambda: work.mean() - non.mean(), lambda: t1["details"]["difference_of_means"])

    groups = [cnt[d["weathersit"] == k] for k in (1, 2, 3)]
    t2, kw, n = res["T2_weather_daily_volume"], stats.kruskal(*groups), sum(len(g) for g in groups)
    v.compare(C, "T2 Kruskal-Wallis H (weather situation)", lambda: kw.statistic, lambda: t2["statistic"])
    v.compare(C, "T2 Kruskal-Wallis p-value", lambda: kw.pvalue, lambda: t2["p_value"], **P_REL)
    v.compare(C, "T2 epsilon-squared = H(N+1)/(N^2-1)", lambda: kw.statistic * (n + 1) / (n ** 2 - 1), lambda: t2["effect_size"])

    sg = [cnt[d["season"] == k] for k in (1, 2, 3, 4)]
    t3, f, allv = res["T3_season_daily_volume"], stats.f_oneway(*sg), np.concatenate(sg)
    eta2 = sum(len(g) * (g.mean() - allv.mean()) ** 2 for g in sg) / ((allv - allv.mean()) ** 2).sum()
    v.compare(C, "T3 classical ANOVA F (season)", lambda: f.statistic, lambda: t3["details"]["classical_anova"]["F"])
    v.compare(C, "T3 classical ANOVA p-value", lambda: f.pvalue, lambda: t3["details"]["classical_anova"]["p"], **P_REL)
    v.compare(C, "T3 eta-squared", lambda: eta2, lambda: t3["details"]["eta_squared"])
    v.compare(C, "T3 Kruskal-Wallis H cross-check", lambda: stats.kruskal(*sg).statistic, lambda: t3["details"]["kruskal_wallis"]["H"])

    for test_id, mask in [("T4a_temp_demand_pooled", np.ones(len(d), bool)), ("T4b_temp_demand_2011", (d["yr"] == 0).to_numpy()), ("T4c_temp_demand_2012", (d["yr"] == 1).to_numpy())]:
        x, y = d.loc[mask, "temp"].to_numpy(float), cnt[mask]
        r = np.corrcoef(x, y)[0, 1]
        lo = np.tanh(np.arctanh(r) - stats.norm.ppf(0.975) / np.sqrt(len(x) - 3))
        tag = test_id[:3]
        v.compare(C, f"{tag} Pearson r (temperature vs daily rentals)", lambda r=r: r, lambda t=test_id: res[t]["effect_size"])
        v.compare(C, f"{tag} Fisher-z 95% CI lower bound", lambda lo=lo: lo, lambda t=test_id: res[t]["effect_ci"][0])
        v.compare(C, f"{tag} Spearman rho", lambda x=x, y=y: stats.spearmanr(x, y).statistic, lambda t=test_id: res[t]["details"]["spearman_rho"])

    y11, y12 = cnt[d["yr"] == 0], cnt[d["yr"] == 1]
    v.compare(C, "T5 growth 2012 vs 2011 (%)", lambda: (y12.mean() / y11.mean() - 1) * 100, lambda: res["T5_year_growth"]["details"]["percent_growth"])
    v.compare(C, "T5 Welch p-value (2012 vs 2011)", lambda: stats.ttest_ind(y12, y11, equal_var=False).pvalue, lambda: res["T5_year_growth"]["p_value"], **P_REL)
    share, t6 = (d["registered"] / d["cnt"] * 100).to_numpy(), res["T6_registered_share_daytype"]
    v.compare(C, "T6 difference in registered share (percentage points)", lambda: share[d["workingday"] == 1].mean() - share[d["workingday"] == 0].mean(), lambda: t6["details"]["difference_of_means"])
    v.compare(C, "T6 Welch p-value", lambda: stats.ttest_ind(share[d["workingday"] == 1], share[d["workingday"] == 0], equal_var=False).pvalue, lambda: t6["p_value"], **P_REL)

    def holm():
        allr = c.j("inferential_results")
        p = np.array([r["p_value"] for r in allr])
        order, m = np.argsort(p), len(p)
        adj = np.empty(m)
        adj[order] = np.minimum(1.0, np.maximum.accumulate((m - np.arange(m)) * p[order]))
        ok = bool(np.allclose(adj, [r["details"]["p_value_holm_across_all_tests"] for r in allr], rtol=1e-9, atol=0))
        return ok, "Holm-adjusted p-values", "match" if ok else "differ", ""
    v.run(C, "Holm-adjusted p-values across all tests", holm)
    v.run(C, "Every decision uses the 0.05 significance level", lambda: (all(bool(r["reject_null"]) == (r["p_value"] < 0.05) for r in c.j("inferential_results")), True, True, ""))
