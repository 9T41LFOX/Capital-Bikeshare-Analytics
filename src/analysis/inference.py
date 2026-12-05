"""Inferential tests for the six pre-specified research questions (Phase 0 plan).

Design rules
* Test choice follows a stated rule: parametric if every group has n >= 30 and |skewness| < 1, otherwise rank-based.
  Both families are always reported so the conclusion can be checked for robustness.
* Daily observations are autocorrelated and trending, so independence-based p-values are approximate.
  Every comparison therefore also reports a moving-block-bootstrap CI and, where meaningful, a detrended check.
* Results describe ASSOCIATIONS in a 2011-2012 sample. No result is interpreted causally.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from itertools import combinations
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats

from src.analysis import stat_tools as st

ALPHA = st.ALPHA
LEVEL = 1 - ALPHA


@dataclass
class InferentialResult:
    test_id: str
    research_question: str
    null_hypothesis: str
    alternative_hypothesis: str
    primary_method: str
    why_appropriate: str
    assumption_checks: dict[str, Any]
    statistic_name: str
    statistic: float
    df: Any
    p_value: float
    effect_size_name: str
    effect_size: float
    effect_magnitude: str
    effect_ci: tuple[float, float] | None
    ci_description: str
    ci: tuple[float, float] | None
    reject_null: bool
    interpretation: str = ""
    business_relevance: str = ""
    caveats: list[str] = field(default_factory=list)
    details: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _use_parametric(groups: list[np.ndarray]) -> bool:
    return all(len(g) >= 30 and abs(stats.skew(g, bias=False)) < 1 for g in groups)


def _p_text(p: float) -> str:
    return "p < 0.001" if p < 0.001 else f"p = {p:.3f}"


def _independence_block(day_sorted: pd.DataFrame) -> dict[str, float]:
    y = day_sorted["cnt"].to_numpy(float)
    ratio = st.centred_ratio(day_sorted["cnt"]).dropna().to_numpy()
    return {"acf_lag1_raw_daily_cnt": st.acf(y, 1), "acf_lag1_detrended": st.acf(ratio, 1),
            "acf_lag7_detrended": st.acf(ratio, 7), "approx_95pct_bound_if_independent": 1.96 / np.sqrt(len(ratio))}


# ---- generic two-group comparison inside one time-ordered series ---------------------------------
def _two_group_series(test_id: str, question: str, h0: str, h1: str, values: np.ndarray, group: np.ndarray,
                      label1: str, label0: str, unit: str, day_sorted: pd.DataFrame,
                      detrended: np.ndarray | None = None, scale_note: str = "") -> InferentialResult:
    x1, x0 = values[group], values[~group]
    parametric = _use_parametric([x1, x0])
    t = st.welch_t(x1, x0)
    mw = stats.mannwhitneyu(x1, x0, alternative="two-sided")
    d, rb = st.cohens_d(x1, x0), st.rank_biserial(x1, x0)

    diff_fn = lambda idx: values[idx][group[idx]].mean() - values[idx][~group[idx]].mean()
    d_fn = lambda idx: st.cohens_d(values[idx][group[idx]], values[idx][~group[idx]])
    boot_diff = st.block_bootstrap(len(values), diff_fn)
    boot_d = st.block_bootstrap(len(values), d_fn)
    ci_diff, ci_d = st.percentile_ci(boot_diff), st.percentile_ci(boot_d)

    primary_p = t["p_value"] if parametric else float(mw.pvalue)
    reject = primary_p < ALPHA
    m1, m0 = float(x1.mean()), float(x0.mean())
    pct = (m1 / m0 - 1) * 100

    details: dict[str, Any] = {
        "group1": label1, "group0": label0, "n1": len(x1), "n0": len(x0), "mean1": m1, "mean0": m0,
        "difference_of_means": t["diff"], "percent_difference": pct,
        "welch_t": t, "mann_whitney_U": float(mw.statistic), "mann_whitney_p": float(mw.pvalue),
        "cohens_d": d, "cohens_d_block_bootstrap_ci": ci_d, "rank_biserial": rb,
        "block_bootstrap_ci_difference": ci_diff, "block_length_days": st.BLOCK_LENGTH, "n_boot": st.N_BOOT, "unit": unit,
    }
    if detrended is not None:
        ok = ~np.isnan(detrended)
        r1, r0 = detrended[group & ok], detrended[~group & ok]
        tr, mr = st.welch_t(r1, r0), stats.mannwhitneyu(r1, r0, alternative="two-sided")
        details["detrended_check"] = {
            "definition": "daily value divided by the centred 21-day mean (removes trend and seasonality)",
            "n1": len(r1), "n0": len(r0), "mean_ratio1": float(r1.mean()), "mean_ratio0": float(r0.mean()),
            "welch_t_p": tr["p_value"], "mann_whitney_p": float(mr.pvalue), "cohens_d": st.cohens_d(r1, r0),
            "same_conclusion_as_primary": bool((min(tr["p_value"], 1) < ALPHA) == reject)}

    direction = "higher" if t["diff"] > 0 else "lower"
    interp = (f"Mean {unit_text(unit)} for {label1} ({m1:,.1f}) was {abs(t['diff']):,.1f} {direction} ({pct:+.1f}%) than for {label0} ({m0:,.1f}). "
              f"Primary test ({'Welch t-test' if parametric else 'Mann-Whitney U'}): {_p_text(primary_p)}, so H0 is "
              f"{'rejected' if reject else 'not rejected'} at alpha = {ALPHA}. Cohen's d = {d:.2f} ({st.magnitude('d', d)}); "
              f"95% Welch CI for the difference [{t['ci_low']:,.1f}, {t['ci_high']:,.1f}]; "
              f"95% block-bootstrap CI [{ci_diff[0]:,.1f}, {ci_diff[1]:,.1f}].")
    caveats = ["Daily observations are autocorrelated (see independence diagnostics), so p-values are approximate and likely too small; "
               "the block-bootstrap CI is the more trustworthy interval.",
               "A statistical difference is not evidence that day type causes the difference." + scale_note]
    if "detrended_check" in details:
        dc = details["detrended_check"]
        interp += (f" Detrended check (each day divided by its local 21-day level): mean ratio {dc['mean_ratio1']:.3f} vs {dc['mean_ratio0']:.3f}, "
                   f"Cohen's d = {dc['cohens_d']:.2f}, Welch {_p_text(dc['welch_t_p'])}, Mann-Whitney {_p_text(dc['mann_whitney_p'])}.")
        if not dc["same_conclusion_as_primary"]:
            interp += " **The detrended check reaches a different conclusion from the primary test.**"
            caveats.append("The primary test was fixed in advance and is reported as such. Raw daily volume varies mainly with season and growth, which swamps a "
                           "small day-type effect; the detrended ratio compares each day with its local level and is the more sensitive comparison. "
                           "It is reported as a robustness check and is not substituted for the primary result after the fact.")
    return InferentialResult(
        test_id, question, h0, h1,
        "Welch two-sample t-test" if parametric else "Mann-Whitney U test",
        ("Both groups have n >= 30 and |skewness| < 1, so the Welch t-test (no equal-variance assumption) is appropriate; "
         "Mann-Whitney U is reported as a robustness check." if parametric else
         "At least one group is small or skewed, so the rank-based Mann-Whitney U test is primary; Welch t-test is reported alongside."),
        {"normality": {label1: st.shapiro_summary(x1), label0: st.shapiro_summary(x0)},
         "equal_variance_levene": dict(zip(["statistic", "p_value"], map(float, stats.levene(x1, x0, center="median")))),
         "independence": _independence_block(day_sorted)},
        "Welch t" if parametric else "Mann-Whitney U", t["statistic"] if parametric else float(mw.statistic),
        t["df"] if parametric else None, primary_p, "Cohen's d", d, st.magnitude("d", d), ci_d,
        "95% block-bootstrap CI for the difference in means", ci_diff, reject, interp, "", caveats, details)


def unit_text(unit: str) -> str:
    return {"rentals/day": "daily rentals", "percentage points": "registered share (percentage points)"}.get(unit, unit)


def test_daytype_volume(day: pd.DataFrame) -> InferentialResult:
    d = day.sort_values("dteday").reset_index(drop=True)
    res = _two_group_series(
        "T1_daytype_daily_volume", "Does mean daily demand differ between working days and non-working days (weekends and holidays)?",
        "mu_working = mu_nonworking", "mu_working != mu_nonworking", d["cnt"].to_numpy(float), (d["workingday"] == 1).to_numpy(),
        "working days", "non-working days", "rentals/day", d, detrended=st.centred_ratio(d["cnt"]).to_numpy())
    dc = res.details["detrended_check"]
    uplift = (dc["mean_ratio1"] - dc["mean_ratio0"]) * 100
    if res.reject_null:
        res.business_relevance = ("Day type is associated with a difference in total daily volume, but Phase 2 showed the hourly shapes differ far more "
                                  "(two commuter peaks vs one midday peak). Plan by hour and day type, not by daily volume alone.")
    elif not dc["same_conclusion_as_primary"]:
        res.business_relevance = (f"Raw daily totals cannot separate the day types because seasonal and growth swings dominate. Relative to each day's local level, "
                                  f"working days run about {uplift:.1f} percentage points above non-working days (a small effect, d = {dc['cohens_d']:.2f}). "
                                  "The big operational difference between day types is when in the day demand occurs (Phase 2 hourly profiles), not how much.")
    else:
        res.business_relevance = ("Total daily volume does not reliably differ between working and non-working days in this sample, even though the hourly "
                                  "profiles differ visibly (Phase 2). Planning on daily volume alone would miss when in the day demand occurs.")
    return res


def test_registered_share_daytype(day: pd.DataFrame) -> InferentialResult:
    d = day.sort_values("dteday").reset_index(drop=True)
    res = _two_group_series(
        "T6_registered_share_daytype", "Is the registered share of daily rentals different on working days than on non-working days?",
        "median/mean registered share is equal in both day types", "registered share differs between day types",
        (d["registered_share"] * 100).to_numpy(float), (d["workingday"] == 1).to_numpy(), "working days", "non-working days",
        "percentage points", d, scale_note=" Shares are computed per day, so they weight a quiet day the same as a busy day.")
    res.business_relevance = (("Registered members make up a larger share on working days, while casual riders matter more on non-working days; "
                               "the two segments need different operational and marketing attention.") if res.reject_null else
                              "The registered share is similar across day types in this sample.")
    return res


# ---- 2011 vs 2012 ----------------------------------------------------------------------------------
def test_year_growth(day: pd.DataFrame) -> InferentialResult:
    d = day.sort_values("dteday")
    x11, x12 = d.loc[d["year"] == 2011, "cnt"].to_numpy(float), d.loc[d["year"] == 2012, "cnt"].to_numpy(float)
    parametric = _use_parametric([x11, x12])
    t, mw = st.welch_t(x12, x11), stats.mannwhitneyu(x12, x11, alternative="two-sided")
    dd, rb = st.cohens_d(x12, x11), st.rank_biserial(x12, x11)
    rng_seed = st.config.RANDOM_SEED
    b11 = st.block_bootstrap(len(x11), lambda i: x11[i].mean(), seed=rng_seed)
    b12 = st.block_bootstrap(len(x12), lambda i: x12[i].mean(), seed=rng_seed + 1)
    ci_diff, ci_pct = st.percentile_ci(b12 - b11), st.percentile_ci((b12 / b11 - 1) * 100)
    primary_p = t["p_value"] if parametric else float(mw.pvalue)
    pct = (x12.mean() / x11.mean() - 1) * 100
    interp = (f"Mean daily rentals rose from {x11.mean():,.0f} in 2011 to {x12.mean():,.0f} in 2012 (+{pct:.1f}%; 95% block-bootstrap CI "
              f"[{ci_pct[0]:.1f}%, {ci_pct[1]:.1f}%]). {'Welch t-test' if parametric else 'Mann-Whitney U'}: {_p_text(primary_p)}; "
              f"Cohen's d = {dd:.2f} ({st.magnitude('d', dd)}); difference of means {t['diff']:,.0f} (95% block-bootstrap CI [{ci_diff[0]:,.0f}, {ci_diff[1]:,.0f}]).")
    return InferentialResult(
        "T5_year_growth", "Was mean daily demand different in 2012 than in 2011?", "mu_2012 = mu_2011", "mu_2012 != mu_2011",
        "Welch two-sample t-test" if parametric else "Mann-Whitney U test",
        "Two non-overlapping periods of >= 365 days with moderate skewness: Welch t-test is appropriate; Mann-Whitney U is a robustness check. "
        "Block-bootstrap CIs resample each year separately to respect autocorrelation.",
        {"normality": {"2011": st.shapiro_summary(x11), "2012": st.shapiro_summary(x12)},
         "equal_variance_levene": dict(zip(["statistic", "p_value"], map(float, stats.levene(x12, x11, center="median")))),
         "independence": _independence_block(d)},
        "Welch t" if parametric else "Mann-Whitney U", t["statistic"] if parametric else float(mw.statistic), t["df"] if parametric else None,
        primary_p, "Cohen's d", dd, st.magnitude("d", dd), None, "95% block-bootstrap CI for the difference in means (2012 - 2011)", ci_diff,
        primary_p < ALPHA, interp,
        "Demand in 2012 was much higher than in 2011, so averages across both years understate current demand and any model must account for growth "
        "(e.g. a year term, a trend component, or recent-window baselines).",
        ["The comparison cannot say why demand grew (system expansion, membership, weather, economy are all possible).",
         "Within-year seasonality inflates the variance of each year, which makes this comparison conservative."],
        {"mean_2011": float(x11.mean()), "mean_2012": float(x12.mean()), "percent_growth": float(pct), "percent_growth_block_bootstrap_ci": ci_pct,
         "welch_t": t, "mann_whitney_p": float(mw.pvalue), "rank_biserial": rb, "unit": "rentals/day"})


# ---- k-group comparisons ---------------------------------------------------------------------------
def _multi_group(test_id: str, question: str, h0: str, h1: str, groups: dict[str, np.ndarray], day_sorted: pd.DataFrame) -> InferentialResult:
    labels, arrs = list(groups), list(groups.values())
    k, n_total = len(arrs), sum(len(a) for a in arrs)
    parametric = _use_parametric(arrs)
    lev = stats.levene(*arrs, center="median")
    equal_var = lev.pvalue >= ALPHA
    classical = stats.f_oneway(*arrs)
    welch = st.welch_anova(arrs)
    kw = stats.kruskal(*arrs)
    eta2, eps2 = st.eta_squared(arrs), st.epsilon_squared(float(kw.statistic), n_total)

    pairs = list(combinations(range(k), 2))
    rows = []
    for i, j in pairs:
        a, b = arrs[i], arrs[j]
        w = st.welch_t(a, b)
        rows.append({"group_a": labels[i], "group_b": labels[j], "n_a": len(a), "n_b": len(b), "mean_a": a.mean(), "mean_b": b.mean(),
                     "mean_diff_a_minus_b": w["diff"], "welch_ci_low": w["ci_low"], "welch_ci_high": w["ci_high"], "welch_p": w["p_value"],
                     "mann_whitney_p": float(stats.mannwhitneyu(a, b, alternative="two-sided").pvalue),
                     "rank_biserial": st.rank_biserial(a, b), "cohens_d": st.cohens_d(a, b)})
    post = pd.DataFrame(rows)
    post["welch_p_holm"] = st.holm_adjust(post["welch_p"].to_numpy())
    post["mann_whitney_p_holm"] = st.holm_adjust(post["mann_whitney_p"].to_numpy())

    if parametric:
        primary = ("Welch's ANOVA" if not equal_var else "One-way ANOVA")
        stat_name, stat_val = "F", (welch["statistic"] if not equal_var else float(classical.statistic))
        dfv = ((welch["df1"], welch["df2"]) if not equal_var else (k - 1, n_total - k))
        p = welch["p_value"] if not equal_var else float(classical.pvalue)
        eff_name, eff = "eta-squared", eta2
        post_p = "welch_p_holm"
    else:
        primary, stat_name, stat_val, dfv, p = "Kruskal-Wallis H test", "H", float(kw.statistic), k - 1, float(kw.pvalue)
        eff_name, eff = "epsilon-squared", eps2
        post_p = "mann_whitney_p_holm"
    reject = p < ALPHA
    sig_pairs = post.loc[post[post_p] < ALPHA, ["group_a", "group_b"]].apply(lambda r: f"{r.group_a} vs {r.group_b}", axis=1).tolist()
    means = ", ".join(f"{lab} {a.mean():,.0f} (n = {len(a)})" for lab, a in groups.items())
    interp = (f"Group means: {means}. {primary}: {stat_name} = {stat_val:.2f}, {_p_text(p)}, so H0 is {'rejected' if reject else 'not rejected'} at alpha = {ALPHA}. "
              f"{eff_name} = {eff:.3f} ({st.magnitude('eta2', eff)}). Pairs that differ after Holm correction: {', '.join(sig_pairs) if sig_pairs else 'none'}. "
              f"Kruskal-Wallis cross-check: H = {kw.statistic:.2f}, {_p_text(float(kw.pvalue))}.")
    return InferentialResult(
        test_id, question, h0, h1, primary,
        ("All groups have n >= 30 and |skewness| < 1; " + ("Levene rejects equal variances, so Welch's ANOVA is used." if not equal_var
                                                         else "variances are similar, so classical one-way ANOVA is used.") +
         " Kruskal-Wallis is reported as a robustness check.") if parametric else
        "At least one group is small or skewed, so the rank-based Kruskal-Wallis test is primary; ANOVA variants are reported alongside.",
        {"normality": {lab: st.shapiro_summary(a) for lab, a in groups.items()},
         "equal_variance_levene": {"statistic": float(lev.statistic), "p_value": float(lev.pvalue)}, "independence": _independence_block(day_sorted)},
        stat_name, stat_val, dfv, p, eff_name, eff, st.magnitude("eta2", eff), None,
        "Omnibus tests have no single CI; per-group mean CIs and pairwise difference CIs are in the details and tables", None, reject, interp, "",
        ["Days are autocorrelated and clustered in time, so the effective sample size is smaller than the number of days.",
         "Pairwise comparisons use Holm correction within each family; no adjustment is made across different research questions."],
        {"groups": {lab: {"n": len(a), "mean": float(a.mean()), "sd": float(a.std(ddof=1)), "median": float(np.median(a))} for lab, a in groups.items()},
         "classical_anova": {"F": float(classical.statistic), "p": float(classical.pvalue)}, "welch_anova": welch,
         "kruskal_wallis": {"H": float(kw.statistic), "p": float(kw.pvalue)}, "eta_squared": eta2, "epsilon_squared": eps2,
         "posthoc": post.to_dict(orient="records")})


def test_weather_effect(day: pd.DataFrame) -> InferentialResult:
    d = day.sort_values("dteday")
    groups = {lab: g["cnt"].to_numpy(float) for lab, g in d.groupby("weather_label")}
    res = _multi_group("T2_weather_daily_volume", "Does mean daily demand differ across weather situations?",
                       "demand distributions are identical across weather situations", "at least one weather situation differs", groups, d)
    code3 = d["weathersit"].eq(3)
    runs = int((code3 & ~code3.shift(fill_value=False)).sum())
    res.details["code3_days"], res.details["code3_separate_spells"] = int(code3.sum()), runs
    res.caveats.append(f"The worst-weather group (code 3) has only {int(code3.sum())} days in {runs} separate spells; its estimate is imprecise.")
    res.caveats.append("Weather situation is confounded with season and year (see the weather-by-season table); this test shows association, not a weather effect.")
    res.business_relevance = ("Demand is associated with weather situation, with the lowest volumes on adverse-weather days. Operational plans should include a "
                              "weather-conditional demand reduction, but the evidence for the worst category rests on very few days." if res.reject_null else
                              "No reliable difference in daily demand across weather situations was detected.")
    return res


def test_season_effect(day: pd.DataFrame) -> InferentialResult:
    d = day.sort_values("dteday")
    order = ["Winter", "Spring", "Summer", "Fall"]
    groups = {lab: d.loc[d["season_label"] == lab, "cnt"].to_numpy(float) for lab in order}
    res = _multi_group("T3_season_daily_volume", "Does mean daily demand differ across seasons?",
                       "mean daily demand is equal in all four seasons", "at least one season differs", groups, d)
    res.caveats.append("Seasons span two years of different overall demand levels, so season effects are partly mixed with year-to-year growth.")
    res.business_relevance = ("Season is strongly associated with demand; planning should use season-specific baselines and allow for the year-over-year growth "
                              "seen in T5." if res.reject_null else "No reliable seasonal difference was detected.")
    return res


# ---- correlation ------------------------------------------------------------------------------------
def correlation_test(test_id: str, scope: str, x: np.ndarray, y: np.ndarray, series_label: str = "temperature (normalised)") -> InferentialResult:
    n = len(x)
    pr = stats.pearsonr(x, y)
    r, p = float(pr.statistic), float(pr.pvalue)
    sp = stats.spearmanr(x, y)
    ci_f = st.fisher_ci(r, n)
    boot = st.block_bootstrap(n, lambda i: np.corrcoef(x[i], y[i])[0, 1])
    ci_b = st.percentile_ci(boot)
    t_stat = r * np.sqrt((n - 2) / (1 - r ** 2))
    interp = (f"Pearson r = {r:.3f} (r^2 = {r ** 2:.3f}, {st.magnitude('r', r)}), t({n - 2}) = {t_stat:.2f}, {_p_text(p)}; "
              f"95% Fisher CI [{ci_f[0]:.3f}, {ci_f[1]:.3f}]; 95% block-bootstrap CI [{ci_b[0]:.3f}, {ci_b[1]:.3f}]. "
              f"Spearman rho = {float(sp.statistic):.3f} ({_p_text(float(sp.pvalue))}). "
              f"The block-bootstrap interval {'excludes' if (ci_b[0] > 0 or ci_b[1] < 0) else 'includes'} zero, "
              f"and is {(ci_b[1] - ci_b[0]) / (ci_f[1] - ci_f[0]):.1f} times wider than the Fisher interval because consecutive days are not independent.")
    return InferentialResult(
        test_id, f"Is {series_label} associated with daily rentals ({scope})?", "rho = 0", "rho != 0", "Pearson correlation test",
        "Both variables are continuous; the scatter plot shows an approximately linear relation. Spearman is reported as a rank-based robustness check; "
        "block-bootstrap CI replaces the independence assumption of the Fisher interval.",
        {"n": n, "skewness_x": float(stats.skew(x, bias=False)), "skewness_y": float(stats.skew(y, bias=False))},
        "t", float(t_stat), n - 2, p, "Pearson r", r, st.magnitude("r", r), ci_f, "95% block-bootstrap CI for r (primary; Fisher-z CI shown as effect_ci for comparison)", ci_b, p < ALPHA, interp,
        "Warmer days go with higher demand, so temperature is a useful predictor for the regression model and for what-if analysis."
        if p < ALPHA else "No reliable association detected.",
        ["Correlation is not causation: temperature moves with season, daylight and holidays.",
         "Fisher-z intervals assume independent pairs; consecutive days are not independent, so the block-bootstrap interval is preferred."],
        {"scope": scope, "n": n, "spearman_rho": float(sp.statistic), "spearman_p": float(sp.pvalue), "fisher_ci": ci_f, "block_bootstrap_ci": ci_b})


def test_temperature_correlations(day: pd.DataFrame) -> list[InferentialResult]:
    d = day.sort_values("dteday")
    out = [correlation_test("T4a_temp_demand_pooled", "pooled 2011-2012", d["temp"].to_numpy(float), d["cnt"].to_numpy(float))]
    out[0].caveats.append("Pooling mixes two years with different demand levels; the within-year estimates (T4b, T4c) are the cleaner measures.")
    for year, suffix in [(2011, "T4b_temp_demand_2011"), (2012, "T4c_temp_demand_2012")]:
        g = d[d["year"] == year]
        out.append(correlation_test(suffix, f"within {year}", g["temp"].to_numpy(float), g["cnt"].to_numpy(float)))
    return out


def weather_by_season_table(day: pd.DataFrame) -> pd.DataFrame:
    t = day.pivot_table(index="season_label", columns="weather_label", values="cnt", aggfunc=["count", "mean"])
    t.columns = [f"{a}_{b}" for a, b in t.columns]
    return t.reset_index()


def run_all_tests(day: pd.DataFrame) -> list[InferentialResult]:
    results = [test_daytype_volume(day), test_weather_effect(day), test_season_effect(day), *test_temperature_correlations(day),
               test_year_growth(day), test_registered_share_daytype(day)]
    adj = st.holm_adjust([r.p_value for r in results])
    for r, a in zip(results, adj):
        r.details["p_value_holm_across_all_tests"] = float(a)
        r.details["holm_family_size"] = len(results)
    return results


def results_table(results: list[InferentialResult]) -> pd.DataFrame:
    rows = []
    for r in results:
        rows.append({"test_id": r.test_id, "question": r.research_question, "method": r.primary_method, "statistic_name": r.statistic_name,
                     "statistic": r.statistic, "p_value": r.p_value, "p_value_holm_across_all": r.details["p_value_holm_across_all_tests"],
                     "reject_h0_at_0.05": r.reject_null, "effect_size_name": r.effect_size_name, "effect_size": r.effect_size,
                     "effect_magnitude": r.effect_magnitude, "ci_description": r.ci_description,
                     "ci_low": r.ci[0] if r.ci else np.nan, "ci_high": r.ci[1] if r.ci else np.nan})
    return pd.DataFrame(rows)
