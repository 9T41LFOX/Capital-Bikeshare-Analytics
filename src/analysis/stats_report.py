"""Render docs/STATISTICAL_METHODS.md: equations (static) + computed inputs, results and interpretations (dynamic)."""
from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from src.analysis.inference import InferentialResult


def _fmt(v: Any) -> str:
    if isinstance(v, (bool, np.bool_)):
        return "yes" if v else "no"
    if isinstance(v, (int, np.integer)):
        return f"{v:,}"
    if isinstance(v, (float, np.floating)):
        if np.isnan(v):
            return ""
        if v != 0 and abs(v) < 0.001:
            return f"{v:.1e}"
        return f"{v:,.3f}" if abs(v) < 100 else f"{v:,.1f}"
    return str(v)


def md_table(df: pd.DataFrame, cols: list[str] | None = None) -> str:
    cols = cols or list(df.columns)
    lines = ["| " + " | ".join(cols) + " |", "|" + "|".join("---" for _ in cols) + "|"]
    for _, r in df.iterrows():
        lines.append("| " + " | ".join(_fmt(r[c]) for c in cols) + " |")
    return "\n".join(lines)


DESCRIPTIVE_EQUATIONS = r"""
| Measure | Equation | Symbols |
|---|---|---|
| Mean | $\bar{x}=\frac{1}{n}\sum_{i=1}^{n}x_i$ | $x_i$ observations, $n$ sample size |
| Variance, standard deviation | $s^2=\frac{1}{n-1}\sum_{i=1}^{n}(x_i-\bar{x})^2,\; s=\sqrt{s^2}$ | |
| Coefficient of variation | $\mathrm{CV}=s/\bar{x}$ | dispersion relative to the mean |
| 95% CI for the mean | $\bar{x}\pm t_{0.975,\,n-1}\,s/\sqrt{n}$ | $t_{0.975,n-1}$ Student-t quantile |
| Quartiles, IQR | $\mathrm{IQR}=Q_3-Q_1$ | $Q_1,Q_3$ 25th and 75th percentiles |
| Tukey fences | $Q_1-1.5\,\mathrm{IQR},\; Q_3+1.5\,\mathrm{IQR}$ | values outside are flagged, never deleted |
| Skewness (adjusted Fisher-Pearson) | $G_1=\frac{\sqrt{n(n-1)}}{n-2}\cdot\frac{\frac{1}{n}\sum(x_i-\bar{x})^3}{\left(\frac{1}{n}\sum(x_i-\bar{x})^2\right)^{3/2}}$ | 0 = symmetric |
| Excess kurtosis | $\frac{\frac{1}{n}\sum(x_i-\bar{x})^4}{\left(\frac{1}{n}\sum(x_i-\bar{x})^2\right)^{2}}-3$ | 0 = normal tails (bias-adjusted as in pandas) |
| Pearson correlation | $r=\frac{\sum(x_i-\bar{x})(y_i-\bar{y})}{\sqrt{\sum(x_i-\bar{x})^2\sum(y_i-\bar{y})^2}}$ | Spearman $\rho$ = Pearson $r$ of the ranks |
""".strip()

INFERENTIAL_EQUATIONS = r"""
| Method | Equation | Symbols / notes |
|---|---|---|
| Welch t-test | $t=\dfrac{\bar{x}_1-\bar{x}_2}{\sqrt{s_1^2/n_1+s_2^2/n_2}},\quad \nu=\dfrac{(s_1^2/n_1+s_2^2/n_2)^2}{\frac{(s_1^2/n_1)^2}{n_1-1}+\frac{(s_2^2/n_2)^2}{n_2-1}}$ | Does not assume equal variances; $\nu$ Welch-Satterthwaite df |
| Cohen's d | $d=\dfrac{\bar{x}_1-\bar{x}_2}{s_p},\quad s_p=\sqrt{\dfrac{(n_1-1)s_1^2+(n_2-1)s_2^2}{n_1+n_2-2}}$ | 0.2 small, 0.5 medium, 0.8 large (conventions) |
| Mann-Whitney U | $U_1=R_1-\dfrac{n_1(n_1+1)}{2}$ | $R_1$ rank sum of group 1 |
| Rank-biserial correlation | $r_{rb}=\dfrac{2U_1}{n_1 n_2}-1$ | +1: group 1 always larger |
| One-way ANOVA | $F=\dfrac{SS_B/(k-1)}{SS_W/(N-k)},\quad \eta^2=\dfrac{SS_B}{SS_T}$ | $k$ groups, $N$ observations |
| Welch's ANOVA | $F_W=\dfrac{\sum_j w_j(\bar{x}_j-\bar{x}_w)^2/(k-1)}{1+\frac{2(k-2)}{k^2-1}\sum_j\frac{(1-w_j/W)^2}{n_j-1}},\; w_j=\frac{n_j}{s_j^2}$ | Robust to unequal variances; $W=\sum w_j$, $\bar{x}_w=\sum w_j\bar{x}_j/W$ |
| Kruskal-Wallis | $H=\dfrac{12}{N(N+1)}\sum_j\dfrac{R_j^2}{n_j}-3(N+1)$ (tie-corrected), $\;\varepsilon^2=\dfrac{H(N+1)}{N^2-1}$ | $R_j$ rank sum of group $j$ |
| Correlation test | $t=r\sqrt{\dfrac{n-2}{1-r^2}}$, Fisher CI: $\tanh\!\left(\operatorname{arctanh}(r)\pm\dfrac{z_{0.975}}{\sqrt{n-3}}\right)$ | df $=n-2$ |
| Holm correction | $p^{adj}_{(i)}=\max_{j\le i}\min\{1,(m-j+1)\,p_{(j)}\}$ | $m$ comparisons, $p_{(j)}$ sorted ascending |
| Moving-block bootstrap | resample $\lceil n/L\rceil$ contiguous blocks of $L=28$ days with replacement; recompute the statistic 2,000 times; take the 2.5th and 97.5th percentiles | Keeps within-block autocorrelation and the weekly rhythm |
| Detrended ratio | $\tilde{y}_t=y_t\Big/\tfrac{1}{21}\sum_{s=t-10}^{t+10}y_s$ | Compares each day with its local level |
| Autocorrelation | $\hat{\rho}_k=\dfrac{\sum_{t=1}^{n-k}(z_t-\bar{z})(z_{t+k}-\bar{z})}{\sum_{t=1}^{n}(z_t-\bar{z})^2}$ | If days were independent about 95% of $\hat\rho_k$ would lie within $\pm1.96/\sqrt{n}$ |
""".strip()


def _assumptions_md(r: InferentialResult) -> list[str]:
    a, out = r.assumption_checks, []
    if "normality" in a:
        rows = [{"group": g, "n": v["n"], "Shapiro-Wilk W": v["shapiro_W"], "Shapiro p": v["shapiro_p"], "skewness": v["skewness"]}
                for g, v in a["normality"].items()]
        out += ["Normality (Shapiro-Wilk; with n in the hundreds it flags trivial departures, so skewness is the practical guide):", "",
                md_table(pd.DataFrame(rows)), ""]
    if "equal_variance_levene" in a:
        lv = a["equal_variance_levene"]
        out.append(f"Equal variances (Brown-Forsythe/Levene): statistic = {lv['statistic']:.2f}, p = {lv['p_value']:.3f} "
                   f"-> variances {'differ' if lv['p_value'] < 0.05 else 'are similar'}.\n")
    if "independence" in a:
        i = a["independence"]
        out.append(f"Independence: lag-1 autocorrelation is {i['acf_lag1_raw_daily_cnt']:.2f} for raw daily rentals and {i['acf_lag1_detrended']:.2f} after detrending "
                   f"(about {i['approx_95pct_bound_if_independent']:.2f} would be expected by chance). **The independence assumption is violated**, so "
                   f"block-bootstrap intervals accompany the tests.\n")
    if "n" in a and "skewness_x" in a:
        out.append(f"Sample size n = {a['n']}; skewness of x = {a['skewness_x']:.2f}, of y = {a['skewness_y']:.2f}.\n")
    return out


def _result_md(r: InferentialResult) -> list[str]:
    ci = f"[{r.ci[0]:,.3f}, {r.ci[1]:,.3f}]" if r.ci else "not applicable"
    eci = f"; 95% interval for the effect size [{r.effect_ci[0]:,.3f}, {r.effect_ci[1]:,.3f}]" if r.effect_ci else ""
    df = r.df if r.df is None or not isinstance(r.df, (list, tuple)) else tuple(round(float(x), 1) for x in r.df)
    L = [f"### {r.test_id}\n", f"**Research question.** {r.research_question}\n", f"**H0:** {r.null_hypothesis}  \n**H1:** {r.alternative_hypothesis}\n",
         f"**Method.** {r.primary_method}. {r.why_appropriate}\n", "**Assumption checks.**\n", *_assumptions_md(r),
         f"**Test statistic.** {r.statistic_name} = {r.statistic:,.3f}" + (f", df = {df if not isinstance(df, float) else round(df, 1)}" if df is not None else "") + "  ",
         f"**p-value.** {r.p_value:.3g} (Holm-adjusted across all {r.details['holm_family_size']} tests: {r.details['p_value_holm_across_all_tests']:.3g})  ",
         f"**Effect size.** {r.effect_size_name} = {r.effect_size:,.3f} ({r.effect_magnitude}){eci}  ",
         f"**Confidence interval.** {r.ci_description}: {ci}  ",
         f"**Decision at alpha = 0.05.** {'Reject H0' if r.reject_null else 'Do not reject H0'}\n",
         f"**Interpretation.** {r.interpretation}\n", f"**Business relevance.** {r.business_relevance}\n", "**Caveats.**\n"]
    L += [f"- {c}" for c in r.caveats]
    if "posthoc" in r.details:
        ph = pd.DataFrame(r.details["posthoc"])
        L += ["", "Pairwise comparisons (Holm-adjusted within this test):", "",
              md_table(ph, ["group_a", "group_b", "mean_diff_a_minus_b", "welch_ci_low", "welch_ci_high", "welch_p_holm", "mann_whitney_p_holm", "rank_biserial"])]
    return L + [""]


def render_statistical_methods(desc_day: pd.DataFrame, desc_hour: pd.DataFrame, modes: pd.DataFrame, freq_daily: pd.DataFrame,
                               results: list[InferentialResult]) -> str:
    cols = ["variable", "n", "mean", "mean_ci_low", "mean_ci_high", "median", "std", "variance", "cv", "min", "max", "q1", "q3", "iqr", "skewness", "excess_kurtosis"]
    L = ["# Statistical Methods and Results\n",
         "*Generated by `python main.py stats`. Equations are fixed text; every number is computed from the data.*\n",
         "Data basis: Capital Bikeshare, Washington D.C., 2011-2012. All results describe associations in this historical sample and are not causal claims.\n",
         "## 1. Conventions\n",
         "- Significance level alpha = 0.05; all intervals are 95%.",
         "- **Test-choice rule (fixed in advance):** parametric test if every group has n >= 30 and |skewness| < 1, otherwise rank-based. Both families are reported.",
         "- **Autocorrelation:** consecutive days are strongly correlated and demand trends upward, so independence-based p-values are approximate. "
         "Each test therefore also reports a moving-block-bootstrap interval (block = 28 days, 2,000 resamples, fixed seed) and, where meaningful, a detrended check.",
         "- **Multiplicity:** pairwise comparisons use Holm correction within each test; Holm-adjusted p-values across all tests are also reported.",
         "- Mode is reported only for categorical/discrete coded variables, where it is meaningful.\n",
         "## 2. Descriptive statistics\n", "### Equations\n", DESCRIPTIVE_EQUATIONS, "",
         "### Daily data (day.csv; temperature in Celsius, humidity in %)\n", md_table(desc_day, cols), "",
         "### Hourly data (observed records of hour.csv)\n", md_table(desc_hour, cols), "",
         "### Modes of categorical variables\n", md_table(modes), "",
         "### Frequency distribution of daily rentals\n", md_table(freq_daily), "",
         "## 3. Inferential statistics\n", "### Equations\n", INFERENTIAL_EQUATIONS, "", "### Results\n"]
    for r in results:
        L += _result_md(r)
    L += ["## 4. Summary of decisions\n", "| Test | Primary method | p | Holm p | Effect | Decision |", "|---|---|---|---|---|---|"]
    for r in results:
        L.append(f"| {r.test_id} | {r.primary_method} | {r.p_value:.3g} | {r.details['p_value_holm_across_all_tests']:.3g} | "
                 f"{r.effect_size_name} {r.effect_size:.2f} ({r.effect_magnitude}) | {'reject H0' if r.reject_null else 'do not reject H0'} |")
    L.append("")
    return "\n".join(L)
