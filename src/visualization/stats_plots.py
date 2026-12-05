"""Figures that support the statistical analysis (static Matplotlib; interactive versions come with the dashboard)."""
from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

from src.analysis import descriptive as desc
from src.analysis import stat_tools as st


def fig_cnt_distribution(day: pd.DataFrame) -> plt.Figure:
    x = day["cnt"]
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.hist(x, bins=np.arange(0, 9500, 500), color="#9ecae1", edgecolor="white", density=True, label="Daily rentals (histogram)")
    grid = np.linspace(0, 9500, 300)
    ax.plot(grid, stats.norm.pdf(grid, x.mean(), x.std()), color="#08519c", lw=2, label="Normal curve with the same mean and SD")
    ax.axvline(x.mean(), color="#e45756", ls="--", label=f"Mean = {x.mean():,.0f}")
    ax.axvline(x.median(), color="#54a24b", ls=":", label=f"Median = {x.median():,.0f}")
    ax.set(title=f"Distribution of daily rentals (skewness = {x.skew():.2f}, excess kurtosis = {x.kurt():.2f})",
           xlabel="Rentals per day (count)", ylabel="Density")
    ax.legend()
    fig.tight_layout()
    return fig


def fig_group_means(day: pd.DataFrame) -> plt.Figure:
    specs = [("daytype", "Day type", ["Working day", "Weekend", "Holiday"]),
             ("season_label", "Season", ["Winter", "Spring", "Summer", "Fall"]),
             ("weather_label", "Weather situation", sorted(day["weather_label"].unique()))]
    fig, axes = plt.subplots(1, 3, figsize=(15, 5), sharey=True)
    for ax, (col, title, order) in zip(axes, specs):
        g = desc.group_descriptives(day, col, "cnt").set_index(col).loc[order]
        ax.errorbar(range(len(g)), g["mean"], yerr=[g["mean"] - g["ci_low"], g["ci_high"] - g["mean"]], fmt="o", capsize=5, color="#08519c")
        ax.set_xticks(range(len(g)))
        ax.set_xticklabels([f"{i.split(' ', 1)[-1] if col == 'weather_label' else i}\n(n = {int(n)})" for i, n in zip(g.index, g["n"])], fontsize=9)
        ax.set(title=title, xlabel=title)
    axes[0].set_ylabel("Mean rentals per day (count), 95% CI")
    fig.suptitle("Mean daily rentals by group with 95% confidence intervals (intervals assume independent days)")
    fig.tight_layout()
    return fig


def fig_detrended_acf(day: pd.DataFrame, max_lag: int = 35) -> plt.Figure:
    d = day.sort_values("dteday")
    raw = d["cnt"].to_numpy(float)
    det = st.centred_ratio(d["cnt"]).dropna().to_numpy()
    lags = np.arange(1, max_lag + 1)
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.5), sharey=True)
    for ax, series, title in [(axes[0], raw, "Daily rentals (raw)"), (axes[1], det, "Detrended (ratio to local 21-day mean)\nnegative bars at lags 3-10 are partly an artefact of the filter")]:
        ax.bar(lags, [st.acf(series, int(k)) for k in lags], color="#9ecae1")
        bound = 1.96 / np.sqrt(len(series))
        ax.axhspan(-bound, bound, color="#e45756", alpha=0.2, label="Approx. 95% band if days were independent")
        ax.set(title=title, xlabel="Lag (days)")
    axes[0].set_ylabel("Autocorrelation")
    axes[1].legend(loc="upper right")
    fig.suptitle("Consecutive days are not independent: autocorrelation of daily rentals")
    fig.tight_layout()
    return fig


STATS_FIGURES = {"distribution_daily_rentals": fig_cnt_distribution, "group_means_with_ci": fig_group_means,
                 "autocorrelation_daily_rentals": fig_detrended_acf}
